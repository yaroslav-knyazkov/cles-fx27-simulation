"""The structure of a rocket for the loads: config/structure/<name>.toml, read and checked.

SI units. Positions are in m from the nose tip.
"""

from dataclasses import dataclass, replace

import numpy as np

from utils.case.load_case import read_toml


@dataclass(frozen=True)
class Joint:
    name: str
    tag: str
    screws: int
    radius: float  # m, of the bolt circle; NaN for a latch
    allowable: float  # N on one screw (latch: holding force in tension); NaN if there is none


@dataclass(frozen=True)
class Structure:
    """What config/structure/<name>.toml describes, with the positions worked out."""

    g: float
    slices: int
    names: list[str]
    lengths: np.ndarray
    diameters: np.ndarray
    walls: np.ndarray
    x_top: np.ndarray
    x_bottom: np.ndarray
    joints: list[Joint]
    mass_x: np.ndarray  # every mass element: structure slices, lumped, fins, then motor slices
    fixed_weights: np.ndarray  # N, all but the motor
    motor: dict
    fins: dict
    aero: dict
    brake: dict
    parachutes: list[dict]
    fin_x: float
    thrust_x: float
    nose_drag_x: float
    brake_x: float
    anchor_x: float
    rest_x: float
    carry_x: tuple[float, float]

    @property
    def length(self) -> float:
        return float(self.x_bottom[-1])

    @property
    def joint_x(self) -> np.ndarray:
        return self.x_bottom[:-1]

    @property
    def reference_area(self) -> float:
        return np.pi / 4 * self.diameters[0] ** 2


def load_structure(name: str) -> Structure:
    """config/structure/<name>.toml, checked: a wrong file is a ValueError that names it."""
    data = read_toml("structure", name)
    where = f"config/structure/{name}.toml"
    _check_tables(data, where)
    _check_joints(data, where)
    g, slices, sections = data["gravity"], data["slices"], data["section"]
    names = [s["name"] for s in sections]
    lengths = np.array([s["length"] for s in sections], dtype=float)
    x_bottom = np.cumsum(lengths)
    x_top = np.concatenate([[0.0], x_bottom[:-1]])
    _check_geometry(data, x_top, x_bottom, where)

    def place(table: dict) -> float:
        """Position from the nose tip of a table with `section` and `x`."""
        return float(x_top[names.index(table["section"])] + table["x"])

    joints = [
        Joint(
            name=j["name"],
            tag=j["tag"],
            screws=j["screws"],
            radius=j.get("bolt_circle", np.nan) / 2,
            allowable=j.get("screw_allowable", np.nan),
        )
        for j in data["joint"]
    ]

    # structure weight -> equal point weights along each section
    xs, ws = [], []
    for k, s in enumerate(sections):
        edges = np.linspace(x_top[k], x_bottom[k], slices + 1)
        xs.append((edges[:-1] + edges[1:]) / 2)
        ws.append(np.full(slices, s["weight"] / slices))
    fins = data["fins"]
    fin_x = place(fins)
    for item in data.get("mass", []):
        xs.append([place(item)])
        ws.append([item["weight"]])
    xs.append([fin_x])
    ws.append([fins["weight"]])

    motor = data["motor"]
    motor_aft = x_bottom[names.index(motor["section"])] - motor["aft_offset"]
    motor_forward = motor_aft - motor["length"]
    edges = np.linspace(motor_forward, motor_aft, slices + 1)
    xs.append((edges[:-1] + edges[1:]) / 2)

    aero, brake, ground = data["aero"], data["brake"], data["ground"]

    return Structure(
        g=g,
        slices=slices,
        names=names,
        lengths=lengths,
        diameters=np.array([s["diameter"] for s in sections], dtype=float),
        walls=np.array([s["wall"] for s in sections], dtype=float),
        x_top=x_top,
        x_bottom=x_bottom,
        joints=joints,
        mass_x=np.concatenate(xs),
        fixed_weights=np.concatenate(ws).astype(float),
        motor=motor,
        fins=fins,
        aero=aero,
        brake=brake | {"section_index": names.index(brake["section"])},
        parachutes=data["parachute"],
        fin_x=fin_x,
        thrust_x=float(motor_forward if motor["thrust_at"] == "fwd" else motor_aft),
        nose_drag_x=float(x_top[0] + aero["nose_drag_x"]),
        brake_x=place(brake),
        anchor_x=place(data["anchor"]),
        rest_x=ground["rest_x"],
        carry_x=tuple(ground["carry_x"]),
    )


def with_drag(structure: Structure, rocket_cd=None, brake_cd=None, parachute_cd=None) -> Structure:
    """The structure with other drag coefficients. rocket_cd (motor off) keeps the file's split."""
    aero, brake, parachutes = structure.aero, structure.brake, structure.parachutes
    if rocket_cd is not None:
        keys = ("cd_nose", "cd_body", "cd_fins", "cd_base")
        scale = rocket_cd / sum(aero[k] for k in keys)
        aero = aero | {k: aero[k] * scale for k in keys}
    if brake_cd is not None:
        brake = brake | {"cd": brake_cd}
    if parachute_cd is not None:
        parachutes = [p | {"cd": cd} for p, cd in zip(parachutes, parachute_cd, strict=True)]
    return replace(structure, aero=aero, brake=brake, parachutes=parachutes)


def unchecked_joints(structure: Structure) -> list[str]:
    """One line for every joint, or load at a joint, that gets no margin."""
    notes = []
    for joint in structure.joints:
        if joint.screws == 1 and np.isnan(joint.allowable):
            notes.append(f"{joint.name}: latch without screw_allowable, NOT CHECKED")
        elif joint.screws == 1:
            notes.append(f"{joint.name}: latch checked in tension only; V and M NOT CHECKED")
        elif np.isnan(joint.allowable):
            notes.append(f"{joint.name}: no screw_allowable, screw loads given but NOT CHECKED")
    return notes


# -- checking the file ---------------------------------------------------------------------------

# Every table of a structure file: the keys it must have, then the keys it may have.
TABLES = {
    "section": ("name length diameter wall weight", ""),
    "joint": ("name tag screws", "bolt_circle screw_allowable"),
    "mass": ("name section x weight", ""),
    "motor": (
        "section aft_offset thrust_at diameter length loaded_mass propellant_mass",
        "model average_thrust peak_thrust burn_time",
    ),
    "fins": ("section x count weight root_chord tip_chord span sweep", ""),
    "aero": ("nose_cp_fraction nose_drag_x cd_nose cd_body cd_fins cd_base body_lift", ""),
    "brake": ("section x area cd flaps cp_radius", ""),
    "anchor": ("section x", ""),
    "parachute": ("name diameter cd opening_factor worst_speed", ""),
    "ground": ("rest_x carry_x", ""),
}
LISTS = ("section", "joint", "mass", "parachute")  # written [[like this]] in the file
TEXT_KEYS = ("name", "tag", "section", "model", "thrust_at")
WHOLE_KEYS = ("screws", "count", "flaps")
POSITIVE = (
    "length diameter wall bolt_circle screw_allowable loaded_mass propellant_mass "
    "average_thrust peak_thrust burn_time root_chord span opening_factor worst_speed"
).split()
NOT_NEGATIVE = (
    "weight aft_offset count tip_chord cd_nose cd_body cd_fins cd_base body_lift area cd "
    "cp_radius"
).split()


def _check_value(key: str, value, fail) -> None:
    if key in TEXT_KEYS:
        if not isinstance(value, str) or not value:
            fail(f"'{key}' must be a non-empty text, not {value!r}")
        return
    if key == "carry_x":
        if not isinstance(value, list) or len(value) != 2:
            fail(f"'{key}' must be two positions, not {value!r}")
        for item in value:
            _check_value("x", item, fail)
        return
    if isinstance(value, bool) or not isinstance(value, int | float) or not np.isfinite(value):
        fail(f"'{key}' must be a finite number, not {value!r}")
    if key in WHOLE_KEYS and not isinstance(value, int):
        fail(f"'{key}' must be a whole number, not {value!r}")
    if key in POSITIVE and value <= 0:
        fail(f"'{key}' must be larger than 0, not {value}")
    if key in NOT_NEGATIVE and value < 0:
        fail(f"'{key}' must not be negative, not {value}")


def _check_table(kind: str, table, what: str, where: str) -> None:
    """Known keys only, every needed key there, every value of its kind."""

    def fail(message: str):
        raise ValueError(f"{where}: {what}: {message}")

    if not isinstance(table, dict):
        fail("must be a table of keys and values")
    needed, optional = (part.split() for part in TABLES[kind])
    for key in table:
        if key not in needed + optional:
            fail(f"unknown key '{key}'; known: {', '.join(needed + optional)}")
    for key in needed:
        if key not in table:
            fail(f"'{key}' is missing")
    for key, value in table.items():
        _check_value(key, value, fail)


def _check_tables(data: dict, where: str) -> None:
    """The shape of the file: tables, keys and the range of each value on its own."""
    known = ["gravity", "slices", *TABLES]
    for key in data:
        if key not in known:
            raise ValueError(f"{where}: unknown entry '{key}'; known: {', '.join(known)}")
    for key in known:
        if key not in data and key != "mass":
            raise ValueError(f"{where}: '{key}' is missing")
    g, slices = data["gravity"], data["slices"]
    if isinstance(g, bool) or not isinstance(g, int | float) or not 0 < g < np.inf:
        raise ValueError(f"{where}: 'gravity' must be larger than 0, not {g!r}")
    if isinstance(slices, bool) or not isinstance(slices, int) or slices < 1:
        raise ValueError(f"{where}: 'slices' must be a whole number of 1 or more, not {slices!r}")
    for kind in TABLES:
        if kind not in LISTS:
            _check_table(kind, data[kind], f"[{kind}]", where)
            continue
        items = data.get(kind, [])
        if not isinstance(items, list) or (kind != "mass" and not items):
            raise ValueError(f"{where}: '{kind}' needs one or more [[{kind}]] tables")
        for number, item in enumerate(items, 1):
            label = item.get("name", number) if isinstance(item, dict) else number
            _check_table(kind, item, f"{kind} '{label}'", where)


def _check_joints(data: dict, where: str) -> None:
    sections, joints = data["section"], data["joint"]
    if len(joints) != len(sections) - 1:
        raise ValueError(f"{where}: {len(sections)} sections need {len(sections) - 1} joints")
    for kind, key in (("section", "name"), ("joint", "tag")):
        values = [item[key] for item in data[kind]]
        twice = sorted({v for v in values if values.count(v) > 1})
        if twice:
            raise ValueError(f"{where}: two {kind}s have the same '{key}': {twice}")
    for joint in joints:
        what = f"{where}: joint '{joint['name']}'"
        screws = joint["screws"]
        if screws != 1 and screws < 3:
            raise ValueError(
                f"{what}: 'screws' = {screws}; a bending moment needs 3 or more, a latch is 1"
            )
        if screws == 1 and "bolt_circle" in joint:
            raise ValueError(f"{what}: a latch (screws = 1) has no 'bolt_circle'")
        if screws >= 3 and "bolt_circle" not in joint:
            raise ValueError(f"{what}: 'bolt_circle' is needed for a screwed joint")


def _check_geometry(data: dict, x_top: np.ndarray, x_bottom: np.ndarray, where: str) -> None:
    """Everything lies inside the section (or the rocket) it says it is in."""
    sections = {s["name"]: (k, s) for k, s in enumerate(data["section"])}
    total = float(x_bottom[-1])

    def fail(what: str, message: str):
        raise ValueError(f"{where}: {what}: {message}")

    for name, (_, s) in sections.items():
        if 2 * s["wall"] > s["diameter"]:
            fail(f"section '{name}'", f"'wall' = {s['wall']} m is thicker than the radius")
    placed = [(f"mass '{m['name']}'", m) for m in data.get("mass", [])]
    placed += [(f"[{kind}]", data[kind]) for kind in ("fins", "brake", "anchor", "motor")]
    for what, table in placed:
        if table["section"] not in sections:
            fail(what, f"'section' = '{table['section']}' is not one of {list(sections)}")
        k, s = sections[table["section"]]
        if "x" in table and not 0 <= table["x"] <= s["length"]:
            fail(what, f"'x' = {table['x']} m is outside section '{table['section']}'")
    for mass in data.get("mass", []):
        if mass["name"].strip().lower() == "motor":
            fail("mass 'Motor'", "the motor is added from [motor]; it would count twice")
    if not 0 < data["brake"]["x"] < sections[data["brake"]["section"]][1]["length"]:
        fail("[brake]", "'x' must be inside the section, not on its end")
    if sections[data["anchor"]["section"]][0] == 0:
        fail("[anchor]", "'section' cannot be the first one: it separates at deployment")

    motor = data["motor"]
    k, s = sections[motor["section"]]
    if motor["thrust_at"] not in ("fwd", "aft"):
        fail("[motor]", f"'thrust_at' must be 'fwd' or 'aft', not '{motor['thrust_at']}'")
    if motor["propellant_mass"] >= motor["loaded_mass"]:
        fail("[motor]", "'propellant_mass' must be less than 'loaded_mass'")
    if x_bottom[k] - motor["aft_offset"] - motor["length"] < x_top[k] - 1e-9:
        fail("[motor]", f"'length' plus 'aft_offset' do not fit in section '{motor['section']}'")
    if motor["diameter"] > s["diameter"] - 2 * s["wall"] + 1e-9:
        fail("[motor]", f"'diameter' is larger than the inside of section '{motor['section']}'")

    aero = data["aero"]
    if not 0 <= aero["nose_cp_fraction"] <= 1:
        fail("[aero]", "'nose_cp_fraction' must be between 0 and 1")
    if not 0 <= aero["nose_drag_x"] <= data["section"][0]["length"]:
        fail("[aero]", "'nose_drag_x' is outside the first section")
    if data["brake"]["flaps"] < 1:
        fail("[brake]", "'flaps' must be 1 or more")
    ground = data["ground"]
    for key in ("rest_x", "carry_x"):
        for x in np.atleast_1d(ground[key]):
            if not 0 <= x <= total + 1e-9:
                fail("[ground]", f"'{key}' = {x} m is outside the rocket (0 to {total:g} m)")
    if ground["carry_x"][0] == ground["carry_x"][1]:
        fail("[ground]", "'carry_x' needs two different positions")
