# QA report: internal loads port (simulation-3)

## Кратко (RU)

- Вердикт: расчёт N, V, M по траектории верен, блокеров нет. Независимый пересчёт совпал до 1e-12, поиск худшего случая перебором без расхождений.
- Исправить до передачи конструкторам: стык без `bolt_circle` и замок с допустимой нагрузкой молча выпадают из проверки; опечатка в `thrust_at` молча значит "aft"; отрицательный `--gust` даёт угол атаки -90°; нет предупреждения о Mach > 0.8 (cs2b: 0.88).
- Расхождение сопротивления показано только на max q (+9 %), а на пассивном участке оно +38...52 %.
- Общая масса на N, V, M в полёте не влияет, влияет распределение: неучтённые 2.85 кг меняют N в стыках в разы.
- Расчётные нагрузки почти везде задаёт раскрытие основного парашюта с вручную заданной скоростью 35 м/с, а не моделирование.
- Набор тестов: 111 passed; с `tests/test_qa_loads.py` по нагрузкам 21 passed, 5 xfail (открытые дефекты).

## Verdict

Accept the computation; fix D1-D5 before the structures team uses its own file. No blocker.

## Verified correct (own calculation, no module helpers)

- **Sweep:** N, V, M at the 5 joints rebuilt from `api.flight_history` at first, rail, after rail, max thrust (t=0.04), max q (t=3.33), last burn, first coast, coast (t=10) and apogee samples. Maximum difference 5e-13.
- **State consistency:** q, thrust, mach, air speed, propellant and alpha belong to the same sample. Flight density and speed of sound equal the script ISA (all three cases use ISA). Burnt mass 0.990 kg equals the motor propellant.
- **alpha:** `atan(gust/V)`, 15 deg cap, zero on the rail; capped samples are printed (326 of 2289, 0.33-0.37 and 19.68-22.88 s), in the CSV and shaded on joints.png. Their largest q*alpha is 0.16 of the rest.
- **Worst case:** brute force over `loads_over_time.csv` for cs1: values, times, state columns, margin and sign classification, 0 mismatches.
- **Parachute:** `Cx q Cd A` checked by hand (main 1954 N at 35 m/s; Upper|Airbrake 1502.6 N). With a recovery scenario the simulated speeds are used (19.5 and 32.3 m/s, the pre-opening values).

## Consistency: flown against free body

| Sample | free body (m/s^2) | with flown mass | flight (T-D)/m | drag file / flown (N) |
|---|---|---|---|---|
| t=0.04 | 195.5 | 118.9 | 118.9 | 0 / 0 |
| max q | 20.2 | 11.5 | 12.3 | 73.2 / 67.4 |
| first coast | -24.6 | -13.8 | -10.0 | 90.4 / 65.6 |
| t=10 s | -7.5 | -4.2 | -2.9 | 27.5 / 18.7 |

- The gap is the structure mass (flight/structure 1.65 to 1.77) and, coasting, also drag (+38 % at burnout, +47 % at 10 s, +52 % at apogee).
- Applied drag is the structure file's split, not the flown one. Using the flown value changes N by at most 1.5 N at max q and 5.3 N at burnout (Rings|Narrower 19.4 N, 27 %). V and M do not change.
- A uniform mass scale does not change N, V, M in free flight. The distribution does. Putting the missing 2.85 kg at one place:

| Where | N at t=0.04, five joints (N) |
|---|---|
| as is | -30, -189, -269, 110, 30 |
| nose | -368, -465, -514, 67, 18 |
| lower tube | -18, -115, -164, 67, 18 |
| tail | -18, -115, -164, 417, 368 |

## Script envelope claims

- "3-6 times the flight bending": moment ratios 5.1, 5.3, 6.3, 3.5 at the first four joints, **1.7** at Rings|Narrower (0.39 against 0.23 N m). Shear ratios 1.7 to 10.
- Against the design values (flight plus parachute) the envelope is far lower at most joints (0.01-0.37): the parachute governs.
- **Lower|Rings tension 109.64 N against 108.37 N, explained.** The flight value is at t=0.04: peak thrust with q about 2 Pa. The envelope applies the same thrust at q = 33898 Pa; drag on the parts ahead of the joint lowers the acceleration, so the masses behind the thrust point pull less. Of the 1.27 N, q gives 1.03 and propellant 0.989 against 1.0 gives 0.24. So the top-speed envelope is not an upper bound aft of the thrust point: cs2b 100.7 against 92.2 N (9 %).

## Defects

### Major

**D1. Screwed joint without `bolt_circle` is silently not checked.** `common/load_forces.py:168`, `common/load_sweep.py:278-281`.
Steps: remove `bolt_circle` (or misspell it) from "Upper tube | Airbrake", run. Expected: error naming the joint and file. Actual: radius NaN, no screw and governing rows, no warning. `bolt_circle = 0` gives only numpy divide warnings.

**D2. A latch allowable is silently ignored.** `common/loads.py:132`, `common/load_sweep.py:278-281`.
Steps: `screw_allowable = 20` on the latch (`screws = 1`), or `screws = 2`. Expected: margin against the holding force (tension), or a refusal. Actual: no governing row. The developer notes ask the structures team for this value, and no field uses it.

**D3. Any `thrust_at` other than exactly "fwd" means "aft".** `common/load_forces.py:214`.
"front" and "Fwd" give thrust at 1.13 m instead of 0.73 m, without a message. The script compared case-insensitively.

**D4. Negative or NaN `--gust` is accepted.** `common/load_sweep.py:44-48`, `runs/loads.py:205`.
`gust=-10` gives alpha -90 deg at zero speed and -16.9 deg at 33 m/s, not marked capped. NaN makes every load NaN. Expected: refusal.

**D5. No Mach warning.** `runs/loads.py:105`. The script warns above Mach 0.8; cs2b reaches 0.88 (q 47.6 kPa) and the report says nothing. The other script warnings were also dropped (design angle above 15 deg, motor wider than its tube, load on a joint, "Motor" listed among masses).

### Minor

**D6. Crash when all free samples are capped.** `runs/loads.py:125`. `--gust 100`: `ValueError: zero-size array to reduction operation maximum which has no identity`, after the files are written, so no summary. Needs gust above about 67 m/s for cs1.

**D7. Drag mismatch shown at max q only.** `runs/loads.py:141-150`. Max q is powered (+9 %); coasting is +38 to +52 %. Print the coasting value too.

**D8. Rail samples are not marked where the worst case is read.** `common/load_sweep.py:280-300`, `runs/loads.py:250-262`, `plot_joints`. The flight tension and compression maxima at four joints are at t=0.04 on the rail. Only `loads_over_time.csv` has `on_rail`. The axial solve is valid there (alpha 0); the rail side load is not computed.

**D9. Input checks.** `common/load_forces.py:120-200`. Negative weight, negative length, wall larger than radius are accepted; `slices = 0` is a `ZeroDivisionError`; missing keys inside sections, joints, motor, aero, parachute give a bare `KeyError: 'weight'` without the file; duplicate joint tags are accepted and overwrite CSV columns (`runs/loads.py:104-108`, by code reading); fins with all dimensions 0 give NaN loads with numpy warnings only.

**D10. Motor mismatch is not reported.** Structure motor 1.476 kg, 0.404 m; flown 2060K570 1.685 kg, 0.488 m. The flown thrust is applied at the structure motor's end. Only the total mass line is printed.

**D11. Drogue without a simulated parachute uses the ballistic apogee speed.** `common/load_sweep.py:225-233`. 19.5 m/s against the typed `worst_speed` 50 m/s (6.6 times less q), labelled "simulated apogee". No effect on today's maxima (the main at 35 m/s governs), but it is not a worst case. Decision for the user: take the larger of the two.

**D12. Parachute q uses the script ISA, not the flight's atmosphere.** `common/load_sweep.py:238`, `common/load_forces.py:380`. Identical today (all cases are ISA); invalid above 11 km.

Observations, no action needed: stress is computed on every 4th flight sample (`runs/loads.py:234`), no change on cs1, cs2a, cs2b; any thrust above 0 removes all base drag, so N steps at burnout (script behaviour); no check that `scenario.recovery` matches the structure parachutes (matched by order).

## Robustness

2 sections, zero fins (count 0), mass at a section bottom (counted below the joint, consistent with the script), gust 0 (function level), mass outside its section (warns) work and close. 1 section is refused because of the anchor. Wind: only "zero" exists (`constant` is not a registered model), so a wind case could not be run.

## The developer's ten points (twelve listed in the notes)

| # | Point | Agree | Effect on V, M |
|---|---|---|---|
| 1 | Body lift not in CP | yes; margin print only | none |
| 2 | Nose planform D*L | yes | small (nose is 0.2 of 1.5 m) |
| 3 | Fin CP typed | yes | **noticeable**: fin force about 210 N in the envelope, 5 cm is about 10 N m |
| 4 | Diameter-change position | yes | **shear at Lower\|Rings** by about 14 N if it crosses the joint; moment small |
| 5 | Base drag | yes | none (N only) |
| 6 | No compressibility | yes; add the warning (D5) | **noticeable** for cs2b and faster |
| 7 | Screw model | partly: V/n or 2V/n depends on how screws take load | screws only |
| 8 | Chute inertia, anchor force | yes | small while the nose is light |
| 9 | Infinite mass errs high | yes | **largest**: governs design V and M |
| 10 | Quasi-static | yes | **can be large**, direction: gust overshoot raises M; not quantified |
| 11 | Envelope does not bound | yes, reproduced | N only here |
| 12 | Screening stress | yes | none |

Missing from the list: the mass distribution (table above); it moves V and M as much as points 3 and 9 can.

## Tests

- Full suite (before adding the QA file): `111 passed in 320.41s`. No failures, ours or others.
- `tests/test_qa_loads.py` + `tests/test_loads.py`: `21 passed, 5 xfailed` (xfail = D1, D2, D3, D4, D6, strict).
- ruff not run (not found).
- No existing file edited. `runs.loads` was run with output redirected to the scratchpad.
