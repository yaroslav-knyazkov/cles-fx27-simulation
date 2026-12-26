# Fin sizing prototype: notes

## Кратко (RU)

- Прототип подбора оперения: карта размах x корневая хорда; критерии: запас устойчивости при нулевом угле
  атаки 1.5-6 кал, запас при 5 град с подъёмной силой корпуса не меньше 1.0 кал, демпфирование по
  моменту тангажа 0.05-0.3, угол атаки, флаттер. Цель - максимальный апогей.
- Пределы - наш выбор, не правило соревнований. Массы деталей - ПРИМЕР; модуль сдвига 5 ГПа - заглушка.
- Лучшее оперение: cs1 +89 м, cs2a +56 м, cs2b +46 м к апогею против нынешнего. Теперь ограничивает
  запас при 5 град (1.00-1.03 кал), а не 1.5 кал при нуле.
- Нынешнее оперение cs2b НЕ проходит: демпфирование 0.0498 при пороге 0.05 (на 0.4 %, в пределах
  точности модели); флаттер 1.53 при пороге 1.5. У cs1 и cs2a нынешнее оперение проходит.
- Плоская (planar) модель считает без подъёмной силы корпуса. Не проверено: 6DOF и крен, прочность
  корня, удар о землю, CFD (пример синтетический).

## How to run

    python -m runs.post_processing.fin_sizing cs1                  # search, several minutes
    python -m runs.post_processing.fin_sizing cs1 --cfd <file.csv> # only the fin named in a CFD file

Settings: `config/design/fins.toml` (unknown keys are refused). Masses: `config/mass_layout.toml`.
Code: `runs/post_processing/fin_sizing.py` and `utils/post_processing/fin_*.py` (settings, models,
cfd, flight, search, plots, report). Tests:
`tests/post_processing/test_fin_sizing.py`, `tests/post_processing/test_qa_fin_sizing.py`.

A full case takes about 4 to 7 minutes on 4 workers (about 950 point-mass and 8 planar flights).

## Equations and sources

- Normal force: the library's `normal_force_coefficients` (OpenRocket build-up), with the fins at
  4/beta above Mach 1 (`utils/case/normal_force.py`).
- Body lift at incidence (Galejs): `C_N,body = K (A_plan/A_ref) sin^2(a)`, K = 1.1, at the planform
  centroid of the body without fins. Source: OpenRocket thesis eqs. (3.26)/(3.27) as quoted in
  rocket-physics `dev/docs/openrocket-aero-proposal.md`, section 3.1 "Extension 2" (lines 351-362).
  No OpenRocket source copy was available: that its code uses the same K is from memory.
  The rest of the lift is taken as `C_Na a` at `x_cp`.
- Masses: fin plates from geometry (3-point Gauss along the span, exact); pitch inertia of N >= 3
  fins: N (own axial moment + half of the radial moment); parallel-axis theorem for the rest.
- Library damping non-dimensionalisation (`dynamics/loads.py::_damping`,
  `dev/docs/architecture-dof-ekf.md` 4.3): `M = q S d (d/2V) C_mq Q`.
- `C_mq = -2 sum_i C_Na,i ((x_i - x_cg)/d)^2`: each lifting part at arm l_i sees an extra angle of
  attack Q l_i / V. Quasi-steady component build-up (tail term of C_mq, Nelson, Flight Stability
  and Automatic Control, ch. 3; from memory). Nose and transitions are lumped at their CP the same
  way (approximation). Jet damping is the library's own.
- Damping ratio (Barrowman / Mandell, pitch moment alone): `zeta = c / (2 sqrt(k))`,
  `k = q S C_Na (x_cp - x_cg)/I`, `c = (q S d^2 (-C_mq)/(2V) + mdot (x_nozzle - x_cg)^2)/I`.
  `k <= 0` (unstable) gives no ratio and fails the lower limit.
- The angle of attack of the planar flight also feels the turning of the path
  (`a' = Q - Z a`); that frozen system (`Analysis.linear_at`) is only a test aid (planar free
  oscillation: frequency within 5 %, decay within 15 %). It is neither a criterion nor an output.
- Flutter: NACA TN 4197 (Martin, 1958), simplified rocketry form, with the factor-2 correction of
  the Apogee newsletter 291 formula. FROM MEMORY, no web access:
  `V_f = a sqrt(G (AR+2) (t/c)^3 / (1.337 AR^3 P (taper+1)))`, AR of ONE fin. The AR definition of
  TN 4197 (single fin or mirrored pair) was not verified against the original; a mirrored pair
  would give about 0.4 of these speeds. Other weaknesses: thin isotropic plate, mass centre at mid
  chord, subsonic, ignores sweep and mounting; composite G is not one number. Screening only.

## Choices made (not in the request)

- Limits: zero-incidence margin 1.5-6 cal; at 5 deg >= 1.0 cal (angle and limit are settings);
  damping ratio 0.05-0.3; alpha <= 15 deg; flutter margin >= 1.5. All judged from rail exit to
  apogee while faster than the cut-off.
- Speed cut-off 20 m/s; rail exit is always read, even below it (a remark says so).
- Lift-off margin (on the rail, full propellant, rail-exit Mach) is information only.
- A value within 3 % of its limit, either side, gets a "within model accuracy" remark.
- Non-fin part masses are scaled so dry_mass of the present design is kept; fins are not scaled.
- Wind 3 m/s headwind with +3 m/s gust at 15 m.
- The planar model takes one constant C_mq: the value at rail exit (where the gust is).
- Planar finalists: best passing design of each thickness/planform variant and the present fin;
  short list ranked by planar apogee in wind.
- CFD: static terms from the file; damping is the build-up's distribution scaled by the CFD/build-up
  slope ratio; body lift is added on top. `--cfd` evaluates only that fin.

## Results (EXAMPLE masses, placeholder shear modulus)

Span and chords in mm (root/tip). Margin = zero incidence, smallest-largest; "5 deg" = smallest
margin at 5 deg with body lift; flutter = smallest flutter margin; apogee = point mass, no wind
(planar with wind in brackets), m above ground. Verdict of every row below is "passes" unless said.

| Case | Fin | Span | Chords | t | Margin (cal) | 5 deg | Damping ratio | Flutter | Peak alpha | Apogee |
|---|---|---|---|---|---|---|---|---|---|---|
| cs1 | present | 80 | 100/100 | 2.5 | 3.66-4.76 | 2.60 | 0.061-0.089 | 1.86 | 5.2 | 2556 (2487) |
| cs1 | best | 75 | 40/40 | 2.0 | 1.95-3.78 | 1.08 | 0.072-0.129 | 1.70 | 5.6 | 2644 (2592) |
| cs1 | alt1 | 77.5 | 55/27.5 | 2.5 | 1.87-3.77 | 1.01 | 0.073-0.131 | 1.70 | 5.7 | 2641 (2590) |
| cs1 | alt2 | 70 | 50/50 | 2.5 | 1.99-3.59 | 1.11 | 0.071-0.126 | 2.47 | 5.6 | 2628 (2575) |
| cs2a | present | 80 | 100/100 | 2.5 | 3.44-4.57 | 2.45 | 0.058-0.087 | 2.03 | 5.5 | 2157 (2100) |
| cs2a | best | 80 | 40/40 | 2.0 | 1.70-3.51 | 1.00 | 0.069-0.130 | 1.72 | 6.0 | 2213 (2172) |
| cs2a | alt1 | 92.5 | 45/22.5 | 2.5 | 1.75-3.75 | 1.03 | 0.069-0.129 | 1.58 | 6.0 | 2209 (2167) |
| cs2a | alt2 | 100 | 40/20 | 3.0 | 1.74-3.82 | 1.02 | 0.070-0.131 | 1.96 | 6.0 | 2203 (2161) |
| cs2b | present (FAILS damping) | 80 | 100/100 | 2.5 | 2.54-4.31 | 1.51 | 0.0498-0.094 | 1.53 | 7.3 | 3495 (3360) |
| cs2b | best | 82.5 | 80/40 | 3.0 | 2.03-4.43 | 1.03 | 0.053-0.109 | 1.58 | 7.4 | 3541 (3419) |
| cs2b | alt1 | 80 | 62.5/62.5 | 2.5 | 2.08-4.41 | 1.06 | 0.053-0.109 | 1.65 | 7.4 | 3541 (3419) |
| cs2b | alt2 | 90 | 50/50 | 3.0 | 2.38-5.03 | 1.30 | 0.053-0.104 | 1.96 | 7.3 | 3519 (3390) |

Lift-off margin (information): cs1 3.58 present / 1.88 best; cs2a 3.37 / 1.62; cs2b 2.45 / 1.94.
Passing grid designs: cs1 208 of 956, cs2a 219 of 956, cs2b 56 of 989.

Reading the results:

- Apogee rises as the fin shrinks, so a limit sets the optimum: now the margin at 5 deg (1.00-1.08
  cal), with the 40 mm lower chord bound (cs1, cs2a). The 1.5 cal zero-incidence limit no longer
  binds for any best fin.
- Best and alt1 are within 4.5 m (0.2 m for cs2b): a tie; CFD, structure and manufacture decide.
- cs2b present fails damping by 0.4 % (0.0498 against 0.05): within model accuracy, but reported as
  a fail. Its flutter margin passes by 2 % (a shear modulus below about 4.8 GPa would fail it).
  cs2b has little room: damping of all listed fins is 0.050-0.053 at the lowest.
- cs2b already flies above its 3000 m ceiling; a better fin goes further above it.
- A 40 mm root chord carrying a 75-100 mm span is a root-strength question that is not checked.
- Swept fins reach behind the aft end: landing not checked (see the remarks of each run).

## CFD file

`data/aerodynamics/fin_cfd_cs1_present_SYNTHETIC.csv` (NOT CFD): header lines name the rocket
(`# rocket = cs1`, the file of `config/rockets/`), the fin, its dimensions and the reference area;
columns `mach,cn_alpha_per_rad,x_cp_m[,cx]` for the whole rocket. A file of another rocket is
refused. The table must cover the Mach range from rail exit while faster than the cut-off; no
extrapolation. Below the cut-off the end values are held. The synthetic example (slope x 0.93, CP
30 mm forward, cx x 1.05) moves the cs1 smallest margin by -0.37 cal (at 5 deg -0.34) and the apogee
by -37 m; verdict unchanged.

## Limits

- Barrowman-type build-up at zero angle of attack; body lift is added only to the margin at 5 deg.
  The planar flights use the library WITHOUT body lift: their alpha, settle time and apogee in wind
  are optimistic on stability at incidence.
- At 7.3-7.4 deg peak alpha (cs2b) the margin is below the 5 deg value.
- One C_mq for a planar flight, although it changes by about 20 % with CG and Mach.
- Planar is 3DOF in the wind plane: no roll, crosswind or thrust misalignment.
- Above Mach 1 (eu1) the flutter formula is outside its range, and the centre of pressure of a fin
  stays where it is (in reality it moves aft: the margin is on the low side).
- The point-mass grid uses a 0.05 s step (apogee within about 0.5 m of 0.01 s).
- The search refines only the two best variants of the coarse grid.

## One mass model and one lift model (26 Dec 2026, decided by the user)

Fin sizing and the 2D runs now share `utils/case/mass_layout.py` and `utils/case/normal_force.py`:

- The fins end at the end of the motor tube; the nozzle is 12.7 mm behind it. Fin sizing had the
  motor flush with the end of the tail cone (23 mm further aft on cs1 and cs2a, 9 mm on cs2b).
- Fin lift above Mach 1 is 4/beta with a tip loss; the library has 2/beta.
- One mass list, `config/mass_layout.toml`. `config/mass/<case>.toml` is gone, with its option to
  give only a CG and an inertia. Every rocket can be sized now, also eu1 and eu2.
