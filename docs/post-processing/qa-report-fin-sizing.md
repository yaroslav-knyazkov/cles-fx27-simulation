# QA report: fin sizing prototype

## Кратко (RU)

- Вердикт: расчёт (массы, ЦМ, инерция, нормальная сила по Барроуману, C_mq, формула флаттера, выбор лучшего, CFD-подмена) воспроизводится независимо. Блокеров нет.
- Важно 1: запас 1.5 кал считается при нулевом угле атаки. С подъёмной силой корпуса (оценка) при 5 град на сходе с направляющей у лучших вариантов остаётся 0.6-1.0 кал.
- Важно 2: "демпфирование" в отчётах - это короткопериодическое с тягой. Показывать как коэффициент демпфирования следует моментное (Барроуман/Манделл); по нему нынешнее оперение cs2b (0.0498) не проходит 0.05, как и 24 из 122 проходящих вариантов.
- Флаттер: константа верна; нынешнее cs2b (1.53) требует G >= 4.8 ГПа и t >= 2.47 мм. Это скрининг, не доказательство.
- Мелочи: CFD-файл другой ракеты принимается молча; настройки проверяются не полностью.

## Verdict

Accepted as a prototype screen, not as a stability sign-off. No blocker. Own checks: scratch scripts (hand Barrowman, brute-force plate integration, own RK4 point-mass flight, linear time-varying short period) plus `tests/test_qa_fin_sizing.py`. `test_qa_fin_sizing.py` + `test_fin_sizing.py`: 61 passed. Full suite not rerun (as instructed).

## Confirmed

| Item | Result |
|---|---|
| Mass, CG, inertia before/after (present, best; 3 rockets) | own assembly equals the tool to 4 digits; dry_mass kept for the present fin |
| CG-only input | same mass/CG/inertia as the part list for a changed fin (diff < 1e-15); CG without inertia refused |
| Barrowman, low Mach | hand C_Na/x_cp equal the library. Margin at rail exit, present/best: cs1 3.66/1.53, cs2a 3.44/1.70, cs2b 2.54/1.56 cal |
| Speed cut-off | rail exit speeds 23.9-32.6 m/s over the whole grid, all above 20 m/s; the minimum is at rail exit with real Mach; nothing worse is hidden |
| C_mq | `-2 sum C_Na (l/d)^2` matches `loads.py::_damping` (M = qSd (d/2V) C_mq q) |
| Frequency/decay | planar flight equals own linear time-varying ODE after the gust (cs1 present: -1.75/-1.77, -0.75/-0.70, +0.15/+0.12 deg at 0.5/1/2 s) |
| Apogee | own integrator within 0.5 m for all six fins |
| Best vs neighbours | local scan (1.25 mm) finds at most +1.1 m; optimum is flat, variants tie. 1.5 cal binds for cs1, cs2b; 40 mm chord bound for cs2a |
| Gain split (mass/drag), m | cs1 29/59 (of 90), cs2a 23/32 (of 56), cs2b 18/45 (of 64) |
| Small-chord Reynolds | the build-up uses rocket-length Re. My crude chord-Re friction lowers apogee 24-68 m but the present fin loses more: gains become 109/69/83 m. Gain not an artefact of this |
| Grid verdicts | 0 mismatches between columns and `failed` |
| CFD hook | a file made from the build-up gives identical results (diffs <= 1e-6, planar too); wrong columns, NaN, negative slope, non-ascending Mach, missing header refused |
| Planar gust | AGL heights (not sea level), in the pitch plane, 0.23-0.24 s after rail exit, visible against a no-gust run; steps 0.005/0.0025/0.001 s change peak alpha by < 0.06 deg (all six fins) |

## Defects and risks

### Major

**M1. Margin at incidence (model limit, effect not stated).** `common/fin_sizing.py:156-166` (library build-up, zero alpha, no body lift). Peak alpha in the tool's own planar run is 5-7.5 deg at rail exit. Adding body lift (Galejs, K = 1.1, from memory; estimate) to the rail-exit margin:

| Fin | 0 deg | 3 deg | 5 deg | 7.5 deg |
|---|---|---|---|---|
| cs1 present / best | 3.66 / 1.53 | 2.96 / 0.98 | 2.60 / 0.74 | 2.24 / 0.52 |
| cs2a present / best | 3.44 / 1.70 | 2.78 / 1.22 | 2.45 / 1.00 | 2.13 / 0.80 |
| cs2b present / best | 2.54 / 1.56 | 1.85 / 0.91 | 1.51 / 0.61 | 1.16 / 0.31 |

Expected: the optimum's stability holds at the angles the tool itself predicts, or the report says by how much it does not. Actual: "margin 1.5 cal" only. Steps: compute `(N_fins_nose*x_cp + N_body*x_planform)/(N) - x_cg` with `N_body = 1.1 A_plan/A_ref sin^2(a)`. Recommendation: do not pick the 1.5 cal edge fin; print the margin at peak alpha.

**M2. Damping definition.** `common/fin_sizing.py:392-399`, `config/design/fins.toml:7-10`, notes "Choices made". See next section. `fin-sizing-notes.md` says a pitch-only floor of 0.05 changes no cs1 or cs2a verdict; it omits that it fails the cs2b present fin (0.0498) and 24 of 122 passing cs2b designs.

### Minor

- **m1. Lift-off margin below the limit.** cs1 best 1.43, cs2b best 1.46 cal with full propellant; reported minimum 1.53/1.56 (rail exit). Teams usually quote lift-off; print it.
- **m2. CFD file of another rocket accepted.** `common/fin_sizing.py:246-257` checks only five fin dimensions and x_cp <= length. A cs2a file applied to cs2b (identical present fins) is accepted: minimum margin 2.54 -> 2.27 cal. Expected: refusal (case/body identity in the header).
- **m3. Settings not fully validated.** `common/fin_sizing.py:78-109`: `gust = -2.0`, `settle_angle_deg = -1.0`, a misspelled extra key (`min_static_margin_call = 3`) and `refine = 2.5` are accepted. `runs/fin_sizing.py:59-62`: a step that does not divide the range goes past the bound (0.04-0.16 step 0.025 gives 0.165), and the bound remark then misses it. Refused correctly: negative G, step 0, misspelled required key.
- **m4. Marginal present fin not flagged.** `runs/fin_sizing.py:420-423`: "sits ON the constraint" is printed for best/alternatives only; cs2b present flutter 1.53 vs 1.5 gets only the generic G warning.
- **m5. Latent: cut-off can drop rail exit.** `common/fin_sizing.py:374-377`: if rail exit speed < 20 m/s, `margin_rail_cal` and the minimum silently come from a later, more stable instant. Does not occur for these rockets.
- **m6. Peak alpha meaning.** For cs1 present the peak (5.19 deg) is the steady headwind at rail exit, identical without the gust. In calm air the best fins reach 11.1 deg (cs1) and 9.5 deg (cs2a) near apogee (20-22 s, still above the cut-off), above the reported windy 5.7 and 6.0 deg; still under the 15 deg limit.
- **m7. Unstable designs "pass damping".** With k < 0 the thrust term can keep k + Zc > 0 (2/7/11 grid rows for cs1/cs2a/cs2b). Harmless now: they fail the margin.

## Damping (question 4)

With `a' = Q - Z a`, `Q' = -k a - c Q`: `zeta = (Z+c)/(2 sqrt(k+Zc))`, `Z = (qS C_Na + T - D)/(mV)`. The formula is a correct frozen-time linearisation, not an algebra error. Its interpretation is weak: with `w = V a`, `w' = VQ - (qS C_Na/(mV)) w + gravity`; `T - D` cancels. The thrust term is only "alpha = w/V falls because V grows". At rail exit `V'/V` = 3 1/s against a pitch frequency of 1.2-2.4 rad/s, so V (hence k) cannot be frozen while keeping V' in Z.

| Rail exit | pitch-moment only `c/(2 sqrt k)` | aircraft short period (Z = lift only) | tool (with thrust) |
|---|---|---|---|
| cs1 present / best | 0.089 / 0.148 | 0.107 / 0.169 | 0.735 / 1.159 |
| cs2a present / best | 0.087 / 0.130 | 0.108 / 0.154 | 0.828 / 1.184 |
| cs2b present / best | 0.094 / 0.129 | 0.117 / 0.154 | 1.074 / 1.347 |

Flight minimum, pitch-only: cs1 0.061/0.076, cs2a 0.058/0.069, cs2b **0.0498**/0.057.

Recommendation: show the pitch-moment-only ratio (Barrowman/Mandell convention, comparable with the usual 0.05-0.3 guidance) as THE damping ratio; show the short period, if at all, under its own name. Floor 0.05: cs1, cs2a verdicts unchanged; cs2b present fails by 0.4 % (within model accuracy), cs2b best passes. The upper limit 0.3 would not bind; the current 2.0 is inert. The user decides.

## Flutter (question 5)

From memory, no web: TN 4197 reads `(V/a)^2 = G / [39.3 A^3 / ((t/c)^3 (A+2)) * (taper+1)/2 * p/p0]`, G in psi, with `39.3 psi = 24 * 0.25 * 1.4 * 14.7 / pi`. `39.3/(2*14.7) = 1.337`, so the code's formula is exactly this, and the developer is right that a further factor 2 (Newsletter 291) is unsafe by sqrt(2). Units (Pa/Pa), static pressure `2q/(gamma M^2)`, taper and `AR = s^2/area` of one fin (rocketry convention) are consistent.

Caveats in the unsafe direction: G is a placeholder; the geometry says `profile = airfoil`, and a thinned section is less stiff in torsion than the flat plate assumed; elastic root/glue joint; sweep and CG position of swept tapered fins (assumed mid chord) ignored. Using root chord for t/c of a tapered fin is on the safe side. AR definition could not be verified against the primary source; if it meant a mirrored pair, speeds would be about 0.4 of those shown.

cs2b present (1.532): margin ~ sqrt(G) t^1.5, so it fails for G < 4.79 GPa or t < 2.465 mm (a 1.4 % thickness error). Treat as not demonstrated.

## Not checked

6DOF/roll; root strength; drag build-up against data; Galejs estimate against data; TN 4197 and Newsletter 291 originals; full test suite; a full rerun of the search (outputs checked as found on disk).
