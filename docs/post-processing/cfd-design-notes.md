# CFD curves and design search: working notes

## Кратко (RU)

- Сделаны `utils/post_processing/cfd_curves.py` (поправка теоретической c(M) по CFD-точкам) и `utils/post_processing/design_search.py` (поиск формы с наибольшим апогеем), скрипты в `runs/`.
- CFD-данных нет: всё проверено на синтетике. Рекомендация по числам Маха: 0.3 / 0.75 / 0.85.
- Приросты (масса постоянна): cs1 +11 м, cs2a +120 м, cs2b +203 м (без требования "диаметр хвоста не меньше мотора"); с этим требованием -14 / +102 / +62 м.
- Центр масс неизвестен: оперение не оптимизируется, запас устойчивости не проверяется. Флаттер не проверяется.
- Приросты от хвостового конуса и носа во многом артефакт расчётной модели, не физика.

## Facts
- Nominal flights (0.01 s): cs1 2555.7 m, Mach 0.71; cs2a 2157.0 m, 0.65; cs2b 3495.2 m, 0.88. MC max Mach: 0.79 / 0.72 / 0.98.
- Step 0.05 vs 0.01: apogee within 0.6 m. Flights took 1.5 to 5 s each on the loaded machine.
- normal_force_coefficients is valid only for Mach <= 1.
- Current tail aft diameters are below the motor diameters (48.3 < 54, 59.2 < 75 mm).
- Another session added an air brake to cases and load_case.py at 02:14 during a run; one design run crashed on the half-loaded state; rerun fine, nominal apogees unchanged.
- --cg path verified on cs1 with a HYPOTHETICAL cg 1.0 m into scratch output: margin constraint 1.5 cal became active; about 15 min run. Pair directions now only near the constraint (edited after that run; unit tests re-passed, the cg run was not repeated).
- A project hook refused one `sed -i` on a scratchpad file; redone with Write.
- `tdd` skill not available; tests written first by hand. No ruff in this venv: lint/format not run.

## Tests
tests/post_processing/test_cfd_curves.py + tests/post_processing/test_design_search.py: 38 passed. Full suite not run.

## Method comparison, CFD at 0.3/0.6/0.9 (cs1 / cs2a / cs2b), 6 synthetic truths
| method | rms % (M<=1.2) | max % inside | max % outside | worst apogee error m (linearised) |
|---|---|---|---|---|
| ratio | 2.25/1.94/1.94 | 5.7/3.7/3.7 | 15.9/12.4/12.3 | 4.0/0.8/15.2 |
| additive | 2.27/1.96/1.96 | 5.8/3.7/3.7 | 15.9/12.5/12.4 | 4.6/1.7/15.2 |
| linear | 3.03/2.81/2.82 | 7.8/5.6/5.6 | 16.7 | 13.7/5.5/36.3 |
| quadratic | 7.07/6.93/6.98 | 5.7/4.0/3.9 | 36/35/35 | 2.7/2.1/19.8 |
| theory only | 8.4/7.6/7.6 | 15.5/14.5/14.5 | 20.6 | 131/95/195 |

## Mach choice (rms of apogee error bound, m)
Per case best: cs1 0.2/0.55/0.7, cs2a 0.2/0.5/0.65, cs2b 0.35/0.75/0.85. Common (smallest worst rms): 0.3/0.75/0.85 = 2.9; 0.3/0.6/0.85 = 4.1; 0.3/0.6/0.9 = 8.9.
