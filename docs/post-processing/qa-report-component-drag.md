## Кратко (RU)

- Вердикт: принято. Блокеров и major нет, есть minor-замечания.
- Сумма частей, трение, донное и хвостовое сопротивление, импульс, max q и ранжирование совпали с независимым расчётом.
- Выигрыш от удлинения хвоста подтверждён внутри модели: cs2a +113 м (хвост 95 мм), cs2b +188 м (62 мм). Это свойство эмпирической формулы OpenRocket, нужна проверка CFD.
- Без донного сопротивления при работающем двигателе первое место устойчиво, порядок base / fins / хвост меняется.
- Тесты: 23/23 (12 разработчика + 11 QA).

# QA report: component drag (simulation-3)

Scope: `common/component_drag.py`, `runs/component_drag.py`, `tests/test_component_drag.py`. Added: `tests/test_qa_component_drag.py`.

## Test results
`pytest tests/test_component_drag.py tests/test_qa_component_drag.py`: `23 passed in 183.29s`. Full suite not run (other agents active on this 8 GB laptop). The `runs.component_drag` command line and its figures were not run by QA.

## 1. Sums
- Parts vs build-up on Mach 0.05-3.0: cs1/cs2a/cs2b agree within 2.2e-16, and equal the flown table.
- Parts vs flown drag to apogee: covered by developer tests; QA added a dispersed (scaled cx) Monte Carlo sample per case: factor equals the sample's scale, no unassigned part, sum equals history drag (rtol 1e-9).
- CFD-like table: explicit unassigned part (developer test passes).

## 2. Friction, fins, base
- Own wetted areas (m^2): cs1 nose .03803, fwd .21363, mid .02210, aft .06328, tail .00622; cs2a fwd .34834, tail .00795; cs2b fwd .34784, tail .00534; fins .048.
- Body parts add to `geometry.wetted_area_body` (cs1 .343261, cs2a .394318, cs2b .391210).
- Own skin friction x area x form factor / S_ref reproduces every part's friction (rel. error < 7e-16). Fin form factor 1.0500 (1+2t/c); body 1.0247/1.0232/1.0234.
- `base` is the aft disk plus `base_step` (zero in all three). Boattail annulus pressure is in `tail_transition`, f = 0.000 / 0.931 / 0.969. Both match hand formulas.
- Library limitation, not a prototype defect: the nose area is the cone's, .03803 m^2; the Haack surface is .04942 m^2 (+30 %). Total c_d is low by about 2.5 % (cs1), 1.9 % (cs2a, cs2b), and the nose's ranking value by about 30 % (order of parts unaffected).

## 3. Impulse and max q (own solve_ivp point-mass, ISA, rail)
| case | apogee m (module / own) | impulse Ns | max q Pa | drag at max q N |
|---|---|---|---|---|
| cs1 | 2555.67 / 2555.64 | 427.64 / 427.65 | 32366 / 32366 | 67.41 / 67.41 |
| cs2a | 2156.96 / 2156.96 | 438.91 / 438.93 | 27023 / 27023 | 73.70 / 73.69 |
| cs2b | 3495.24 / 3495.15 | 944.40 / 944.44 | 47633 / 47622 | 150.16 / 150.18 |

Step 0.05 s (used by the Monte Carlo) changes impulse by < 0.2 Ns and drag at max q by < 0.1 N.

## 4. Ranking
Two parts per case rebuilt from QA's own c(M) (forward tube; base), 10 % less, apogee gain in m:
| case | forward tube (module / own) | base (module / own) |
|---|---|---|
| cs1 | 33.634 / 33.633 | 11.234 / 11.234 |
| cs2a | 35.654 / 35.655 | 6.992 / 6.992 |
| cs2b | 66.494 / 66.493 | 23.408 / 23.407 |

Steps 0.01 and 0.002 s and durations 40/70 s differ by at most 0.001 m. Nominal apogee moves 0.014 m at most between steps 0.01 and 0.001 s. Differences between parts are not numerical.

## 5. Boattail claim: confirmed within the model
Only tail length changed, aft diameter kept, c(M) rebuilt, flown at 0.01 s. dcd at Mach 0.5. Added tail mass not included.

| case | L/dD | L mm | half-angle | gain m | gain m, same total length | dcd boattail | dcd friction |
|---|---|---|---|---|---|---|---|
| cs2a (now) | 1.14 | 36.1 | 23.7 | 0 | 0 | 0 | 0 |
| cs2a | 1.5 | 47.5 | 18.4 | +20.7 | +23.0 | -.0175 | +.0012 |
| cs2a | 2.0 | 63.4 | 14.0 | +50.2 | +55.9 | -.0417 | +.0030 |
| cs2a | 2.5 | 79.2 | 11.3 | +80.8 | +90.2 | -.0660 | +.0048 |
| cs2a | 3.0 | 95.1 | 9.5 | +112.7 | +126.0 | -.0902 | +.0066 |
| cs2a | 4.0 | 126.8 | 7.1 | +107.5 | +127.9 | -.0902 | +.0103 |
| cs2a | 6.0 | 190.2 | 4.8 | +97.2 | +131.7 | -.0902 | +.0177 |
| cs2b (now) | 1.06 | 22.1 | 25.2 | 0 | 0 | 0 | 0 |
| cs2b | 1.5 | 31.2 | 18.4 | +40.2 | +43.6 | -.0151 | +.0011 |
| cs2b | 2.0 | 41.6 | 14.0 | +87.7 | +95.3 | -.0324 | +.0024 |
| cs2b | 2.5 | 52.0 | 11.3 | +137.0 | +149.0 | -.0497 | +.0037 |
| cs2b | 3.0 | 62.5 | 9.5 | +188.3 | +205.2 | -.0669 | +.0051 |
| cs2b | 4.0 | 83.3 | 7.1 | +181.2 | +206.8 | -.0669 | +.0078 |
| cs2b | 6.0 | 124.9 | 4.8 | +167.0 | +209.8 | -.0669 | +.0132 |
| cs1 (now) | 3.09 | 36.1 | 9.2 | 0 | 0 | 0 | 0 |
| cs1 | 1.5 | 17.5 | 18.4 | -41.3 | -45.0 | +.0226 | -.0017 |
| cs1 | 6.0 | 70.2 | 4.8 | -6.1 | +1.0 | 0 | +.0033 |

- Base drag does not change (aft diameter kept). Friction rises with length (more area, partly offset by the body form factor).
- "Same total length" (tube ahead shortened) shows the boattail effect without the added area.
- The effect is entirely the formula f = (3 - L/dD)/2, clipped to [0, 1] (Niskanen eq. 3.88): no dependence on Re, boundary layer or nozzle flow, a linear ramp with a kink. So the optimum at exactly 3 is built into the model. The direction is physically plausible; the metres and the threshold are unverified. Treat as a candidate for CFD, not a design result.
- Packaging: aft diameters (48.3, 59.2 mm) are smaller than the motors (54, 75 mm), so the whole longer tail must sit aft of the motor. The "same total length" variant may not fit the motor.
- The 10 %-per-part ranking (tail 12 / 20 m) does not show this: the tail's pressure drag can be removed almost entirely by geometry.

## 6. Power-on base drag (nozzle exit diameters are assumptions)
Own flight with `drag_buildup(burning=True)` during the burn. Apogee +12.6/+22.4 m (cs1, 30/40 mm), +8.4/+14.9 m (cs2a, 30/40), +42.5/+63.9 m (cs2b, 45/55). Gain for 10 % less, m:

| case | coasting order | with power-on |
|---|---|---|
| cs1 | fwd 33.6, base 11.2, fins 10.9, aft 9.8 | 30 mm: fwd, fins 11.0, base 10.1, aft 9.9; 40 mm: fwd, fins 11.2, aft 10.0, base 9.2 |
| cs2a | fwd 35.7, tail 12.2, base 7.0, fins 6.4 | fwd, tail, fins 6.5, base 6.2 / 5.6 |
| cs2b | fwd 66.5, base 23.4, tail 19.7, fins 16.1 | fwd, tail 20.3, base 19.7 / 17.8, fins 16.7 / 17.1 |

First place (all cases) and the tail's second place in cs2a are robust. The place of `base` against fins, aft tube or tail is not.

## 7. Percentiles, failed samples, seed
- `np.nanpercentile` 5/50/95 per part over flown samples: equals percentiles of the good rows (QA test with a forced failure; the failed sample is listed, its rows NaN).
- Same seed gives bit-identical results; another seed differs (QA test, workers=1; several workers not rechecked).
- Medians of parts need not add to the median total (expected).

## Defects (no blocker, no major)
1. Minor, `common/component_drag.py:128-140` (`split_table`, used per sample via `flight_drag`): with a CFD table that is not build-up x constant, a sample's cx scale goes entirely into `unassigned`. Steps: CFD table, `monte_carlo_drag`. Expected: part bands reflect the 10 % drag uncertainty, or the output says they do not. Actual: parts stay unscaled build-up. No shipped case uses CFD. Found by reading the code.
2. Minor, `runs/component_drag.py` (`plot_ranking`, `ranking.csv`): the outputs do not state "coasting base drag", though item 6 shows places 2-4 depend on it. Expected: a note in the title or printout.
3. Minor, `runs/component_drag.py` (`main`): `--samples 0` ends with "every Monte Carlo sample failed". Found by reading the code.

Outside scope: the `config/rockets/cs2b.toml` header says "transition increasing", the geometry has one 80 mm tube (already in the developer notes).

## Process notes
- Another session changed `config/cases/*.toml` and `common/load_case.py` (air brake) during testing; one QA run failed mid-edit with `unknown key(s) ['area_m2', 'drag_coefficient'] in Airbrake` and was repeated. The closed brake did not change the ranking values (module equals own brake-free model).
- One QA Bash command that redirected script output to scratchpad files through a variable path was denied; no file was written, and the scripts were then run printing to stdout only. Verbatim: `PreToolUse:Bash hook error: [bash "${CLAUDE_PROJECT_DIR}/.claude/hooks/block-bash-write.sh"]: Blocked: this Bash command performs a file write, but its target could not be resolved (a variable, a substitution, or a quoted path), and task worktree 'c:/users/knyazkovs/desktop/yaro/rocket-physics-worktrees/stage4-aero' is active — so it may land in the MAIN repo, bypassing block-main-repo-write.sh. Use the Write/Edit tool instead, or repeat the command with an absolute path inside c:/users/knyazkovs/desktop/yaro/rocket-physics-worktrees/stage4-aero.`
