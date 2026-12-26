# QA report: CFD drag correction and design search (simulation-3)

## Кратко (RU)

- Вердикт: расчёты верны (кривая поправки, формы, приросты апогея, цена +0.1 кг, запас устойчивости перепроверены независимо). Блокеров нет.
- Главное: рекомендация Маха 0.3/0.75/0.85 не выдерживает «чужую» истину (не из теории): для cs1/cs2a ошибка апогея до -29 м против -10 м у 0.3/0.6/0.9. Не выдавать её как твёрдую.
- Второе: выгрузки (CSV, картинки) по отдельности не говорят, что масса постоянна / устойчивость не проверена / CFD синтетический или не проверен / выше потолка 3000 м.
- Мелочи: отрицательный cx из CFD принимается; разрыв на пороге 0.01; в summary.csv не записаны --cg и --cfd, повторный запуск затирает файлы.

## Defects
- major D1 `common/design_search.py`/`runs/design_search.py:147-168,249-330`, `runs/cfd_curves.py:66-102,228-237`: caveats are absent from stand-alone outputs. summary.csv, best.csv, sweep.csv, cx.csv, components.csv/png say at most "dry_mass_held_kg"; no "stability not checked" (empty static_margin_cal only), no CFD/synthetic status, no 3000 m ceiling in components.png (title shows "+62 m, +203 m" for cs2b) or in any CSV except above_ceiling_m in summary.csv. methods.png is titled "curves from CFD at Mach ..." although all points are synthetic; cfd_mach_cx.csv (flyable with aero="cfd") carries no synthetic mark. Steps: open each file in output/cs2b/point/design_search and cfd_curves. Expected: each states its conditions.
- major D2 `runs/cfd_curves.py` / notes, recommendation 0.3/0.75/0.85: not robust to a truth that is not a transform of the theory (section 2). Expected: recommendation stated as conditional on the theory's transonic shape; for cs1/cs2a (max Mach 0.71/0.65) it puts two of three points above the flown range.
- minor D3 `runs/design_search.py:249-285`: summary.csv/best.csv do not record --cg or --cfd; a later run overwrites the same files.
- minor D4 `common/cfd_curves.py:114`, `:154-166`: negative cx (e.g. base -0.02) accepted and yields a negative part curve (ratio branch does not clip); mach=inf and cx=45 accepted. Negative total gives the misleading message "listed parts are not smaller than 'total'" (`:246`). xfail test added.
- minor D5 `common/cfd_curves.py:234-237`: ratio/difference switch is discontinuous in the theory value at 0.01 (0.060 vs 0.100 at M1.05 for theory 0.00999 vs 0.01001). No present part is near it.
- minor D6 `runs/design_search.py:216-221`: max_variables=5 is filled using one-at-a-time gains from points that violate the margin; with --cg the fin thickness (+7 m alone, above min_gain_m) is dropped silently.

## 3-7. Design search, labels, exchange rate, --cg, other session
- Zero change reproduces the case; all six reported best shapes rebuilt by hand (geometry, c(M), flight at 0.01 s): cs1 -13.9 / +11.1, cs2a +102.4 / +120.4, cs2b +61.6 / +202.6 m, identical to the tool's scenario. Fin trailing edge stays on the motor tube end, Aref unchanged, total length follows nose and tail, aft >= motor in the within-bounds designs (the "present values allowed" ones are below the motor diameter by design).
- Optimum: coarse grid, fine tail-length scan (and random restarts for cs1, cs2a within) reach the reported values within 1 m. Local optima exist (cs2a restart 2245 vs 2259 m; cs1 as-built 2563.3 vs 2566.3).
- Exchange rate by own flight, +0.1 / -0.1 kg: cs1 -41.06 / +41.35, cs2a -31.74 / +31.94, cs2b -31.45 / +31.00 m. Sign correct.
- --cg cs1 with made-up CG 1.12 m (start infeasible, margin 0.83 cal): finds feasible designs +16.5 / +39.7 m at margin 1.500 / 1.504. x_cp matches an own Barrowman sum within 0.5 mm (cs1/2a/2b); calibre = max diameter; sign correct. Assumes a shorter nose moves the whole CG forward by the full change.
- After the case change (constant brake drag, controller key): component_drag (4 samples), loads (--structure example; no cs1 structure file exists), design_search (search stubbed; full search covered by the --cg run) all run for cs1.
- Caveat for readers: nose and tail gains are largely artefacts of the build-up (stated in the author's notes, not in remarks.txt).

## Test results
Full simulation-3 suite (one run, after the other session's case change): 265 passed, 1 xfailed (D4), 0 failed, 0 skipped, 8:16. New file: tests/test_qa_design.py. Lint/format not run.

## 1. Ratio correction (verified, qa1_ratio.py)
- Hand-built piecewise-linear ratio curve, total-only, at M 0.1/0.3/0.45/0.6/0.75/0.9/0.95/1.2 on cs1: equal to code within 2e-16. Held constant outside 0.3..0.9, mask correct. Area conversion correct. Unsorted input sorted; exact duplicates refused; missing part stays at theory; lug absent on rocket refused.
- Near-zero switch: constant within one correction (no jump along Mach). Jump with respect to the input: theory 0.00999 vs 0.01001 at the CFD points gives c=0.060 vs 0.100 at M1.05 (same CFD). No cs part sits near 0.01 (cs1 tail 0.005 is additive).
- Accepted junk: negative cx (ratio branch does not clip; part goes negative), cx=45, mach=inf.

## 2. Methods and Mach numbers (qa2_methods.py, flown)
Flown apogee error (m), ratio method, synthetic truths, combined set 0.3/0.75/0.85 (level_factor, level_offset, slope, earlier, later, higher):
- cs1: 0.0, +1.6, -0.7, -3.5, +2.1, -0.2
- cs2a: 0.0, +1.0, -0.8, -1.8, +1.1, -0.1
- cs2b: 0.0, +0.9, -0.1, -5.1, +0.5, +0.6
Independent truths (own shapes: bucket_rise08, falling_then_rise, early_rise07, gentle), ratio, flown error (m):
- usual .3/.6/.9: cs1 -0.1/-7.6/-10.4/+0.8; cs2a +1.1/-3.0/-5.1/+1.3; cs2b -17.4/-35.3/-19.1/-12.1
- rec .3/.75/.85: cs1 +0.6/-10.9/-29.3/+0.1; cs2a -0.6/-9.3/-23.6/-0.8; cs2b -2.2/-0.6/-22.4/-1.3
- Linearised rms bound, rec set rank among 1330 choices under own truths: cs1 489 (18.9 m vs 9.8 for usual), cs2a 501 (12.7 vs 4.5), cs2b 53 (17.0 vs 22.2). Best under own truths: cs1 .3/.55/.7, cs2a .25/.5/.65, cs2b .3/.7/.85.
- Methods: ratio ~ additive (tie) > linear > theory survives in apogee error; quadratic is not clearly worse at .3/.6/.9 (flown cs1 max 3.5 vs ratio 10.4) but is bad with other points (+27 m).

