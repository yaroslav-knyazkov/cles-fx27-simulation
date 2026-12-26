# Кратко (RU)

- Порт расчёта внутренних нагрузок (N, V, M) из MATLAB-скрипта в simulation-3, только новые файлы.
- Сверка с MATLAB R2026b пройдена (одиночные случаи, три перебора худших случаев, винты, напряжения): rtol 1e-9.
- Эталон: tests/reference/loads_matlab.csv; тесты tests/post_processing/test_loads.py: 17 passed.
- Угол атаки в траектории - допущение atan(порыв / воздушная скорость), не результат моделирования.
- Пример конструкции - заглушки скрипта, не FX27 (масса -39 % к лётной, статически неустойчив).
- ruff не запускался (не найден в окружении); полный набор тестов проекта не запускался.

# Files

- config/structure/example.toml
- utils/post_processing/: loads.py (mechanics), load_structure.py (structure file), load_forces.py (forces), load_sweep.py (flight states, envelopes, worst case), load_study.py, load_report.py
- runs/post_processing/loads.py
- tests/post_processing/test_loads.py, tests/reference/loads_matlab.csv
- scratch: matlab_check/ (make_check.py, loads_check.m, matlab_run.log, matlab_values.csv)

# Run

`.venv/Scripts/python.exe -m runs.post_processing.loads cs1 --structure example [--gust 10] [--design-angle 10]` (about 1 min).
Outputs in output/cs1/point/loads/: worst_case.csv, loads_over_time.csv, screw_study.csv, section_stress.csv, envelope.png, joints.png.

# Questionable points of the script (ported as is, proposals only)

1. Body lift enters the pitch balance but not normalSlopes, so the printed CP / static margin ignore it.
2. Body-lift planform of the nose taken as D*L (a full rectangle).
3. Fin CG and CP are one typed point; CP should follow from the fin geometry.
4. Diameter-change force is placed a quarter of the shorter section away from the step; that decides which side of a joint it is on.
5. Base drag uses the nose-base area at the tail (aft diameter is smaller) and is fully dropped while burning.
6. No compressibility/transonic correction.
7. Screws: radial screws carry the rocket-axis load in shear and part of V in pull-out; hypot of the two needs an allowable defined that way. Transverse share of a ring peaks near 2|V|/n, not |V|/n. Compression counted in screws although tubes may bear on each other (conservative).
8. Chute: canopy mass stays in the airframe as inertia; the whole canopy force goes to the anchor although the nose is braked by the same system; body drag ignored.
9. Infinite-mass opening force errs high.
10. Quasi-static: no pitch damping, no gust dynamic overshoot, alpha not a trimmed state.
11. The "worst case" combines top speed and peak thrust, which do not coincide, yet does not bound everything (propellant only 0/1: flight tension at Lower|Rings 109.6 N against 108.4 N).
12. Screening stress: no shear, buckling or holes.

# Needed from the structures team

Sections (length, diameter, wall, own weight), joints (screw count, bolt circle, allowable per screw and its direction, latch holding force), lumped masses with positions, motor position, fin geometry and weight, brake, anchor position, parachutes (diameter, Cd, Cx, opening speed), Cd split. Total mass must match the flown mass.
