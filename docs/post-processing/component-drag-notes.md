## Кратко (RU)

- Прототип разложения сопротивления по компонентам в simulation-3 готов: `utils/post_processing/component_drag.py`, `runs/post_processing/component_drag.py`, `tests/post_processing/test_component_drag.py`.
- Новые тесты 12/12, весь набор simulation-3 111/111.
- Прогнаны cs1, cs2a, cs2b по 40 выборок Монте-Карло; графики проверены.
- Главный вклад у всех трёх: трение передней трубы.
- У cs2a/cs2b короткое хвостовое сужение почти не уменьшает донное сопротивление (в этой модели).

# Notes: component drag (simulation-3)

## Facts verified in code
- `friction_cd` = c_fc(M) * (body_term + fin_term) / S_ref, so the split by wetted area is exact and Mach independent.
- Library wetted area of the nose is the cone formula whatever the shape (haack here).
- Flight drag = q * S_ref * np.interp(mach, table); interpolation is linear, so parts split on the flown grid sum exactly.
- MC scales the whole `cx` by one factor per sample, so samples use the "scaled table" rule.
- Each sample flight costs 1.5-3 s on this laptop.
- `cs2b.toml` header says "transition increasing", but its geometry is one 0.08 tube (no transition ahead of the tail).
- No rocket config has a `launch_lug`, so that part never appears.
- Boattail f(gamma): cs1 tail gamma 3.08 -> zero pressure drag; cs2a 1.14 -> f=0.93; cs2b 1.06 -> f=0.97.
  f=0 needs tail length >= 3 x diameter change: cs2a 95 mm (now 36), cs2b 62 mm (now 22).

## Checks not available
- No ruff in simulation-3 venv or on PATH; only line length (<=100) checked by hand.
- Tests were written first but not run red before the module existed.
