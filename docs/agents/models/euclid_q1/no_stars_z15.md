# P_final_no_stars_z15: протокол ограничения красного смещения

Эксперимент повторяет [P_final_no_stars](no_stars.md) и дополнительно удаляет разметку с
`z > 1.5`. Граница включительна: строки с `z == 1.5` сохраняются. NaN и отсутствующие значения
меток также сохраняются и не считаются основанием для удаления объекта.

## Frozen selection и область фильтрации

Builder `photoz.training.zmax_selection.run_build` не запускает classifier inference и не меняет
правило no-stars. Он читает только frozen selection:

- path: `runs/euclid_clip_p_final_no_stars/selection/selection.npz`;
- expected SHA-256: `75b74056faf0eb8feb48e23b1a4de555b6f576530e79ebd81dcc630eba27d132`.

Несовпадение SHA-256 останавливает сборку. Результат записывается в новый
`runs/euclid_clip_p_final_no_stars_z15/selection/selection.npz` и содержит те же 14 ключей, что
исходный selection. Downstream-потребители продолжают использовать существующий
`load_star_selection`; packet order и все legacy guards сохраняются.

Фильтр применяется к supervised train, fixed `zval` и всем test/inference panels: `valid`, `north`,
`nb`, `ho`, `d2`, `d3`, `d4`, `d5`, `h6`, `zval`. Источники меток и колонки D2–D5 заданы в
`configs/nn/euclid_zmax_selection.yaml`. Повторный stratified split и добор объектов запрещены.
CLIP pretrain остаётся полным as-is: selection и z-фильтр в materialized pretrain configs не
передаются.

## Prefect flow

Канонический вход — `examples/configs/euclid_clip_p_final_no_stars_z15.yaml`, новый runs_root —
`runs/euclid_clip_p_final_no_stars_z15`, tag — `P_final_no_stars_z15`. Ключ `euclid.report` в
рецепте отсутствует.

Порядок вычислительных стадий:

1. **Zmax selection** — dispatch `model: euclid_zmax_selection` в
   `photoz.training.zmax_selection.run_build`.
2. **CLIP pretrain** — оба seeds `20261025` и `20261026`, прежний unlabelled SSL resource и
   `configs/nn/euclid_clip_pretrain.yaml`.
3. **Fine-tune** — шесть исторических пар `(clip_seed, seed)`:
   `(20261025, 20261025)`, `(20261026, 20261026)`, `(20261025, 20261027)`,
   `(20261026, 20261028)`, `(20261025, 20261029)`, `(20261026, 20261030)`.
   Остальные параметры совпадают с no-stars, включая 40 эпох, `z_reweight: 0.5`, frozen normalizers
   и table overrides.
4. **Standalone inference** — шесть сохранённых states, predictions в отдельном `inference/`.
5. **Classical** — CatBoost, RF, ANNz, LLR и GAM с тем же z15 selection.

Fine-tune, inference и classical получают
`runs/euclid_clip_p_final_no_stars_z15/selection/selection.npz` через materialized YAML. Все
научные входы в конфигах относительные. Основные результаты прогона:

- `selection/{selection.npz,audit.json}`;
- `P_final_no_stars_z15/P_final_no_stars_z15_<seed>.{json,_state.pt,_pred.npz}`;
- `inference/P_final_no_stars_z15_<seed>_pred.npz`;
- `classical/<learner>/{predictions.npz,complete.json}`.

## Проверяемые ожидания

После frozen no-stars selection, z-фильтра и существующих downstream guards ожидаются
`zval = 922` и final `train = 19959`. Это заранее проверенные ожидания для контроля реализации,
а не результаты нового научного прогона. Фактические counts должны быть подтверждены audit и
model metadata после запуска.

## Малые проверки кода

```bash
uv run python -m runtime.pipeline \
  --config examples/configs/euclid_clip_p_final_no_stars_z15.yaml --check
uv run python -m unittest \
  tests.test_euclid_clip_z15_flow tests.test_recipes.RecipesTest.test_all_shipped_flows -v
```

Проверки используют synthetic/temp files и mocked scientific stages и не запускают обучение.
