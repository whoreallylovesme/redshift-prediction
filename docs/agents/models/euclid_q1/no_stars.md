# P_final_no_stars: протокол удаления predicted STAR

Документ фиксирует рецепт эксперимента. Числа объектов и метрики появляются только после научного
прогона и читаются из его audit/report-артефактов; заранее заданные значения здесь отсутствуют.

## Замороженное правило классификации

Для всех наборов используется единый frozen F/S-only классификатор
`euclid_q1/fs_honest_classifier/v1` и его опубликованный calibrator. Входы — подготовленные
`pixel84` и `pfinal514`; решение — `argmax` **calibrated** вероятностей. Пороги, отдельные правила
для полей и переключение на raw probabilities запрещены.

- `STAR = 0`: объект удаляется;
- `GALAXY = 1` и `QSO = 2`: объект сохраняется;
- спектроскопический класс, PHZ/SPE и photo-z не переопределяют prediction классификатора;
- конфликты спектроскопии и predicted class накапливаются для позднего аудита без изменения
  selection во время эксперимента.

Входы заданы в `configs/nn/euclid_star_selection.yaml`; release и decision policy закреплены в
`photoz.training.star_selection` и записываются в `audit.policy`. Feature bundles:
`datasets/euclid_q1/classifier/features_fs.npz` и `features_n.npz`. Для воспроизведения признаков
закреплены `models/euclid_q1/p_final/P_final_20261025_state.pt`,
`datasets/euclid_q1/packets/normalizers.json` и
`models/euclid_q1/p_final/table_descriptor.npy`. Никакой fitting, calibration или выбор классификатора
на N в этом эксперименте не выполняется.

Для existing feature bundles builder пересчитывает до 64 ID на packet из native H5 на CPU.
Абсолютное расхождение конечных значений признаков ограничено `parity_feature_tolerance: 0.02`;
любое расхождение calibrated argmax class или превышение tolerance останавливает стадию без публикации
selection. Различия NaN-масок записываются отдельными счётчиками. Полный parity отчёт сохраняется
в `audit.json` после успешной проверки.

## Контракт selection

`runs/euclid_clip_p_final_no_stars/selection/selection.npz` содержит только kept-ID в одномерных
уникальных массивах `int64` с обязательными ключами:

`f_train`, `valid`, `cdfs`, `muse`, `hos`, `zval`, `north`, `nb`, `ho`, `d2`, `d3`, `d4`, `d5`,
`h6`.

Чтение выполняется с `allow_pickle=False`. Потребитель сохраняет исходный packet order: selection
задаёт маску по `object_id`, а не новый порядок строк. Перед применением маски проверяется, что ID
выбранного набора являются подмножеством ID соответствующего packet/pool.

- `f_train`, `valid`, `cdfs`, `muse`, `hos` применяются после вычисления legacy
  `fvalid_tiles`/known guards; фильтр не заменяет эти ограничения.
- `muse` и `hos` могут содержать kept-ID полного HO packet. Потребители дополнительно применяют
  legacy field/quality conditions, поэтому размеры финальных обучающих блоков не задаются заранее.
- `zval` — это в точности `zval.ids` из
  `runs/euclid_clip_p_final/P_final/P_final_20261025.json` минус predicted STAR. Новый RNG,
  повторный stratified split и добор объектов до прежнего размера запрещены.
- Поле N используется только для test/evaluation. Оно не влияет на классификатор, selection policy,
  обучение photo-z или выбор гиперпараметров.

Audit и downstream meta/report сохраняют path и SHA-256 `selection.npz`, а также counts по наборам.
`selection/audit.json` описывает kept-ID исходных панелей до downstream guards. Фактические размеры
после legacy quality/dedup/tile guards и zval split записываются отдельно в `deep_counts`, `n_train`
и `star_selection.applied` model metadata. Нельзя подставлять исторические размеры P_final или
выдавать длину kept-ID за окончательный train.

## Объём фильтрации

Фильтр применяется к supervised train и fixed `zval`, затем ко всем test/inference panels:
`valid`, `north`, `nb`, `ho`, `d2`, `d3`, `d4`, `d5`, `h6`, `zval`. Классические модели получают
тот же selection для своих обучающих строк, валидации и prediction panels. Отчёт использует те же
kept-ID и не восстанавливает удалённые объекты через baseline или внешние каталоги.

CLIP pretrain остаётся полным as-is: оба seeds `20261025` и `20261026`, прежний unlabelled SSL
resource и прежний `configs/nn/euclid_clip_pretrain.yaml`. `star_selection` не передаётся в
materialized pretrain configs. Predicted STAR из SSL не удаляются.

## Prefect flow и выходы

Канонический вход:

```bash
uv run python -m runtime.pipeline \
  --config examples/configs/euclid_clip_p_final_no_stars.yaml --check

# Научный расчёт выполняется на gpu в отдельном новом runs_root.
uv run python -m runtime.pipeline \
  --config examples/configs/euclid_clip_p_final_no_stars.yaml
```

Порядок стадий:

1. **Selection** — `fit_euclid_stage` dispatch `model: euclid_star_selection` в
   `photoz.training.star_selection.run_build`. Повторный запуск пропускает стадию только при наличии
   завершённого `selection/audit.json` и `selection/selection.npz`; один файл без другого не считается
   завершённым результатом. Builder пишет во временный sibling-каталог и атомарно публикует полный
   комплект; прежний partial-каталог сохраняется с суффиксом `.incomplete-*`. При нестандартном
   `runs_root` путь к selection заново передаётся во все derived configs.
2. **CLIP pretrain** — два seeds as-is, результаты `clip_1m_<seed>/clip_state.pt`.
3. **Fine-tune** — шесть исторических пар `(clip_seed, seed)`:
   `(20261025, 20261025)`, `(20261026, 20261026)`, `(20261025, 20261027)`,
   `(20261026, 20261028)`, `(20261025, 20261029)`, `(20261026, 20261030)`.
   Остальные параметры P_final сохранены, включая 40 эпох, `z_reweight: 0.5`, frozen normalizers и
   table overrides. Tag и out_dir: `P_final_no_stars`.
4. **Standalone inference** — шесть сохранённых states, predictions в отдельном `inference/`.
5. **Classical** — CatBoost, RF, ANNz, LLR и GAM с тем же selection.
6. **Report** — сравнение с frozen baseline на совпадающих ID и сборка стандартных артефактов.

Все результаты пишутся под `runs/euclid_clip_p_final_no_stars/`; legacy
`runs/euclid_clip_p_final/` используется только как frozen baseline и не перезаписывается. Flow без
`euclid.selection` сохраняет прежний порядок и поведение P_final. Materialized YAML находятся в
`runs/euclid_clip_p_final_no_stars/configs/`; finetune, inference, classical и report сохраняют
`star_selection` при подстановке seeds и output paths.

Основные артефакты прогона:

- `selection/{selection.npz,audit.json}` — kept-ID, provenance и фактические counts;
- `P_final_no_stars/P_final_no_stars_<seed>.{json,_state.pt,_pred.npz}` — meta, state и predictions;
- `inference/P_final_no_stars_<seed>_pred.npz` — standalone predictions по отфильтрованным panels;
- `classical/<learner>/{predictions.npz,complete.json}` — пять классических моделей;
- `report/{facts.json,report.html}`, `report/tables/`, `report/figures/` и `report/metrics/`.

Имена state/prediction файлов следуют фактическому writer; обязательный инвариант — tag
`P_final_no_stars`, шесть seeds и отдельный новый runs_root.

## Baseline, метрики и сравнение

Frozen baseline задаётся в `configs/euclid_q1/report_no_stars.yaml`:

- `baseline_tag: P_final`;
- `baseline_pred_dir: runs/euclid_clip_p_final/inference`;
- `baseline_meta_dir: runs/euclid_clip_p_final/P_final`.

Baseline — опубликованные predictions/meta P_final, а не переобученная модель. Для каждого сравнения
P_final_no_stars и P_final объединяются по `object_id` на kept-ID соответствующей панели. Одинаковыми
должны быть ID, источник labels, seeds и правило ensemble aggregation. Удалённые predicted STAR не
входят ни в новый метод, ни в baseline этой пары. Нельзя сравнивать метрики нового подмножества с
историческими метриками P_final на его исходном составе.

Для каждой доступной панели report сохраняет фактический `n`, NMAD, долю выбросов и bias по общим
определениям проекта, а также предусмотренные соответствующим отчётом доверительные интервалы и
разности относительно baseline. Bootstrap группировки и seeds наследуются от P_final; состав ID в
повторе остаётся общим для сравниваемых методов. Аналогичное правило общей маски применяется к
Phosphoros, PHZ и classical comparisons: внешний метод не меняет границы эксперимента.

## Ограничения интерпретации

- Фильтр удаляет **predicted** STAR, а не истинные звёзды. Ошибки классификатора могут удалить
  галактику/QSO или оставить звезду; calibrated argmax не является доказательством класса.
- Изменяется состав выборки. Улучшение или ухудшение метрики отражает совместный эффект фильтрации и
  дообучения, поэтому обязательно сравнение с baseline на тех же ID.
- SSL pretrain намерено сохраняет predicted STAR; эксперимент проверяет фильтрацию supervised и
  evaluation panels, а не очищает всё обучение представления.
- `zval` остаётся повторно используемой development-выборкой фиксированного P_final split. Удаление
  строк не превращает её в новый независимый holdout.
- N и другие test panels не используются для выбора policy. Историческая disclosure-оговорка
  классификатора и P_final сохраняется.
- Конфликты со спектроскопией — отдельный последующий аудит ошибок фильтра. До завершения эксперимента
  они не служат основанием для ручного восстановления или удаления ID.

## Малые проверки кода

```bash
uv run python -m unittest \
  tests.test_euclid_clip_no_stars_flow tests.test_euclid_clip_flow -v
uv run ruff check lib/config/euclid_clip.py photoz/euclid_clip_flow.py \
  tests/test_euclid_clip_no_stars_flow.py
```

Эти проверки используют synthetic/temp files и mocked scientific stages. Они не заменяют серверный
прогон, проверку SHA входных данных и downstream integration tests selection consumers.
