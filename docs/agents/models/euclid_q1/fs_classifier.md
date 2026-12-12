# Euclid object classifier: model card и рецепт

## Что встроено

`EuclidObjectClassifier` классифицирует объекты Euclid на `STAR`, `GALAXY`, `QSO` через существующий `kind: external` в `runtime.pipeline`.

Production release: `euclid_q1/fs_honest_classifier/v1`.

- Модель: `HistGradientBoostingClassifier`, выбранный `fused_w0.5`.
- Вход: `pixel84 [N,84]` и `pfinal514 [N,514]`, строго в этом порядке; fused matrix `[N,598]`.
- Выход: raw и calibrated вероятности `[N,3]`, `y_pred`, `class_name`.
- Веса: `models/euclid_q1/fs_honest_classifier/v1/model.pkl`, 2 255 256 байт, SHA-256 `eda1a0d06db5bfd30f77246ba3ebd7e3898f4a3196afc999af11385a32667fc0`.
- Calibrator: `calibrator.json`, SHA-256 `94e4e56f88d247c03c30104256454ca0441da5c84394627aa8b0654040a93212`.
- Окружение: Python 3.13, scikit-learn 1.8.0, numpy 2.4.2, scipy 1.16.3.

Модель загружается через `lib.models.artifact_registry`: manifest, размер и SHA проверяются до `pickle.load`. Версия scikit-learn должна точно совпадать с manifest; несовместимое окружение отклоняется до десериализации. `models/` входит в Git, wheel и Docker context. Старые релизы не перезаписываются.

## Граница production API

Классификатор принимает готовый feature bundle `NPZ` с ключами `object_id`, `pixel84`, `pfinal514`. ID выравниваются по значению, а не по номеру строки. `pixel84` допускает NaN, `inf` запрещён; `pfinal514` должен быть конечным.

Подготовка изображений и P_final514 остаётся upstream-этапом. В PR не копируются `vendor/`, image chunks или одноразовые N-скрипты. Для повторного вычисления признаков нужен отдельный pinned input pipeline; он не смешан с model registry.

## Запуск через стенд

Конфиг frozen inference: `examples/configs/euclid_object_classifier.yaml`.

```bash
uv run python -m runtime.pipeline \
  --config examples/configs/euclid_object_classifier.yaml --check

uv run python -m runtime.pipeline \
  --config examples/configs/euclid_object_classifier.yaml
```

В рабочем YAML заменить `methods.fs_fused_w05_v1.options.features` на подготовленный NPZ. `report.reference` можно убрать или указать Parquet с `object_id,target`.

Результат `methods/fs_fused_w05_v1/`:

- `predictions.parquet` — ID, `y_pred`, `class_name`, `raw_prob_*`, `prob_*`;
- `provenance.json` — model/release, SHA модели, калибратора, признаков и прогноза;
- `artifact.json` — стандартный манифест стенда.

Метрики `accuracy`, `balanced_accuracy`, `macro_f1` подключены через `photoz.report:OBJECT_CLASSIFICATION`.

Прямой вызов без YAML:

```python
from photoz.models.euclid_object_classifier import EuclidObjectClassifier

classifier = EuclidObjectClassifier.load_frozen()
result = classifier.predict(pixel84, pfinal514)
print(result.probabilities, result.class_names)
```

## Повторное обучение на F/S

Адаптер: `photoz.training.euclid_object_classifier:run_method`. Конфиг: `examples/configs/euclid_object_classifier_train.yaml`.

Обязательные входы:

- `cohort_dir` с `train.parquet`, `validation.parquet`, `calibration.parquet`;
- `features` — feature bundle всех этих объектов.

Правила:

- fitting только на `train`;
- калибратор только на `calibration`;
- выбор только на `validation` по `(BA_F + BA_S)/2`, затем NLL и имя;
- grid `{pixel,pfinal,fused} × exponent {0,0.5,1}`;
- HGB: learning rate 0.05, 200 итераций, 15 листьев, min_samples_leaf 20, L2=1, seed 20261212;
- никакого refit на объединённых ролях и никакого автоматического обновления registry.

```bash
uv run python -m runtime.pipeline \
  --config examples/configs/euclid_object_classifier_train.yaml --check

uv run python -m runtime.pipeline \
  --config <новый-server-training-recipe.yaml>
```

Выход сохраняется в новый ignored `runs/`: все кандидаты, `model.pkl`, `calibrator.json`, `selection.json`, `train_report.json`, validation predictions и artifact manifest. Продвижение новой модели в `models/` делается отдельным release PR.

## Исходный эксперимент

Исправленная F/S-когорта: 19 511 → 18 960 объектов после удаления 551 повторного detection. Пространственный guard 10″ и owner/components disjointness. Роли: train 9 022, validation 3 223, calibration 3 374, test 3 341. Все четыре набора имеют все классы и F/S.

F/S feature bundle SHA-256: `3f3dae978803eb127c96806d398d33d81ab35c821dd7fc1cf20067831293910d`. Frozen model выбран из девяти заранее заданных кандидатов; validation mean F/S BA = 0.9293104604412681.

F/S test, N=3 341:

- accuracy 0.979946, balanced accuracy 0.925661, mean F/S BA 0.929849;
- QSO precision/recall/AP = 0.8943/0.8527/0.9292.

N, общие ours–PHZ ID, N=57 309:

- balanced accuracy 0.92908 против 0.67435;
- QSO precision/recall/AP = 0.79956/0.82555/0.86532 против 0.20099/0.24943/0.21355;
- paired whole-owner ΔBA = +0.25473, CI95 [+0.24755,+0.26268].

Общие ours–SPE ID, N=49 792: BA 0.93157 против 0.47784. Общие все три, N=48 748: BA 0.93224/0.67789/0.47493 для ours/PHZ/SPE.

## Обязательные ограничения и отклонения

- N historically disclosed: это не новый pristine blind test и не production adoption.
- N CI — **whole-owner**, не whole-component. Точечные метрики это не меняет.
- F/S test — development holdout; исторический P_final имеет собственную историю.
- Test labels использовались для стратификации и дообучающего split audit, но не для fitting/selection/calibration. Prediction/evaluation разделены closure.
- F/S использовал float16 image cache, N extraction — float32 physical chunks; численный input path не побитово одинаковый.
- Исходный training audit проверял hashes, калибровку сохранённых probabilities, метрики и selection, но не был независимым refit/raw-forward.
- PRIMUS AGN — QSO/AGN proxy; F=PRIMUS и S=SDSS в этой когорте, поэтому field/source эффекты смешаны.
- Один HGB seed; seed stability не оценивалась.
- Калибратор ухудшил BA/NLL/Brier на N. Raw показан только как диагностика; переключаться на raw по N нельзя.
- PHZ/SPE — baselines, ground truth для оценки — DESI reference.

Это исследовательский release с проверенным inference-контрактом, а не заявление о готовности ко всему каталогу Euclid.

## Проверки

- Registry: SHA, размер, безопасные пути, release identity, tamper до десериализации.
- Frozen forward: классы, размерность, NaN/inf, вероятности и argmax.
- External adapter: Parquet, provenance и artifact manifest.
- Training adapter: synthetic F/S-only end-to-end без чтения test role.
- Полный Prefect frozen pipeline: predictions, artifact и HTML-отчёт.
- Полный F/S Prefect training: выбран `fused_w0.5`, criterion 0.9293104604412681; model и calibrator SHA побайтово совпали с release (`reproduction.json`).
- `uv run ruff check .`, `uv run mypy .`, полный unittest, `uv build` и загрузка из wheel.
