# Euclid baselines · v1

Frozen-релиз CatBoost, Random Forest, ANNz-подобного MLP, LLR, GAM и TabPFN из [недельного отчёта 8 декабря](../../../../reports/weekly/2026-12-08/report.pdf). Все артефакты являются sklearn-совместимыми estimators и загружаются общим `lib.models.artifact_registry.load_joblib`. Обучение при inference не выполняется.

## Вход и запуск

Вход — обычный Parquet или CSV с уникальным `object_id` и 39 числовыми колонками `feature_0` … `feature_38` в исходном порядке `euclid_native39_v1`. Это уже подготовленный модельный вход; никаких специальных NPZ-readers или отдельных преобразований в inference нет.

```bash
uv run python -m runtime.pipeline \
  --config examples/configs/euclid_baselines.yaml --check

uv run python -m runtime.pipeline \
  --config <рабочий-euclid-baselines.yaml>
```

В рабочем YAML заменить `options.source` на Parquet и `report.reference` на Parquet с `object_id,z`, либо убрать reference. Каждый метод использует один и тот же generic adapter `lib.inference.frozen:predict` и отличается только `variant`.

Прямой вызов без Prefect:

```python
from lib.models.artifact_registry import load_joblib

model = load_joblib("euclid_q1/euclid_baselines", "v1", "rf_weights")
z_pred = model.predict(frame[FEATURES])
```

CatBoost работает в `log1p(z)` с обратным `expm1`; RF, ANNz, LLR и GAM предсказывают `z`. Стандартизация хранится внутри соответствующих estimators. Отрицательные значения пяти CPU-методов обрезаются до нуля по исходному рецепту. TabPFN возвращает медиану в `log1p(z)` с обратным `expm1`.

## TabPFN

Требуется отдельная исходная pinned-среда: TabPFN 2.0.9, torch 2.10.0, scikit-learn 1.6.1, pandas 2.3.3, einops 0.8.2, huggingface-hub 0.36.2 и CUDA. Публичный checkpoint и ровно 21 156 F/S-строк контекста входят в estimator. Вызов `fit` только загружает этот контекст и не оптимизирует веса.

```bash
uv run python -m runtime.pipeline \
  --config examples/configs/euclid_tabpfn.yaml --check

uv run python -m runtime.pipeline \
  --config <рабочий-tabpfn.yaml>
```

Конфиг использует `resource: accelerator`.

## Целостность и происхождение

- Все файлы перечислены в `manifest.json` с размером и SHA-256; `load_joblib` проверяет их до десериализации.
- Random Forest занимает 253 951 330 байт и разделён на 16 сегментов до 16 МиБ. TabPFN estimator занимает 42 981 051 байт и разделён на 3 сегмента. Точный порядок ролей, суммарный размер и SHA-256 всего потока зафиксированы в `config.assembled_artifacts`.
- Общий размер весов release: 303 660 477 байт.
- Исходный вход SHA-256: `91e7b76b7cb1e24d67f06cca5354ca5a7333bf3f3cf992bfe7f5d0a4a99e3095`.
- Исходные SHA несжатых моделей и публичного checkpoint сохранены в `provenance.original_model_sha256` и `provenance.original_tabpfn_checkpoint_sha256`.
- Обучение: 21 156 объектов F/S; метки N в fitting не использовались. Исходный эксперимент: `euclid_q1_weekly_refresh_2026_12_08`.
- [Frozen replay](reproduction.json): все 43 832 объекта N для пяти CPU-методов и TabPFN; максимальное отклонение CPU `6.7e-16`, TabPFN `0.0`, повторного обучения нет.
