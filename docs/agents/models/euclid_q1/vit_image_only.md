# Image-only ViT baseline рядом с P_final

Готовые шесть state dict вынесены в [frozen model release `euclid_q1/vit_image_only/v1`](../../../../models/euclid_q1/vit_image_only/v1/README.md) с registry-манифестом, SHA-256 и отдельным frozen-конфигом `configs/nn/euclid_vit_image_only.yaml`. Ниже описан исходный протокол обучения и сопоставления.

## Вопрос и границы

Проверяем качество фотометрического красного смещения модели, которая получает только изображение Euclid `12 × 64 × 64`. Сравнение с `P_final` проводится на одинаковых object ID. Это сравнение систем: у `P_final` дополнительно есть фотометрическая таблица и CLIP-инициализация.

До заморозки прогнозов архитектура, параметры обучения и evaluation contract фиксированы. North уже использовался в разработке предыдущих моделей и считается historically exposed development-оценкой, а не новым blind test.

Follow-up: [протокол ViT-4 depth control и BandViT-4](vit_architecture.md).

## Модель

`ImageOnlyViT` содержит:

- patch embedding `8 × 8`: 64 patch-токена и CLS-токен;
- learned positional embedding, ширину 192, 6 pre-LN Transformer blocks, 6 attention heads и MLP 768;
- projection `192 → 256`, image availability flag и голову `257 → 256 → 128 → 200`;
- 3 004 040 обучаемых параметров, random initialization.

Восемь flux/error-каналов очищаются по четырём binary mask-каналам. Таблица, PHZ, side features, внешние веса и CLIP не подаются в модель.

## Обучение

- Исторический split `P_final`: 21 156 train и 1 071 zval объектов F/S; ID и `val_z` сверяются с `zval_split.npz` и релизом `processed_5m_v1`.
- Seeds: `20261025`, `20261026`, `20261027`, `20261028`, `20261029`, `20261030`; инициализация и training RNG используют historical offsets `seed + 9000` и `seed + 3000`.
- 40 фиксированных эпох без выбора best checkpoint; batch 128; AdamW `3e-4`, weight decay `1e-4`, warmup 5 эпох и cosine schedule; gradient clip 5.
- 200 бинов на `log1p(z)` в `[0, log1p(6)]`, soft-target cross-entropy, density reweight `0.5`, D4 augmentation.
- Точечный ансамбль: среднее шести per-seed медиан PDF. Ансамблевая PDF: равновесная смесь шести PDF.

Во время fit сохраняются только F/S history и final state. После всех шести states создаётся `training_complete.json` с SHA-256. Затем выполняется frozen inference; North reference values читаются только после `prediction_complete.json`.

## Общая оценка

Единый запуск `runtime.pipeline` подключает ViT как `kind: external`, а `P_final` как `kind: saved`. Сравнение выполняется по `object_id` с one-to-one join и согласованными reference/owner columns.

| Срез | Объектов | Назначение |
|---|---:|---|
| `split = FS` | 1 071 | Историческая development zval |
| `split = N` | 43 832 | Текущая North-панель после frozen inference |

Основные метрики: NMAD для `δ = (z_pred − z) / (1 + z)`, процент выбросов `|δ| ≥ 0.15`, median bias, MAE и RMSE. Сохраняются per-method значения и парные разности `ViT − P_final` с 2 000 whole-owner bootstrap replicates и seed `0`. Обязательные paired-панели и их размеры проверяются pipeline: отсутствующая или неполная панель делает запуск failed. Полные PDF и per-object predictions остаются на сервере; saved PDF дополнительно позволяют независимо проверить CRPS и coverage.

## Запуск и результаты

Из корня репозитория с размещёнными входными релизами:

```bash
uv run python -m runtime.pipeline \
  --config examples/configs/euclid_vit_image_only.yaml
```

Prefect создаёт результаты в `experiments/euclid_q1_vit_image_only_2026_12_14/<flow-run-id>/`: `report.html`, `metrics.csv`, `metrics.json`, `report-data.json`, `config_snapshot/` и `methods/vit_image_only/artifact.json`.

## Приёмка

- Все шесть final states и strict checkpoint reload успешны.
- Train/zval/N coverage совпадает с зафиксированными размерами, ID уникальны и совпадают между методами.
- PDF конечны, неотрицательны и нормированы; ensemble point равен среднему per-seed медиан.
- `training_complete.json`, `prediction_complete.json`, `provenance.json`, шесть states/history/meta и predictions включены в обязательный pipeline artifact manifest и проверены по SHA-256.
- Профильные unit-тесты, Ruff, mypy и `runtime.pipeline --check` проходят; научный запуск завершается через Prefect с кодом 0.
