# ViT-4 depth control и BandViT-4

## Вопрос и границы

Follow-up к [image-only ViT baseline](vit_image_only.md) разделяет два изменения архитектуры при прежнем `P_final` protocol. Все методы сравниваются по `object_id` на одном matched roster. Таблица, PHZ, side features, CLIP и внешние веса в новые image-only методы не подаются.

North остаётся historically exposed development-оценкой. Его прогнозы, размер панели и метрики заморожены; North не используется для выбора архитектуры, checkpoint или гиперпараметров.

## Контроль глубины

`vit_depth4` использует `architecture: vit`, `depth: 4` и tag `ViTDepth4Random`: четыре pre-LN Transformer blocks вместо шести у исходного `ImageOnlyViT`. Остальные model/training parameters и historical RNG offsets наследуют baseline protocol. Сохранённый baseline подключается как `vit6`; обязательная пара `vit_depth4/vit6` изолирует изменение глубины в общем evaluation contract.

`band_vit4` использует `architecture: band_vit`, `depth: 4` и tag `BandViT4Random`. Пара `band_vit4/vit_depth4` сравнивает band-wise и исходное image представление при одинаковой глубине. Обе новые модели обучаются с random initialization.

## Физические band-входы

BandViT-4 получает четыре входа в порядке VIS, Y, J, H. Каждый вход имеет форму `3 × 64 × 64` и содержит flux, error и binary validity mask соответствующего физического фильтра. Маска относится к своему band и не смешивается с остальными тремя входами. Общий release tensor `12 × 64 × 64` остаётся источником этих каналов; нормированный model-input не заменяет physical flux/error данные релиза.

Quantile head в этот эксперимент не входит. Сохраняются 200-биновая softmax PDF на `log1p(z)`, per-seed медианы, среднее шести медиан как point prediction и равновесная смесь PDF как ensemble PDF.

## Обучение и closures

Для `vit_depth4` и `band_vit4` фиксированы:

- seeds `20261025`, `20261026`, `20261027`, `20261028`, `20261029`, `20261030`;
- 40 эпох без выбора best checkpoint, batch 128, AdamW `3e-4`, weight decay `1e-4`;
- warmup 5 эпох и cosine schedule, gradient clip 5, density reweight `0.5`, D4 augmentation;
- исторические train/zval split и release paths из image-only baseline;
- final state, history и meta для каждого seed, `training_complete.json`, `prediction_complete.json`, `predictions.npz` и `provenance.json` в обязательном artifact roster.

Сначала завершаются все шесть states и training closure, затем выполняется frozen inference. North reference values доступны только после prediction closure, как в baseline protocol.

## Saved методы и обязательные пары

`vit6` читает `y_pred` из `experiments/euclid_q1_vit_image_only_2026_12_14/6903a451-3b41-4f8d-8dc0-88328d7c6976/methods/vit_image_only/predictions.parquet`. `p_final` читает одноимённую колонку из `experiments/euclid_q1_weekly_refresh_2026_12_08/percentile_only_v1/joined_predictions.parquet`.

| Пара | Назначение |
|---|---|
| `vit_depth4/p_final` | ViT-4 относительно P_final |
| `band_vit4/p_final` | BandViT-4 относительно P_final |
| `vit_depth4/vit6` | Контроль глубины 4 против 6 |
| `band_vit4/vit_depth4` | Band-wise входы при depth 4 |

Для каждой пары обязательны панели `split = FS` с 1 071 объектами и `split = N` с 43 832 объектами. Отсутствующая или неполная панель делает запуск failed.

## Замороженная оценка

Основные метрики: NMAD для `δ = (z_pred − z) / (1 + z)`, процент выбросов `|δ| ≥ 0.15`, median bias, MAE и RMSE. Для сохранённых PDF доступны CRPS и coverage. Парные разности используют 2 000 whole-owner bootstrap replicates с seed `0`.

Все методы используют `object_id`, `z`, `tile`, slices `[split]`, split `matched` и role `development`; prediction column равна `y_pred`, кроме `p_final` у P_final. Результаты записываются в `experiments/euclid_q1_vit_architecture_2026_12_14/<flow-run-id>/`.

Generic config проверяется командой:

```bash
uv run python -m runtime.pipeline \
  --config examples/configs/euclid_vit_architecture.yaml --check
```

## Trainer API

Recipe задаёт `architecture` и `depth` при неизменном entry point `photoz.training.vit_image_only:run_method`. Generic `--check` проверяет flow schema и import entry point, но не выполняет обучение и не заменяет trainer schema validation и synthetic tests.

## Готовые веса

Ансамбль шести ViT-4 опубликован в [models/euclid_q1/vit_depth4/v1](../../../../models/euclid_q1/vit_depth4/v1/README.md). Release содержит state dict каждого seed, image normalizer и manifest с SHA-256.
