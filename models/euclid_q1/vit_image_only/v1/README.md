# Euclid Q1 ViT image-only · v1

Frozen-релиз шести `ViTImageRandom` из [PR #47](https://github.com/whoreallylovesme/redshift-prediction/pull/47). Веса загружаются через существующий `euclid_clip` и `load_finetuned`, как `P_final` и ResNet. Обучение при inference не выполняется.

## Модель и вход

`ImageOnlyViT` содержит patch embedding `8 × 8`, 64 patch-токена и CLS-токен, learned positional embedding, 6 pre-LN Transformer blocks шириной 192, 6 attention heads и MLP 768. Projection `192 → 256`, availability flag и head `257 → 256 → 128 → 200`. Каждый член имеет 3 004 040 параметров и 200 равных бинов `log1p(z)` от 0 до `log(7)`.

Вход остаётся входом `euclid_clip`: изображения `12 × 64 × 64` и маски доступности из packet. Таблица и side features не используются. Для каждого члена вычисляется медиана `p(z)`, затем шесть медиан усредняются арифметически в `ViTImageRandom_ensemble_pred.npz` через существующий `load_predictions(...).mean`.

## Конфигурация и запуск

Готовый frozen-конфиг: `configs/nn/euclid_vit_image_only.yaml`:

```yaml
architecture: vit_image_only
model_id: euclid_q1/vit_image_only
release: v1
seeds: [20261025, 20261026, 20261027, 20261028, 20261029, 20261030]
```

```bash
uv run python - <<'PY'
from pathlib import Path
from photoz.methods.euclid_clip import run_inference
run_inference(Path("configs/nn/euclid_vit_image_only.yaml"))
PY
```

`run_inference` загружает каждый `weights_<seed>` через registry с проверкой размера, SHA-256 и окружения, сохраняет предсказания членов и итоговый ensemble-файл в `inference.out_dir`. Для рабочего запуска пути к packets, PHZ и выходам заменяются в YAML. `clip_state: null` допустим для frozen inference; для обучения он по-прежнему обязателен.

Прямая загрузка одного члена:

```python
from pathlib import Path

import torch
from photoz.training.euclid_clip_finetune import load_finetuned

model = load_finetuned(
    Path("models/euclid_q1/vit_image_only/v1/ViTImageRandom_20261025_state.pt"),
    torch.device("cpu"),
    architecture="vit_image_only",
)
```

Окружение: Python 3.13.15, torch 2.10.0, numpy 2.4.2.

## Происхождение и метрики

- Шесть файлов `ViTImageRandom_<seed>_state.pt`, по 12 044 809 байт; общий размер 72 268 854 байт.
- Random initialization, 40 эпох, batch 128, `z_reweight=0.5`; 21 156 F/S-объектов для обучения и 1 071 F/S zval.
- Исходный эксперимент: `euclid_q1_vit_image_only_2026_12_14`, flow `6903a451-3b41-4f8d-8dc0-88328d7c6976`.
- F/S zval, 1 071: NMAD 0.05881168, выбросы 13.6321%, bias +0.00108517.
- North, 43 832: NMAD 0.04993686, выбросы 10.4901%, bias −0.00145803. Это историческая development-оценка, а не новый blind test.
- SHA каждого чекпойнта находится в `manifest.json` и совпадает с `provenance.original_model_sha256`.
- [Результаты frozen replay](reproduction.json) на всех 1 071 F/S и 43 832 N: NMAD N `0.04994010` против `0.04993686`, F/S NMAD `0.05872604` против `0.05881168`; выбросы N `10.4855%` против `10.4901%`, bias N `−0.00146439` против `−0.00145803`. Полное совпадение метрик с отчётом на заданной точности N есть, F/S NMAD отличается в четвёртом знаке; побитового совпадения нет.
