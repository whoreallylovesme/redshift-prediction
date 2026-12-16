# Euclid Q1 ResNet image-only · v1

Frozen-релиз ансамбля `ResNetImageRandom` из шести ResNet только на изображениях. Используется существующий `euclid_clip` inference и тот же `load_finetuned`, что для `P_final`; отдельного predictor или NPZ-адаптера нет.

## Конфигурация и запуск

Готовый конфиг: `configs/nn/euclid_resnet_image_only.yaml`. В секции `inference` заданы:

```yaml
architecture: resnet_image_only
model_id: euclid_q1/resnet_image_only
release: v1
seeds: [20261025, 20261026, 20261027, 20261028, 20261029, 20261030]
```

Запуск из корня репозитория:

```bash
uv run python - <<'PY'
from pathlib import Path
from photoz.methods.euclid_clip import run_inference
run_inference(Path("configs/nn/euclid_resnet_image_only.yaml"))
PY
```

`run_inference` загружает каждый `weights_<seed>` через registry с проверкой размера, SHA-256 и окружения, сохраняет предсказания каждого члена и собирает `<tag>_ensemble_pred.npz` в `inference.out_dir`. В ensemble-файле `<set>_z` — арифметическое среднее шести seed-медиан. Для рабочего запуска пути к packets, PHZ и выходам заменяются в YAML. `clip_state: null` допустим для frozen inference; для обучения он по-прежнему обязателен.

Прямая загрузка одного члена:

```python
from pathlib import Path

import torch
from photoz.training.euclid_clip_finetune import load_finetuned

model = load_finetuned(
    Path("models/euclid_q1/resnet_image_only/v1/ResNetImageRandom_20261025_state.pt"),
    torch.device("cpu"),
    architecture="resnet_image_only",
)
```

## Модель и вход

`ImageOnlyBinNet` — вариант существующего `BinNet` с тем же вызовом и state dict: `image_encoder` и head `257 → 256 → 128 → 200`. Каждый член имеет 2 922 376 параметров и 200 равных бинов в `log1p(z)` от 0 до `log(7)`. Табличные аргументы сохранены в общей сигнатуре `BinNet`, но на результат не влияют.

Вход остаётся входом существующего `euclid_clip`: изображения `12×64×64` и маски доступности из packet. Для каждого члена вычисляется медиана `p(z)`, затем шесть медиан усредняются арифметически в `<tag>_ensemble_pred.npz` через существующий `load_predictions(...).mean`.

Окружение: Python 3.13.15, torch 2.10.0, numpy 2.4.2. Обучение не повторяется.

## Происхождение и проверка

- Шесть файлов `ResNetImageRandom_<seed>_state.pt`, по 11 712 293 байт; общий размер 70 273 758 байт.
- Инициализация random, 40 эпох, 21 156 F/S-объектов; `z_reweight=0.5`; метки N при обучении не читались.
- Исходный эксперимент: `euclid_q1_resnet_image_only_2026_12_10`.
- Независимый численный replay на 43 832 N подтвердил агрегацию шести медиан и итоговые метрики: NMAD 0.04909047, выбросы 8.5622%, bias +0.00402860. Это историческая оценочная выборка N, а не новый blind test.
- SHA каждого чекпойнта находится в `manifest.json` и совпадает с `provenance.original_model_sha256`.
- [Frozen replay](reproduction.json) на всех 43 832 N через существующий `load_finetuned`: максимальное отклонение seed-медиан `5.15e-6`, итогового z `8.14e-7`; метрики отличаются менее чем на `1e-9`, обучение не повторялось.
