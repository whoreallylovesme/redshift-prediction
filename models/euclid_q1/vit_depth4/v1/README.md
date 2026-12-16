# ViT-4 image-only: готовые веса

Здесь хранится ансамбль из шести image-only ViT-4 для Euclid Q1. На North-панели из 43 832 объектов это лучший из обученных image-only вариантов; на F/S zval у ViT-6 NMAD ниже. `P_final` остаётся лучше обеих моделей на обеих панелях.

- 6 файлов `ViTDepth4Random_<seed>_state.pt`, по 2 114 312 параметра и 62 ключа состояния;
- 50 868 894 байт весов суммарно, каждый файл меньше 20 MiB, Git LFS не требуется;
- patch `8×8`, 64 patch-токена + CLS, width 192, 4 pre-LN blocks, 6 heads, MLP 768;
- только изображение `12×64×64`: flux/error/mask для VIS/Y/J/H, без таблицы и CLIP;
- 200 бинов в `log1p(z)`, сохранена последняя из 40 эпох;
- точечный прогноз ансамбля — среднее шести per-seed медиан PDF, ансамблевая PDF — равновесная смесь;
- [manifest.json](manifest.json) фиксирует seed, размеры и SHA-256 каждого файла;
- [normalizers.json](normalizers.json) — исторические замороженные нормировки изображений, общие с P_final.

## Загрузка

Из корня репозитория после `uv sync --frozen`:

```python
import torch

from lib.models.artifact_registry import model_file, read_release_manifest
from photoz.training.vit_image_only import load_frozen_state

manifest = read_release_manifest("euclid_q1/vit_depth4", "v1")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
models = []
for role in manifest.weight_roles:
    with model_file("euclid_q1/vit_depth4", "v1", role) as path:
        models.append(load_frozen_state(path, device, architecture="vit", depth=4))
for model in models:
    model.eval()
```

`load_frozen_state` использует `torch.load(..., weights_only=True)` и `strict=True`. Для реального предсказания нужны нормированные изображения `12×64×64` и булева маска доступности. Используйте приложенные `normalizers.json` без повторной подгонки. Подготовка входов описана в [протоколе](../../../../docs/agents/models/euclid_q1/vit_architecture.md), нормированные данные опубликованы в [Euclid Q1 Photo-z 1M](https://huggingface.co/datasets/whoreallylovesme/euclid-q1-photoz-1m).

## Проверка целостности

```bash
uv run python - <<'PY'
from lib.models.artifact_registry import model_file, read_release_manifest

manifest = read_release_manifest("euclid_q1/vit_depth4", "v1")
for role in manifest.weight_roles:
    with model_file("euclid_q1/vit_depth4", "v1", role):
        pass
with model_file("euclid_q1/vit_depth4", "v1", "normalizers"):
    pass
print("ViT-4: 6 checkpoints and normalizer match manifest")
PY
```

## Контекст качества

| Выборка | NMAD | Выбросы | Median bias |
|---|---:|---:|---:|
| F/S zval, 1 071 | 0.061138 | 14.006% | +0.001108 |
| North, 43 832 | 0.049193 | 10.171% | −0.000904 |

Обе панели использовались в разработке. Полное сравнение с ViT-6, BandViT-4 и `P_final`, paired bootstrap и provenance находятся в [протоколе архитектурного эксперимента](../../../../docs/agents/models/euclid_q1/vit_architecture.md).

Лицензия репозитория относится к коду и не заменяет условия использования исходных данных Euclid и других обзоров. Euclid Q1 распространяется по **CC BY-NC 3.0 IGO** для некоммерческого использования с указанием **ESA Euclid/Euclid Consortium/NASA/Q1-2025**; DOI: [10.57780/esa-2853f3b](https://doi.org/10.57780/esa-2853f3b).
