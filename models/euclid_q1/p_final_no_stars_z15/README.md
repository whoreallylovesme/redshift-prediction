# P_final_no_stars_z15: готовые веса

Шесть inference-моделей photo-z Euclid Q1, дообученных после CLIP-1M. Из supervised train,
zval и evaluation-панелей удалены predicted STAR от `euclid_q1/fs_honest_classifier/v1` и все
конечные метки `z > 1.5`. Метки `z == 1.5`, QSO/AGN и NaN/missing сохранены. В Git включены только
state dict, preprocessing и provenance, без обучающих данных и пообъектных прогнозов.

- 6 файлов `P_final_no_stars_z15_<seed>_state.pt`, по 3 470 473 параметра и 104 ключа состояния;
- 83 508 810 байт весов суммарно, каждый файл меньше 14 МБ;
- 200 бинов в `log1p(z)`, свободная голова, последняя из 40 эпох;
- итоговый точечный прогноз ансамбля — среднее `z` шести моделей;
- [manifest.json](manifest.json) содержит seed, размеры, SHA-256 и provenance;
- [normalizers.json](normalizers.json) — замороженные нормировки;
- [table_descriptor.npy](table_descriptor.npy) — дескриптор полос `14×18`, float32.

## Загрузка

Из корня репозитория после `uv sync --frozen`:

```python
import json
from pathlib import Path

import numpy as np
import torch

from photoz.training.euclid_clip_finetune import load_finetuned

root = Path("models/euclid_q1/p_final_no_stars_z15")
manifest = json.loads((root / "manifest.json").read_text())
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
models = [load_finetuned(root / member["file"], device) for member in manifest["members"]]
table_descriptor = torch.from_numpy(np.load(root / "table_descriptor.npy")).to(device)
for model in models:
    model.eval()
```

`load_finetuned` использует `torch.load(..., weights_only=True)` и строгую загрузку state dict.
Для предсказания нужны нормированные изображения `12×64×64`, таблица `14×2`, дескриптор полос
`14×18` и маски доступности. Входы и полный запуск описаны в
[рецепте](../../../examples/configs/euclid_clip_p_final_no_stars_z15.yaml).

## Проверка целостности

```bash
uv run python - <<'PY'
import hashlib
import json
from pathlib import Path

root = Path("models/euclid_q1/p_final_no_stars_z15")
manifest = json.loads((root / "manifest.json").read_text())
for member in manifest["members"]:
    payload = (root / member["file"]).read_bytes()
    assert len(payload) == member["bytes"]
    assert hashlib.sha256(payload).hexdigest() == member["sha256"]
for asset in manifest["preprocessing"].values():
    payload = (root / asset["file"]).read_bytes()
    assert len(payload) == asset["bytes"]
    assert hashlib.sha256(payload).hexdigest() == asset["sha256"]
print("P_final_no_stars_z15: 6 checkpoints and preprocessing assets match manifest")
PY
```

Лицензия репозитория относится к коду и не заменяет условия использования исходных данных Euclid
и других обзоров. Euclid Q1 распространяется по **CC BY-NC 3.0 IGO** для некоммерческого
использования с указанием **ESA Euclid/Euclid Consortium/NASA/Q1-2025**; DOI:
[10.57780/esa-2853f3b](https://doi.org/10.57780/esa-2853f3b). Сохраните
[upstream-условия и provenance](https://huggingface.co/datasets/whoreallylovesme/euclid-q1-photoz-1m/blob/main/SOURCES_AND_LICENSES.md)
при дальнейшем распространении.
