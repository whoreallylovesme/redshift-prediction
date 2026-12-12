# P_final: готовые веса

Здесь хранится основной ансамбль photo-z для Euclid Q1: шесть моделей, дообученных после CLIP-1M.
Это исходный `P_final`, а не экспериментальные варианты `mm03`/`mm01`. В Git включены
inference state dict и минимальные preprocessing-артефакты, без обучающих данных, серверных путей
и пообъектных прогнозов.

- 6 файлов `P_final_<seed>_state.pt`, по 3 470 473 параметра и 104 ключа состояния;
- 83 499 846 байт весов суммарно, каждый файл меньше 14 МБ, Git LFS не требуется;
- 200 бинов в `log1p(z)`, свободная голова, сохранена последняя из 40 эпох;
- итоговый точечный прогноз ансамбля — среднее `z` шести моделей, а не среднее логитов;
- [manifest.json](manifest.json) содержит seed, размеры и SHA-256 каждого файла;
- [normalizers.json](normalizers.json) — исходные замороженные нормировки без подгонки на N/F_VALID;
- [table_descriptor.npy](table_descriptor.npy) — исходный дескриптор полос формы `14×18`, float32.

## Загрузка

Из корня репозитория после `uv sync --frozen`:

```python
import json
from pathlib import Path

import numpy as np
import torch

from photoz.training.euclid_clip_finetune import load_finetuned

root = Path("models/euclid_q1/p_final")
manifest = json.loads((root / "manifest.json").read_text())
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
models = [load_finetuned(root / member["file"], device) for member in manifest["members"]]
table_descriptor = torch.from_numpy(np.load(root / "table_descriptor.npy")).to(device)
for model in models:
    model.eval()
```

`load_finetuned` использует `torch.load(..., weights_only=True)` и строгую загрузку state dict.
Для реального предсказания нужны нормированные изображения `12×64×64`, таблица `14×2`, дескриптор
полос `14×18` и маски доступности. Подготовка входов и запуск описаны в
[полном рецепте](../../../docs/agents/models/euclid_q1/README.md). Используйте приложенные
`normalizers.json` и `table_descriptor.npy` без повторной подгонки на новой выборке.
Исторические нормированные входы опубликованы в
[Euclid Q1 Photo-z 1M](https://huggingface.co/datasets/whoreallylovesme/euclid-q1-photoz-1m).

## Проверка целостности

```bash
uv run python - <<'PY'
import hashlib
import json
from pathlib import Path

root = Path("models/euclid_q1/p_final")
manifest = json.loads((root / "manifest.json").read_text())
for member in manifest["members"]:
    payload = (root / member["file"]).read_bytes()
    assert len(payload) == member["bytes"]
    assert hashlib.sha256(payload).hexdigest() == member["sha256"]
for asset in manifest["preprocessing"].values():
    payload = (root / asset["file"]).read_bytes()
    assert len(payload) == asset["bytes"]
    assert hashlib.sha256(payload).hexdigest() == asset["sha256"]
print("P_final: 6 checkpoints and preprocessing assets match manifest")
PY
```

## Контекст качества

На исторической development-выборке zval из 1 071 объекта F/S ансамбль имеет NMAD 0.0322546,
долю выбросов 5.696% и bias +0.0005483. Это повторно использованная выборка разработки, не blind
test. Оценки на поле N и HETDEX, состав сравнений и ограничения приведены в
[отчёте от 6 ноября 2026 года](../../../reports/weekly/2026-11-06/).

Лицензия репозитория относится к коду и не заменяет условия использования исходных данных Euclid
и других обзоров. Euclid Q1 распространяется по **CC BY-NC 3.0 IGO** для некоммерческого
использования с указанием **ESA Euclid/Euclid Consortium/NASA/Q1-2025**; DOI:
[10.57780/esa-2853f3b](https://doi.org/10.57780/esa-2853f3b). Сохраните
[upstream-условия и provenance](https://huggingface.co/datasets/whoreallylovesme/euclid-q1-photoz-1m/blob/main/SOURCES_AND_LICENSES.md)
при дальнейшем распространении.
