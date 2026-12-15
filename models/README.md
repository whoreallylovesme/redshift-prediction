# Versioned model registry

`models/` хранит небольшие production-артефакты в Git: веса, калибраторы и метаданные, которые нужны для воспроизводимого inference. Это не каталог результатов экспериментов и не место для datasets, predictions или image caches.

## Правила

- Ключ модели — `(model_id, release)`. Путь: `models/<model_id>/<release>/`.
- Релизы **append-only**. Изменение весов, калибратора или входной схемы создаёт новый release-каталог. Уже опубликованные веса не перезаписываются.
- Каждый release содержит `manifest.json` и все обязательные файлы. Манифест фиксирует loader, размеры и SHA-256 файлов, feature/class schema, окружение и provenance.
- Файлы внутри release лежат плоско, без подкаталогов. Рекомендуемый размер одного бинарного файла — до 20 MiB; Git LFS для текущих HGB/P_final не требуется.
- Обучение и оценка продолжают писать результаты в ignored `runs/` на локальной машине или сервере. Продвижение модели в registry — отдельный явный PR, а не автоматический этап обучения.
- Pickle загружается только из проверенных встроенных артефактов после проверки размера и SHA-256. Не используйте этот loader для непроверенных внешних pickle.

Текущий релиз:

```text
models/euclid_q1/fs_honest_classifier/v1/
├── manifest.json
├── model.pkl
├── calibrator.json
└── reproduction.json
```

Дополнительные inference-релизы:

- `models/euclid_q1/p_final/` — основной ансамбль P_final с нормировками и table descriptor;
- `models/euclid_q1/vit_depth4/v1/` — шесть image-only ViT-4 с manifest и image normalizer.

## Loader

```python
from lib.models.artifact_registry import load_pickle, model_file, read_release_manifest
from sklearn.ensemble import HistGradientBoostingClassifier

manifest = read_release_manifest("euclid_q1/fs_honest_classifier", "v1")
model = load_pickle(
    "euclid_q1/fs_honest_classifier",
    "v1",
    expected_type=HistGradientBoostingClassifier,
)
with model_file("euclid_q1/fs_honest_classifier", "v1", "calibrator") as path:
    print(path)
```

`read_release_manifest` проверяет идентичность release, `model_file` — размер и SHA перед возвратом пути, `load_pickle` дополнительно проверяет тип модели. Все функции работают через `importlib.resources`, поэтому текущий каталог не влияет на загрузку.

## Добавление релиза

1. Создать новый каталог `<model_id>/<new_release>/`, не меняя старые.
2. Добавить веса и `manifest.json` по существующему образцу.
3. Проверить SHA-256 и загрузку в чистом checkout и из собранного wheel.
4. Добавить/обновить тесты, model card и конфигурацию inference.
5. Выполнить `uv run ruff check .`, `uv run mypy .`, полный unittest и `uv build`.

`lib/models/registry.py` остаётся реестром фабрик архитектур. `lib/models/artifact_registry.py` — отдельный реестр сохранённых release-артефактов.
