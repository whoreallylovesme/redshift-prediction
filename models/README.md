# Реестр бинарных артефактов моделей

`models/` хранит production-артефакты, необходимые для воспроизводимого inference: веса, калибраторы, нормировки и метаданные. Результаты экспериментов, datasets, predictions и image caches размещаются в своих рабочих каталогах.

## Хранение

- Веса и сопутствующие артефакты храним непосредственно в Git. Git LFS сейчас не используем.
- Проектного лимита размера весов нет. Не дробим и не перепаковываем файл только из-за его размера.
- Позднее реестр планируется перенести на Hugging Face. До отдельной миграции публикуем бинарные файлы здесь по правилам ниже.
- Обучение продолжает писать checkpoints и результаты в `runs/` на локальной машине или сервере. Продвижение модели в `models/` — отдельное явное действие и отдельный PR.

## Структура и именование

Ключ модели — `(model_id, release)`. Канонический путь:

```text
models/<model_id>/<release>/
```

- `model_id` отражает проект и модель, например `euclid_q1/fs_honest_classifier`. Используем `snake_case`, без имён вроде `new`, `best` или `final_final`.
- `release` нумеруем как `v1`, `v2`, `v3` и так далее. Другую архитектуру или несовместимую входную схему оформляем как новый `model_id`.
- Внутри release файлы лежат плоско. Имена отражают роль: `model.pt`, `member_200.pt`, `normalizers.json`, `calibrator.json`.
- Релизы **append-only**. Новые веса, калибратор, нормировка, входная схема или loader требуют нового release-каталога. Опубликованные артефакты и их `manifest.json` не перезаписываются.
- Один PR добавляет один release. Экспериментальные варианты не смешиваются в одном каталоге.

Пример:

```text
models/<model_id>/<release>/
├── README.md
├── manifest.json
├── model.pkl
├── calibrator.json
└── reproduction.json
```

Существующий `models/euclid_q1/p_final/` использует исторический layout и остаётся на месте. Новые релизы создаются по канонической схеме из этого документа.

## Обязательный состав релиза

В новый release входят:

- inference-веса и все preprocessing-артефакты, нужные для применения модели;
- `manifest.json`;
- `README.md` с model card: назначение, входы и выходы, данные и протокол обучения, размер оценочной выборки, метрики с единицами, ограничения, условия использования и команда загрузки;
- при наличии — `reproduction.json` с результатом воспроизведения и ссылками на исходный запуск.

`manifest.json` содержит как минимум:

- `format_version`, `model_id`, `release`, `task`, `loader` и `weight_roles`;
- `artifacts`: относительный `path`, точный размер `bytes` и SHA-256 каждого файла модели и preprocessing;
- `input`: схему, dtype, shape и порядок признаков или каналов;
- `config`: архитектуру и inference-параметры;
- `environment`: версии Python и значимых зависимостей;
- `provenance`: полный SHA исходного кода, путь к конфигу, идентификатор dataset-релиза и обучающего запуска.

Пути в манифесте относительные, внутри своего release. Абсолютные серверные пути, токены и другие секреты в артефакты не включаем.

В Git попадают только inference state. Optimizer state, RNG state, `resume`-checkpoints, пообъектные predictions, обучающие данные и кеши остаются в каталоге запуска.

## Целостность и загрузка

- Перед коммитом пересчитываем размеры и SHA-256 после окончательного копирования файлов.
- Проверяем загрузку из чистого checkout и из собранного wheel, если модель входит в пакет.
- Делаем smoke inference на малом фиксированном примере и проверяем shape и конечность выхода.
- PyTorch-веса сохраняем как `state_dict` и загружаем через `torch.load(..., weights_only=True)` со строгой проверкой ключей.
- Pickle загружаем только из проверенных встроенных артефактов после проверки размера и SHA-256. Этот loader не предназначен для внешних непроверенных pickle.

Для релизов с общим manifest-форматом используем `lib/models/artifact_registry.py`:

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

`read_release_manifest` проверяет идентичность release, `model_file` — размер и SHA-256, `load_pickle` дополнительно проверяет тип модели. Для sklearn-compatible joblib-релизов используется `load_joblib`; сегментированные артефакты собираются через `materialize_artifact` с проверкой порядка ролей, суммарного размера и SHA-256. Загрузка через `importlib.resources` не зависит от текущего рабочего каталога. `lib/models/registry.py` остаётся реестром фабрик архитектур.

## Проверки и публикация

1. Создаём новый release-каталог и добавляем только относящиеся к нему файлы.
2. Заполняем манифест и model card, пересчитываем SHA-256.
3. Проверяем staged-состав до коммита:

   ```bash
   git status --short
   git add models/<model_id>/<release>/
   git diff --cached --check
   git diff --cached --stat
   ```

4. Выполняем профильные тесты модели и проверку реальной загрузки. Перед PR запускаем:

   ```bash
   uv run ruff check .
   uv run mypy .
   uv run --extra tracking python -m unittest discover -s tests
   uv build
   ```

5. Публикуем рабочую ветку и открываем PR в `main`. Перед push проверяем `git remote -v`; коммит и push выполняем по правилам корневого [AGENTS.md](../AGENTS.md).
6. В описании PR указываем `model_id`, release, назначение, источник весов, dataset-релиз, оценочную выборку и метрики, а также фактически выполненные проверки загрузки и inference.

Публикация в `models/` оформляется через PR. Самостоятельное слияние допускается только при действующем разрешении self-ship из корневых правил.

## Текущие артефакты

- `euclid_q1/fs_honest_classifier/v1` — канонический versioned release с общим loader.
- `euclid_q1/p_final` — ансамбль из шести PyTorch-моделей; загрузка, манифест и проверка целостности описаны в его [README](euclid_q1/p_final/README.md).
- `euclid_q1/vit_depth4/v1` — шесть image-only ViT-4 с canonical manifest и image normalizer; [model card](euclid_q1/vit_depth4/v1/README.md).
- `euclid_q1/euclid_baselines/v1` — CatBoost, RF, ANNz, LLR, GAM и TabPFN;
- `euclid_q1/resnet_image_only/v1` — шесть ResNet только на изображениях;
- `euclid_q1/vit_image_only/v1` — шесть ViT только на изображениях.
