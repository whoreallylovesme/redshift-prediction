# Регрессия по изображениям и таблицам

Проект оценивает фотометрическое красное смещение (photo-z) по SDSS Teddy/Happy и Euclid Q1. Один YAML задаёт данные и методы, чтобы сравнить табличную модель, нейросеть с изображениями и прогноз внешней программы на совпадающих объектах.

## Первый запуск

Из корня репозитория установите окружение и проверьте пример без научных каталогов и GPU:

```sh
uv sync --frozen
uv run python -m runtime.pipeline --config examples/configs/teddy.yaml --check
```

[Teddy](examples/configs/teddy.yaml) обучает CatBoost и CapsNet на A и оценивает их на B. Весь бенчмарк переноса охватывает B, C и D. В коде доступны [CapsNet по Dey et al. (2022)](lib/models/nn/capsnet.py) и [фабрики CNN и ViT на timm](lib/models/nn/factories.py). [Euclid](examples/configs/euclid.yaml) запускает Phosphoros на подготовленной фотометрии `F_VALID`. [Euclid NNPZ](examples/configs/euclid_nnpz.yaml) воспроизводит DR1-алгоритм на официальном quickstart-наборе. Для научного запуска нужны данные на сервере. Настройка путей, устройства, MLflow и сборка HTML описаны в [руководстве по пайплайну](docs/agents/common/pipeline.md).

## Документация

[Указатель по моделям, данным и работе с проектом](docs/agents/README.md).

| Задача | Документ |
| --- | --- |
| Задать YAML, выбрать метод, запустить или повторно отрисовать отчёт | [Пайплайн](docs/agents/common/pipeline.md) |
| Реализовать нейросеть, настроить обучение и выбор весов | [Lightning](docs/agents/models/lightning.md) |
| Выбрать данные Euclid, определить метрику и оценить перенос | [Научный протокол](docs/agents/models/experiment_setup.md) |
| Отобрать метки HETDEX [O II] для оценки photo-z в EDF-N | [Выборка из 3 008 галактик](docs/agents/data/euclid_q1/hetdex_labels.md) |
| Воспроизвести результат P_final или найти источник числа из публикации | [Euclid Q1 и P_final](docs/agents/models/euclid_q1/README.md) |
| Запустить научный расчёт на общей машине | [GPU-сервер](docs/agents/common/gpu_server_manifest.md) |
| Внести изменение и проверить его локально | [Разработка и проверки](docs/agents/common/project-guide.md) |
| Подготовить текст, рисунки и PDF работы | [Рукописи](manuscripts/README.md) |
| Выбрать процедуру для эксперимента, отчёта или передачи задачи | [Процедуры для агентов](ai/README.md) · [Общие правила](AGENTS.md) |
