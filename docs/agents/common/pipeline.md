# Запуск эксперимента

Один YAML описывает общий набор данных и все сравниваемые методы. `runtime.pipeline` проверяет рецепт, запускает граф Prefect и собирает отчёт. Порядок работы на научных данных изложен в [инструкции по запуску](../../../ai/skills/run_experiment/SKILL.md).

| Готовый рецепт | Что требуется для расчёта |
| --- | --- |
| [TEDDY](../../../examples/configs/teddy.yaml) | Parquet A для обучения и B для оценки, столбец `id` с точным SDSS ObjID. CatBoost использует пять признаков, CapsNet — шестиканальные изображения `<id>.npz` тех же объектов. [Исходные каталоги](https://github.com/COINtoolbox/photoz_catalogues/blob/master/Teddy/README.md) |
| [Euclid F_VALID](../../../examples/configs/euclid.yaml) | Подготовленная фотометрия, Phosphoros Core, его конфиг и сетки. Метод выдаёт точечный прогноз и PDF. [Ресурсы Euclid](../models/euclid_q1/README.md) |
| [P_final · исторический полный рецепт](../models/euclid_q1/README.md) | Пакеты F/S, 1M для CLIP, метки, Phosphoros и AuxiliaryData. Запускает CLIP, шесть P_final, inference, классические модели и отчёт. |
| [Euclid object classifier](../models/euclid_q1/fs_classifier.md) | Frozen HGB из versioned `models/` и feature bundle `object_id,pixel84,pfinal514`. Frozen inference или F/S-only training через `kind: external`. |
| [Euclid baselines](../../../models/euclid_q1/euclid_baselines/v1/README.md) | Frozen CatBoost, RF, ANNz, LLR, GAM и TabPFN из versioned `models/`; обычный Parquet и общий `lib.inference.frozen:predict`. |
| [Euclid ResNet image-only](../../../models/euclid_q1/resnet_image_only/v1/README.md) | Шесть frozen ResNet из versioned `models/`; существующий `euclid_clip` inference и `architecture: resnet_image_only` в YAML. |
| [Euclid ViT image-only](../../../models/euclid_q1/vit_image_only/v1/README.md) | Шесть frozen ViT из versioned `models/`; существующий `euclid_clip` inference и `architecture: vit_image_only` в YAML. |

## Команды

Исторический `pipeline: euclid_clip` — отдельный Prefect-рецепт P_final, а не новый универсальный
эксперимент `Experiment`. Он материализует YAML по сидам, последовательно вызывает подготовленные
в репозитории функции и пропускает уже готовые артефакты; `workers` больше 1 не допускается.

Из корня проекта можно проверить оба рецепта без научных данных и GPU. `--check` загружает конфигурацию, применяет переопределения, проверяет схему, реестры моделей и ссылки на Python-функции. Содержимое данных, веса, нативные программы и ресурсы проверяются при исполнении.

```bash
uv run python -m runtime.pipeline --config examples/configs/teddy.yaml --workers 1 --check methods.capsnet.train.epochs=2
uv run python -m runtime.pipeline --config examples/configs/euclid.yaml --check
```

Рабочий YAML можно хранить вне Git и передать его путь в `--config`. Относительные пути к данным и результатам отсчитываются от рабочего каталога. Для простого рецепта подходит также расширение `.yml`. Для групп Hydra `defaults` и переопределений `key=value` требуется `.yaml`. Hydra ищет локальные группы конфигурации от каталога переданного YAML. Значения могут использовать интерполяции OmegaConf. В примере для TEDDY переопределяется число эпох. Перед отсутствующим ключом Hydra требует `+`. Для числа одновременных задач есть отдельный флаг `--workers 1`.

На сервере сначала выберите карту по [правилам общего сервера](gpu_server_manifest.md). Если она уже выставлена в `CUDA_VISIBLE_DEVICES`, следующий пример явно назначает её CapsNet. CatBoost в этом рецепте использует свои параметры. CLI выводит путь к `report.html`.

```bash
uv run python -m runtime.pipeline --config examples/configs/teddy.yaml +methods.capsnet.device=cuda
```

Для [повторной сборки HTML](#что-попадает-в-отчёт) передайте каталог завершённого запуска в `--render`.

## Конфигурация запуска

Prefect создаёт каталог `output/<flow-run-id>/`. При повторной попытке того же flow используется `attempt-<номер>/` внутри него. `experiment.json` содержит эффективную публичную конфигурацию. Рядом сохраняется `config_snapshot/`:

| Файл снимка | Содержимое |
| --- | --- |
| `flow.yaml` | Конфигурация после переопределений. Её можно передать в `--config` из рабочего каталога с теми же данными и ресурсами. |
| `effective.json` | Параметры, включая значения по умолчанию. |
| `resolved/<метод>.yaml` | Параметры, передаваемые реализации табличного, Lightning или внешнего метода. Для Lightning нужны подготовленные данные. |
| `manifest.json` | Рабочий каталог и SHA-256 файлов снимка. При включённом MLflow снимок сохраняется также как артефакт запуска. |

## Границы модулей

| Задача | Куда смотреть |
| --- | --- |
| Вход, схема YAML и граф | [`runtime/pipeline.py`](../../../runtime/pipeline.py) обрабатывает CLI. Схему `preparation`, `dataset`, `methods` задаёт [модуль конфигурации](../../../lib/config/experiment.py). Подготовка таблиц, оркестрация, оценка и публикация находятся в [`lib/workflow/`](../../../lib/workflow/). |
| Реализация модели | Имена `model` для табличных и нейросетевых методов зарегистрированы в [`lib/models/registry.py`](../../../lib/models/registry.py). Их фабрики находятся в [`lib/models/tabular/`](../../../lib/models/tabular/) и [`lib/models/nn/`](../../../lib/models/nn/). Обучение и прогноз — в [`lib/train/`](../../../lib/train/) и [`lib/inference/`](../../../lib/inference/). |
| Повторное использование нейросетевого кода | `lib/models/nn/` предоставляет Transformer с маской наблюдений, проекцию CLIP и преобразование ограниченной цели, [`lib/train/likelihood.py`](../../../lib/train/likelihood.py) — обучение по отрицательному логарифму правдоподобия. Общие операции NPZ, нормировки каналов и поворотов изображений лежат в [`lib/dataloaders/`](../../../lib/dataloaders/). [Рецепты Lightning](../models/lightning.md). |
| Астрономические данные и модели | [`photoz/`](../../../photoz/) задаёт правила чтения каталогов, отбора, нормировки и преобразования цели, полосы Euclid, протоколы CapsNet/Euclid, физические метрики, рисунки и адаптер Phosphoros. Архитектуры с фиксированной схемой входов Euclid, включая CLIP и табличный ResMLP, лежат в [`photoz/models/nn/`](../../../photoz/models/nn/). [`tools/`](../../../tools/) готовит каталоги и ресурсы. |
| Отчёт и метрики | [`lib/report/`](../../../lib/report/) считает покрытие, парные сравнения и строит HTML. По умолчанию используются MAE, RMSE и R². Для собственной задачи укажите в `task` ссылку `module:symbol` на экземпляр `ReportTask`, например `photoz.report:PHOTOZ`. |

Для чтения отдельных строк массивов по ключу в HDF5 используйте [`HDF5Rows`](../../../lib/dataloaders/hdf5_rows.py). Адаптер [`HayatDataset`](../../../photoz/data/hayat.py) использует его для массива `images`, задаёт порядок каналов, масштабирование и привязку к меткам. Признаки и цель другой размерности из одного файла можно подать в `DataLoader` так:

```python
from torch.utils.data import DataLoader, StackDataset

from lib.dataloaders.hdf5_rows import HDF5Rows

features = HDF5Rows("measurements.h5", "sensors/features")
target = HDF5Rows("measurements.h5", "sensors/temperature")
batches = DataLoader(StackDataset(features, target), batch_size=32)
```

## Схема конфига

Обязательные поля эксперимента — `name`, `output` и непустой `methods`. `dataset` задаёт общие входы для табличных и Lightning-методов. Сравнение готовых прогнозов может обойтись без `dataset`. `preparation` добавляется при необходимости.

```yaml
name: Photometry benchmark
output: runs/photometry
dataset:
  source: catalogs/train.parquet
  evaluation_files: {held: catalogs/held.parquet}
  id_column: object_id
  target: z_spec
  features: [g, r, i]
  images: stamps
  image_size: 64
methods:
  catboost:
    kind: tabular
    model: catboost
    params: {iterations: 100}
    train:
      split: {val_size: 0.1, shuffle: true, random_seed: 42}
      hyperopt: {enabled: true, cv: 3, scoring: neg_root_mean_squared_error, n_jobs: 1}
      param_grid: {model__depth: [4, 6]}
  capsnet:
    kind: lightning
    model: capsnet
    params: {image_channels: 3, input_size: 64}
    train: {epochs: 10, batch_size: 32, lr: 0.0005}
    device: cuda
```

`dataset.source` принимает CSV, Parquet или Hydra-фабрику с `_target_`, которая возвращает DataFrame либо объект с атрибутом `.frame`. Для своего формата файлов укажите `reader: module:function`. Способ разбить данные задаётся одним из трёх вариантов: отдельные `evaluation_files`, метки в `split_column` или параметры случайного разбиения. Для целочисленных ID в CSV задайте `csv_id_type: int64`.

`dataset.images` может указывать общую директорию или каталоги по именам сплитов, например `{train: ..., held: ...}`. ID должны соответствовать именам NPZ. Совместной модели изображений и таблиц задайте `use_features: true`.

| `kind` | Поля метода |
| --- | --- |
| `tabular` | `model` выбирает фабрику, `params` задаёт параметры оценщика. `train.split.val_size` резервирует долю обучающего каталога для внутренней валидации. `0` отдаёт весь каталог обучению. `shuffle` и `random_seed` управляют разбиением. При `train.hyperopt.enabled: true` на обучающей части запускается `GridSearchCV` с `cv`, `scoring`, `n_jobs` и `train.param_grid` в формате sklearn Pipeline. Например, `model__depth: [4, 6]` сравнивает две глубины. Лучшие параметры и внутренняя валидация сохраняются в `train_report.json`. Отдельные `evaluation_files` используются после обучения. |
| `lightning` | `model` выбирает фабрику нейросети, `params` задаёт её архитектуру. `train` задаёт эпохи, батч и оптимизацию. `device` относится к методу. [Обучение, входы и веса](../models/lightning.md). |
| `external` | `model` — Python-функция адаптера, `params` задаёт её рецепт, `options` — аргументы вызова. Нативный `.conf` Phosphoros читает Core. Общие значения можно передать через `${dataset.source}`. |
| `saved` | `predictions` указывает файл готовых прогнозов. |

В `methods.<имя>.report` задаются столбцы прогноза, ID, эталона, статуса, интервала, истории и срезов. Для отдельной таблицы меток используйте `reference`, `reference_id_column` и `reference_truth_column`. Путь можно связать с данными, например `reference: ${dataset.evaluation_files.held}`. Отчёт группирует методы по сплиту. Для парного сравнения нужны ID у обоих методов. Отчёт проверяет уникальность ID и согласованность эталонов на пересечении, затем сравнивает метрики по общим объектам, допущенным у обоих методов.

## Подготовка ресурсов

Каждая стадия `preparation` задаёт `action`, словарь `params`, входные `inputs` и непустой список `outputs`. Hydra создаёт вложенные объекты через `_target_` и передаёт их в `action(**params)`. Ссылки `needs` задают порядок: готовые стадии одного уровня могут выполняться параллельно. Схема проверяет циклы, неизвестные зависимости и повторяющиеся выходные пути.

```yaml
preparation:
  native:
    action: package.module:prepare
    params:
      config:
        _target_: package.module.PrepareConfig
        source: catalogs/source.fits
        output: prepared/native.npz
    inputs: [catalogs/source.fits]
    outputs: [prepared/native.npz]
```

Prefect включает в ключ кеша код, параметры стадии и хеши её заявленных входов. Если следующая стадия читает файл предыдущей, укажите и `needs`, и этот файл в `inputs`: первое гарантирует порядок, второе учитывает изменение содержимого. При выполнении стадии хешируются все заявленные выходы. Отсутствующий выход вызывает ошибку. Хеши выходов публикуются в `report-data.json`. Повторное использование отключает `cache: false` у стадии или у всего эксперимента.

## Артефакты методов

Для `tabular`, `lightning` и `external` создаётся `methods/<имя>/artifact.json`, когда есть хотя бы один завершённый прогноз внутри каталога метода. У `saved` прогноз уже существует, отдельный манифест для него не создаётся. Версия 1 перечисляет estimator, задачу, публичный конфиг и доступные метаданные датасета (признаки, ID, цель, SHA-256 источника), хеш кода и перечень файлов с относительными путями. Для `external` в него входят прогнозы, а также существующие `provenance.json` и указанная в отчёте история внутри каталога метода. Веса внешнего адаптера проверяйте отдельно. Для versioned весов используется [model registry](../../../models/README.md) с проверкой манифеста и SHA перед загрузкой. При приёмке откройте `metadata.artifacts` в `report-data.json`: для каждого созданного манифеста там указаны путь и SHA-256. Размеры и SHA-256 перечисленных в нём файлов проверяет [`verify_artifact_manifest`](../../../lib/utils/artifacts.py). При включённом MLflow манифест также сохраняется в артефактах метода.

## Prefect и MLflow

Граф выполняет подготовку, обучение, прогноз каждого метода, общую оценку и публикацию. `workers` или `--workers` ограничивает число одновременно исполняемых задач, `threads_per_method` — поддерживаемые потоки табличных моделей. Вызовы Lightning и внешние методы с `resource: accelerator` занимают общую локальную блокировку пользователя. Выбор физических GPU и распределение между машинами задаёт среда запуска.

Ключ кеша табличного обучения учитывает содержимое подготовленной обучающей таблицы, признаки, цель, веса, рецепт, задачу, код и версии окружения. При совпадении модель используется повторно, файлы и прогнозы создаются в каталоге текущего запуска. Для оценки хешируются прогнозы и доступные внешние эталоны и истории. При заданной `thumbnail_column` отчёт заново читает изображения. `cache: false` отключает повторное использование. Внешний движок, обучение и прогноз Lightning, запись файлов и публикация в MLflow исполняются при каждом запуске.

MLflow подключается через `--tracking-uri`, поле `tracking_uri` или переменную CLI `MLFLOW_TRACKING_URI`. Для SQLite достаточно extra `tracking`, например `uv run --extra tracking python -m runtime.pipeline --config examples/configs/teddy.yaml --tracking-uri sqlite:///runs/mlflow.db`. Для сетевого URI нужен доступный сервер. Для каждого метода создаётся отдельный run, связанный с Prefect. Его ID записывается в `tracking.json`. В MLflow попадают рецепт, метрики по сплитам и значения Lightning по эпохам. В интерфейсе Prefect видны стадии, использование кеша и сводная таблица. Ошибка метода или парного сравнения даёт ненулевой выход. Успевшие завершиться методы остаются в сохранённом отчёте.

## Что попадает в отчёт

`metrics.csv` и `metrics.json` содержат результаты для анализа. `report.html` включает Plotly и открывается офлайн. В таблице видны метрики по методам и сплитам, пропуски и ошибки. В графиках — остатки, пересечения ID и покрытие. Если метод передал соответствующие данные, появляются кривые обучения, срезы, примеры ошибок, интервалы, калибровка и PDF отдельных объектов. Метрики считаются по всем допущенным строкам. Число точек на графике ограничено. В `methods.<имя>.report.reference_kind` укажите `truth` для оценки точности по эталону или `agreement` для сравнения с другой оценкой, например PHZ. При парном сравнении пропущенное значение означает `truth`. Для методов с разными типами эталона отчёт пропускает парное сравнение. Поле `report.role` подписывает назначение выборки, например `validation`. [Научный протокол](../models/experiment_setup.md).

Для 95%-го интервала разности метрик укажите `bootstrap_replicates` и `report.group_column` хотя бы у одного сравниваемого метода. Если колонка группы задана у обоих, значения должны совпадать на общих ID. Отчёт выбирает с возвращением целые группы, считает разность на одинаковых строках каждого повтора и берёт процентили 2,5 и 97,5. Нужны минимум две группы и два повтора. Отдельные протоколы Euclid описывают [выборку тайлов и сидов для HETDEX](../models/euclid_q1/README.md#откуда-берутся-числа-отчёта) и [калибровку нуль-пунктов](../models/euclid_q1/README.md#9-перевод-фотометрии-fs-в-полосы-unions).

Повторная сборка HTML читает `report-data.json`. Исходные каталоги, обучение и MLflow для неё не нужны. Запишите в переменную `RUN_DIR` путь к каталогу, где лежит выведенный CLI файл `report.html`, и выполните:

```bash
uv run python -m runtime.pipeline --render "$RUN_DIR"
```

## Phosphoros

[Phosphoros Core](https://phosphoros.readthedocs.io/) подбирает спектральные шаблоны. [Python-адаптер](../../../photoz/methods/phosphoros.py) выбирает профиль полушария и вариант калибровки, проверяет FITS, запрошенные ID и сетки, вызывает `PhosphorosComputeRedshifts` и читает результат. В таблицу входят ID, применимость, статус PDF, точечный прогноз и границы интервала. Полный вывод Core остаётся в каталоге метода.

В `euclid.yaml` опция `include_posterior` добавляет распределение успешно обработанного объекта в Parquet. `report_from_predictor` передаёт его в отчёт с осью из FITS. Пример F_VALID работает без меток. Для оценки по эталону и эмпирического покрытия интервалов подключите `report.reference`. Для сравнения ранее рассчитанных прогнозов используйте `kind: saved`. Команды подготовки, исполняемые файлы, AuxiliaryData, сетки и требования к фотометрии собраны в [руководстве Euclid](../models/euclid_q1/README.md).
