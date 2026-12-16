# Euclid Q1. Модель P_final и отчёт от 6 ноября 2026 года

Отдельный классификатор STAR/GALAXY/QSO и его versioned release описаны в [model card](fs_classifier.md). Frozen-релизы шести классических photo-z методов и ResNet только на изображениях находятся в [Euclid baselines](../../../../models/euclid_q1/euclid_baselines/v1/README.md) и [ResNet image-only](../../../../models/euclid_q1/resnet_image_only/v1/README.md). Протокол сопоставимого image-only baseline приведён в [ViT рядом с P_final](vit_image_only.md).
Протокол эксперимента с удалением predicted STAR: [P_final_no_stars](no_stars.md).
Вариант с дополнительным удалением разметки `z > 1.5`: [P_final_no_stars_z15](no_stars_z15.md).

P_final объединяет шесть моделей, дообученных на F/S после CLIP-предобучения. Для переноса на
поле N фотометрию F/S переводили в систему фильтров UNIONS. На N сравнивали ансамбль с
Phosphoros, PHZ Euclid и классическими моделями. [Готовые шесть inference-чекпоинтов](../../../../models/euclid_q1/p_final/README.md)
хранятся в репозитории вместе с манифестом SHA-256 и инструкцией загрузки. Числа и рисунки сохранены
в [недельном отчёте](../../../../reports/weekly/2026-11-06/) и использованы в разделах 2.1–2.5
[месячного отчёта](../../../../reports/monthly/2026-11-12/).

Шаги 1–11 ниже описывают команды и окружение опубликованного прогона. Его Prefect-флоу и YAML
находятся в этом репозитории: [configs/flows/euclid_clip_p_final.yaml](../../../../configs/flows/euclid_clip_p_final.yaml),
[configs/nn/](../../../../configs/nn/) и [configs/euclid_q1/](../../../../configs/euclid_q1/).
Отдельные shell-скрипты не нужны. Для нового научного запуска используйте
[протокол экспериментов](../experiment_setup.md) и [единый вход Prefect](../../common/pipeline.md).
Нынешний [пример Euclid](../../../../examples/configs/euclid.yaml) запускает Phosphoros на F_VALID
и проверяет статусы апостериорных распределений красного смещения. В этом примере опорные метки
отключены (`truth_column: null`), поэтому точность photo-z не рассчитывается.

Быстрая проверка конфигурации без данных и GPU:

```bash
uv run python -m runtime.pipeline --config configs/flows/euclid_clip_p_final.yaml --check
```

Для новой оценки качества photo-z по HETDEX в EDF-N используйте [правило отбора 3 008 меток Diagnose](../../data/euclid_q1/hetdex_labels.md). Таблицы публикации ниже описывают исходную выборку из 12 859 объектов.

## Разбиения F/S

| Опыт и назначение | F | S | Всего |
|---|---:|---:|---:|
| P_final · предобучение CLIP | 591 834 | 589 330 | 1 181 164 |
| P_final · дообучение | 20 778 | 378 | 21 156 |
| P_final · валидация `zval` | 1 062 | 9 | 1 071 |
| Исследование F/S · предобучение CLIP | 591 834 | 583 128 | 1 174 962 |
| Исследование F/S · дообучение | 20 739 | 362 | 21 101 |
| Исследование F/S · валидация | 1 101 | 25 | 1 126 |

Для P_final валидацию отобрали из 12 равных интервалов `log(1+z)` с сидом 20261106. Из 1 101 объекта
первоначального пакета F_VALID валидация `zval` получила 51, обучение — 1 050. Значения для
`F_VALID` характеризуют смесь обучающих и отложенных объектов. Строка отчёта `VAL` оценивает
качество на объектах, отложенных от дообучения. К моменту разбиения нормировки уже были заморожены,
а нуль-пункты Euclid подобраны на исходном F TRAIN. По `zval` следили за NMAD во время дообучения,
длительность и гиперпараметры зафиксировали заранее. [Состав по полям](../../../../reports/weekly/2026-11-06/report.tex),
[счётчики обучения и валидации](../../../../reports/weekly/2026-11-06/facts.json).

В исследовании F/S от 10 ноября из обучения исключали защищённые ID, целые тайлы-владельцы
отложенных наборов и объекты ближе 10″ к защищённым позициям. Участники этой ветки оставили EDF-N
и артефакты P_final закрытыми. Валидация использовалась для разработки. 25 объектов S слишком мало
для устойчивой отдельной оценки, а в замороженных нормировках могли сохраниться статистики ранее
отложенных объектов S. [Снимок протокола F/S](https://github.com/whoreallylovesme/redshift-prediction/blob/3afa1693156d9fec17180b13bf228c3cd7913a6b/docs/experiment_setup.md).

## Что нужно установить

- Python 3.13 и `uv`: `uv sync` в корне репозитория. Все скрипты запускаются из корня.
- GPU с CUDA для предобучения и дообучения (исходный прогон: RTX A6000, TF32 включён).
- **Phosphoros 2.2.1** (внешняя программа на C++, не pip-пакет). В исходном архивном прогоне
  использовалась сборка conda `phosphoroscore=2.2.1` из канала `astrorama` (py311, osx-arm64;
  alexandria 2.33.0, elements 6.3.7). Для этой сборки использовалась команда

  ```bash
  conda create -p external/phosphoros/env -c astrorama -c conda-forge phosphoroscore=2.2.1
  ```

  Нужны также архив `AuxiliaryData_0.8.tar.xz` (кладётся в `external/phosphoros/`) и рабочая
  директория севера `datasets/euclid_q1/phosphoros/workspace_north/AuxiliaryData`. В ней должны
  быть фильтры UNIONS и Euclid, 31 SED `COSMOS_public_el_sigma200` (COSMOS с эмиссионными линиями,
  получены официальным скриптом AEL), кривые поглощения (`SB_Calzetti`, `SB_Calzetti_mod`,
  `SMC_Prevot`, `Gordon23/G23`), солнечный спектр и функция светимости
  `PublicQ1/Mr_flat_minus24_to0`. Конфиги Phosphoros лежат в `configs/euclid_q1/phosphoros/*.conf`.
  Путей в них нет: `phosphoros-root`, входной каталог и выходная директория передаются из
  командной строки, а sha256 файла `compute_redshifts_*.conf` записывается в результат как
  `config_id`.
- `aws` CLI или любой HTTP-клиент для скачивания каталогов Q1 из публичного бакета
  `s3://nasa-irsa-euclid-q1`.

Место на диске: мозаики MER для выборки 1M около 1,6 ТБ (читаются один раз), шарды 64×64 около
94 ГБ, `stage` около 19,5 ГБ, мозаики HETDEX около 0,9 ТБ (после нарезки их можно удалить).

## Раскладка данных

Все пути в конфигах относительные и начинаются с `datasets/euclid_q1/` (данные) или
`runs/euclid_clip_p_final/` (результаты модели). Обе директории и `external/` в `.gitignore`.

| Путь | Что это | Откуда |
|---|---|---|
| `mer/EUC_MER_FINAL-CAT_TILE*.fits` | каталоги MER Q1 (EDF-N/F/S) | шаг 1 |
| `phz/EUC_PHZ_PHZCAT__*.fits` | официальные PHZ Q1 | шаг 1 |
| `edf_f_tiles.txt`, `edfn_tiles.txt` | id тайлов EDF-F и EDF-N, по одному в строке | список тайлов Q1 |
| `registry/manifest.json`, `registry/registry/*.parquet` | реестр объектов F/S по тайлам MER | внешний вход |
| `pretrain/guards.npz` | запрещённые тайлы, id и позиции для отбора 1M | внешний вход |
| `products/<набор>/` | вырезки MER по объектам (`*.npz` + `*.json`), реестры и манифесты | внешний вход |
| `inputs/raw14.npz`, `inputs/raw14_expansion.npz` | 14-полосная фотометрия строк пилотного и расширенного пакетов | внешний вход |
| `inputs/table_descriptor.npy` | дескрипторы полос 14×18 | внешний вход |
| `labels/f_fitting.npz` | метки F (TRAIN/VALID) | внешний вход |
| `labels/threedhst/` | 3D-HST v4.1.5 GOODS-S (`goodss_3dhst.v4.1.5.IR.cat`, `goodss_3dhst.v4.1.5.zfit.linematched.fits`) | публичный каталог |
| `labels/labels_release.parquet`, `labels/desi_redshifts.parquet`, `labels/n_native_photometry.npz`, `labels/nb_native_photometry.npz` | метки и фотометрия поля N (N-A, N-B) | внешний вход |
| `labels/reference_phz.parquet`, `labels/ho_native_photometry.npz` | метки HO (MUSE, SDSS) и их фотометрия | внешний вход |
| `labels/{t1,d2,d3,d4,d5,da}/`, `labels/exclusions/`, `labels/edfn_catalog_accuracy.parquet` | наборы меток D2–D5 (`<набор>_ids.npy`, `<набор>_labels.parquet`) и наборы для исключения из HETDEX | внешний вход |
| `hetdex/hetdex_sc2_v1.5.fits` | каталог HETDEX HPSC-2 (Zenodo 10.5281/zenodo.19581262) | публичный каталог |
| `packets/*.h5`, `packets/normalizers.json` | пакет F и замороженные нормировки, затем остальные пакеты | шаги 2–3 |
| `pretrain/stage/` | 181 164 старые строки SSL в формате для memmap | шаг 5 |

Внешние входы были подготовлены отдельно. Среди них вырезки объектов, метки DESI/SDSS/MUSE и реестр
объектов. Для воспроизведения нужны исходные файлы по указанным путям.

## Ход эксперимента публикации

Ниже `T=tools/euclid_q1` и `C=configs/euclid_q1`.

```bash
T=tools/euclid_q1
C=configs/euclid_q1
uv sync
```

### 1. Каталоги Q1

```bash
aws s3 cp --no-sign-request --recursive s3://nasa-irsa-euclid-q1/q1/catalogs/MER_FINAL_CATALOG/ \
  datasets/euclid_q1/mer_tiles/ --exclude "*" --include "*EUC_MER_FINAL-CAT_TILE*"
mkdir -p datasets/euclid_q1/mer
find datasets/euclid_q1/mer_tiles -name "*.fits" -exec mv {} datasets/euclid_q1/mer/ \;
aws s3 cp --no-sign-request --recursive s3://nasa-irsa-euclid-q1/q1/catalogs/PHZ_PF_OUTPUT_CATALOG/ \
  datasets/euclid_q1/phz_tiles/ --exclude "*" --include "*EUC_PHZ_PHZCAT__*"
mkdir -p datasets/euclid_q1/phz
find datasets/euclid_q1/phz_tiles -name "*.fits" -exec mv {} datasets/euclid_q1/phz/ \;
```

### 2. Пакет с метками F и нормировки

```bash
uv run python $T/build_packets.py labelled --config $C/build_packets_labelled.yaml
```

Пишет `packets/dataset.h5` с ролями F TRAIN 17 809, F VALID 1 101, N-A 7 253 и SSL 30 000.
Рядом пишется `packets/normalizers.json`: нормировки картинок, таблицы и спектров,
подогнанные только на F TRAIN и SSL. Все следующие пакеты используют эти нормировки без
переподгонки (в исходном прогоне sha256 c951e169…).

### 3. Метки CDFS и остальные пакеты

```bash
uv run python $T/build_labels.py cdfs --config $C/build_labels_cdfs.yaml
for s in cdfs ho nb d2 d3 d4 d5; do
  uv run python $T/build_packets.py stamps --config $C/build_packets_stamps_$s.yaml
done
uv run python $T/build_packets.py ssl --config $C/build_packets_ssl_extra.yaml
uv run python $T/build_packets.py ssl --config $C/build_packets_ssl_extra2.yaml
```

`build_labels cdfs` сопоставляет 3D-HST (спектральные и точные грисмовые z) с MER EDF-F: совпадение
не дальше 0,5″, следующий сосед не ближе 1,0″. Из выборки исключаются объекты пакета F и HO.
Результат: `labels/cdfs/{cdfs_train.parquet, cdfs_native_photometry.npz}`.

Пакеты из вырезок:
- `cdfs.h5` (2 130) и `ho.h5` (1 253) участвуют в обучении;
- `nb.h5` (N-B, 29 623) и `d2…d5.h5` нужны только для предсказаний;
- `extra.h5` и `extra2.h5` дают старые строки SSL для предобучения.

### 4. PHZ Euclid и таблицы меток

```bash
uv run python $T/phz_lookup.py --config $C/phz_lookup.yaml
uv run python $T/build_labels.py north --config $C/build_labels_north.yaml
uv run python $T/build_labels.py translation --config $C/build_labels_translation.yaml
```

`phz_lookup` выбирает `PHZ_MEDIAN`, `PHZ_MODE_1`, `PHZ_70_INT` и `PHZ_CLASSIFICATION` из
официальных каталогов PHZ. Id берутся из пакетов шагов 2–3: `phz_lookup.npz` строится по строкам
F TRAIN, F VALID и N-A пакета `dataset.h5` и всем строкам `nb.h5`, `phz_{ho,cdfs,d2,d3,d4,d5}.npz`
— по всем строкам соответствующих пакетов. Источники id задаются в конфиге списком `ids`: файлы
`.h5` (с необязательным `indices`), `.npy`, `.npz` или `.parquet`. В исходном прогоне список id
для `phz_lookup.npz` содержал ещё 1 658 объектов вне этих строк; их значения ни один из
следующих шагов не читает.

`north` пишет `labels/labelled_n_table.parquet`: 36 876 надёжных меток N (N-A 7 253 и
N-B 29 623) с тайлом, VIS и PHZ Euclid. `translation` пишет `translation/inputs/f_labels.npz`:
метки F TRAIN, F VALID, CDFS, MUSE и HO-F SDSS для перевода фотометрии.

### 5. Выборка 1M для предобучения

```bash
uv run python $T/select_pretrain_objects.py select --config $C/select_pretrain_objects.yaml
uv run python $T/select_pretrain_objects.py photometry --config $C/select_pretrain_objects.yaml
uv run python $T/download_mosaics.py discover --config $C/download_mosaics.yaml
uv run python $T/download_mosaics.py fetch --config $C/download_mosaics.yaml
uv run python $T/cut_stamps.py prepare --config $C/cut_stamps.yaml
uv run python $T/cut_stamps.py cut --config $C/cut_stamps.yaml
uv run python $T/build_pretrain_store.py index --config $C/build_pretrain_store.yaml
uv run python $T/build_pretrain_store.py stage-old --config $C/build_pretrain_store.yaml
```

Что делают эти команды:

- `select` отбирает 500 000 объектов F и 500 000 объектов S без меток. Отбор детерминированный:
  splitmix64 от `object_id` с сидом 20261101. Исключаются запрещённые тайлы и id, объекты
  ближе 10″ к защищённым позициям и объекты, у которых есть сосед ближе 1″.
- `photometry` пишет 14-полосную фотометрию MER в `pretrain/raw14/`.
- `discover` и `fetch` скачивают мозаики VIS/Y/J/H (science, rms, flag) по тайлам-владельцам с
  зеркала IRSA на S3.
- `cut` нарезает штампы 64×64 и сразу нормирует их замороженными нормировками. Результат: 104
  шарда float16. `cut` можно запускать по частям: `--key <ключ>` (повторяемый), готовые шарды
  пропускаются. Флаговые плоскости не читаются (`read_flags: false`). Это эквивалентно исходному
  прогону: бит INVALID в Q1 не выставлен.
- `index` индексирует шарды и считает `ssl_keep`. Из предобучения исключаются тайлы F VALID,
  отложенные тайлы пилота, объекты HO и объекты, которые уже есть в старых источниках.
- `stage-old` выгружает 181 164 старые строки SSL в `pretrain/stage`: 27 219 из пилота,
  53 449 из `extra.h5` и 100 496 из `extra2.h5`. Исключения те же, что у `index`. Вместе с
  новым миллионом для предобучения доступно 1 181 164 строки.

### 6. Тестовая выборка HETDEX (H6)

```bash
uv run python $T/hetdex.py select --config $C/hetdex.yaml
uv run python $T/hetdex.py native --config $C/hetdex.yaml
uv run python $T/hetdex.py mosaics --config $C/hetdex.yaml
uv run python $T/hetdex.py cut --config $C/hetdex.yaml
uv run python $T/hetdex.py packet --config $C/hetdex.yaml
uv run python $T/hetdex.py phosphoros-request --config $C/hetdex.yaml
uv run python $T/phz_lookup.py --config $C/phz_lookup_h6.yaml
```

`select` отбирает источники HETDEX HPSC-2 по таким правилам:

- поле NEP, типы `oii`/`lae`/`agn`/`lzg`, `p_conf ≥ 0,5` и `p_cnn ≥ 0,5`;
- однозначное совпадение с MER EDF-N: не дальше 1,0″, следующий сосед не ближе 1,5″;
- исключаются все использованные наборы меток, по id и в радиусе 1″, в том числе таблица меток N
  из шага 4.

Красные смещения записываются только в `build/h6_labels.parquet`. `packet` пишет
`packets/h6.h5` (18 155 строк). 16 id из `exclude_ids` в пакет не входят: для них в исходном
прогоне не было вырезок. `mosaics` и `cut` принимают `--tile <id>` для работы по частям.
Последняя команда пишет PHZ Euclid для id из `build/h6_ids.npy` в `phz_lookups/phz_h6.npz`.

### 7. Фотометрия MER

```bash
uv run python $T/extract_mer_photometry.py --config $C/extract_mer_photometry.yaml
```

`extract_mer_photometry` пишет `native/<SET>_native_photometry.npz`. Это 14 полос в апертуре
2FWHM плюс `GAL_EBV`, детекционный и NIR-поток, для наборов F_TRAIN, F_VALID, N_A (тестовые
строки N пакета `dataset.h5`), CDFS, HO, D2–D5 и H6.

### 8. Phosphoros

```bash
uv run python $T/phosphoros.py workspace --config $C/phosphoros.yaml
uv run python $T/phosphoros.py grids --side north --config $C/phosphoros.yaml
uv run python $T/phosphoros.py grids --side south --config $C/phosphoros.yaml
uv run python $T/phosphoros.py prepare --config $C/phosphoros.yaml
uv run python $T/phosphoros.py run --config $C/phosphoros.yaml
uv run python $T/phosphoros.py postprocess --config $C/phosphoros.yaml
```

Что делают эти команды:

- `workspace` собирает рабочую директорию юга (DECam g,r,i,z + Euclid) из рабочей директории
  севера и архива AuxData 0.8.
- `grids` строит сетки моделей (31 SED, z от 0 до 6 с шагом 0,01, 767 моделей на каждое z), сетку
  галактического поглощения Gordon23 и выгрузку сетки в FITS.
- `prepare` переводит апертурные потоки в полные и умножает их на нуль-пункты Tucci+2026
  (таблица 1). Ошибки получают пол `hypot(σ, β·F)`. В движок идут объекты с двумя и более
  валидными полосами и конечным `GAL_EBV`.
- `run` вызывает `PhosphorosComputeRedshifts` (BAYESIAN, априорные объём 0,3 и плоская функция
  светимости).
- `postprocess` берёт медиану апостериорного Z-1D-PDF: первый узел, где CDF ≥ 0,5. Результат:
  `phosphoros/out/predictions/<SET>.parquet`, колонка `ppub_median`.

Север: N_A, N_B, D2–D5, H6. Юг: F_TRAIN, F_VALID, HO, CDFS.

### 9. Перевод фотометрии F/S в полосы UNIONS

```bash
uv run python $T/build_template_grids.py --config $C/build_template_grids.yaml
uv run python $T/fit_zero_points.py --config $C/fit_zero_points.yaml
uv run python $T/phosphoros.py run --variant south_zpf --config $C/phosphoros.yaml
uv run python $T/phosphoros.py postprocess --variant south_zpf --config $C/phosphoros.yaml
uv run python $T/translate_photometry.py --config $C/translate_photometry.yaml
```

Шаги:

1. `build_template_grids` выгружает сетки севера и юга (767 моделей × 601 z) в
   `translation/grids/`.
2. `fit_zero_points` подгоняет множители нуль-пунктов VIS/Y/J/H только по меткам F TRAIN: подгонка
   шаблонов с исключением одной полосы, две итерации, бутстрап по тайлам, вложенный бутстрап на
   200 повторов. В каждом повторе одни и те же кратности тайлов применяются ко всем полосам
   и обеим итерациям. Результат: `translation/zero_points/zpc_f.json`, ключ `factors.euclid`. В
   исходном прогоне VIS 1,0480, Y 0,9623, J 0,9658, H 0,9312.
3. Вариант Phosphoros `south_zpf` пересчитывает z юга с этими множителями вместо Tucci. Метки при
   этом не используются: это и есть безметочное `z_fix`.
4. `translate_photometry` при `z_fix` подгоняет лучший шаблон юга, предсказывает потоки UNIONS
   u,g,r,i,z, разыгрывает шум u и собирает 14-слотовую таблицу с замороженными нормировками.
   Результат: `translation/tables/translated_{F_TRAIN,F_VALID,CDFS,MUSE}.npz`. Именно эти таблицы
   подставляются при дообучении для объектов с успешным переводом.

В опубликованной калибровке Phosphoros множители UNIONS подбирались в том числе по спектрам
DESI в EDF-N. Для отдельного сравнения без этой информации вариант `north_zpf` использует
множители VIS/Y/J/H с F TRAIN и единичные множители UNIONS.
[Описание методов в отчёте](../../../../reports/weekly/2026-11-06/report.tex).

```bash
uv run python $T/phosphoros.py run --variant north_zpf --config $C/phosphoros.yaml
uv run python $T/phosphoros.py postprocess --variant north_zpf --config $C/phosphoros.yaml
```

### 10. Модель: предобучение, дообучение, предсказания, классические модели, отчёт

Полный этап модели запускается одной командой из корня репозитория:

```bash
uv run python -m runtime.pipeline --config configs/flows/euclid_clip_p_final.yaml
```

`pipeline: euclid_clip` вызывает Prefect-флоу `euclid-clip-p-final` и пять этапов по порядку.
Отдельный `run_final.sh` или любой другой shell-лаунчер не требуется.

1. **Предобучение CLIP** (`configs/nn/euclid_clip_pretrain.yaml`, сиды 20261025 и 20261026,
   12 эпох, батч 256, AdamW 3e-4/1e-4, 5 эпох прогрева, затем косинус, клиппинг 5, D4-аугментации,
   masked symmetric InfoNCE с T = 0,1). Результат: `runs/euclid_clip_p_final/clip_1m_<сид>/clip_state.pt`
   и `ssl_history.json`. Историческое время — около 3 ч на сид на A6000.
2. **Дообучение P_final** (`configs/nn/euclid_clip_p_final.yaml`) для пар (сид CLIP, сид
   дообучения):
   (20261025, 20261025), (20261026, 20261026), (20261025, 20261027), (20261026, 20261028),
   (20261025, 20261029), (20261026, 20261030).

   Рецепт as is:
   - свободная голова на 200 равных бинов в `log(1+z)` от 0 до `log(7)`, мягкая линейная цель
     между двумя соседними бинами и взвешенная кросс-энтропия;
   - веса строк (плотность `log(1+z)`)^−0,5 по 30 гистограммным бинам, ограничение 10,
     затем повторная нормировка к среднему 1;
   - все 14 полос, 40 эпох, батч 128, вся сеть дообучается; сохраняется последняя эпоха,
     ранней остановки и выбора лучшего чекпоинта нет;
   - пул из 22 227 объектов для разбиения — F TRAIN (17 809), прежняя F VALID (1 101),
     CDFS (2 130), поле F из пакета HO (MUSE и SDSS, 800), SDSS поля S (387);
   - валидация `zval` по [разбиению P_final](#разбиения-fs): по бинам отобрано
     `[125, 125, 125, 125, 125, 125, 125, 61, 45, 35, 31, 24]`, из прежней F VALID в неё вошли
     51 объект, в обучение — 1 050;
   - для объектов с успешным переводом подставляются таблицы из шага 9. Перед разбиением
     заменено 20 649 таблиц; SDSS и неудачные переводы сохраняют родные полосы DECam;
   - синтетические строки, TTA, u-dropout, S/N-деградация, PHZ/Phosphoros как входные признаки
     и гибрид с Phosphoros не используются.

   Результат в `runs/euclid_clip_p_final/P_final/`: `P_final_<сид>_state.pt`,
   `P_final_<сид>_pred.npz` и `P_final_<сид>.json` (рецепт, история обучения, id и z валидации,
   метрики). Историческое время — около 18 мин на сид.
3. **Предсказания** из сохранённых весов: `runs/euclid_clip_p_final/inference/P_final_<сид>_pred.npz`.
4. **Классические модели** (`configs/nn/euclid_classical.yaml`): CatBoost, Random Forest, ANNz,
   LLR (k-NN, k = 1000) и GAM. Признаки — 9 переведённых полос (значения, маски), строки обучения
   те же 21 156, валидация та же. Результат:
   `runs/euclid_clip_p_final/classical/<модель>/{predictions.npz, complete.json}`.
5. **Отчёт** (`configs/euclid_q1/report.yaml`), см. шаг 11. Результат:
   `runs/euclid_clip_p_final/report/`.

Флоу материализует YAML с подставленными сидами и путями в `runs/euclid_clip_p_final/configs/`.
Готовые `clip_state.pt`, `P_final_<сид>.json`, `inference/P_final_<сид>_pred.npz`,
`classical/<модель>/complete.json` и `report/{facts.json,report.html}` пропускаются без повторного
расчёта. Для нового прогона задайте новый `runs_root`, не удаляя старые результаты. Этапы можно
отключить ключами `enabled: false`; готовые веса CLIP задаются через `finetune.clip_root`, веса
P_final — через `finetune.out_dir`.

### 11. Отчёт публикации

Параметры расчёта из публикации записаны в `runs/euclid_clip_p_final/configs/report.yaml`. Для нового эксперимента формат интерактивного отчёта и команду повторной сборки см. в [справочнике пайплайна](../../common/pipeline.md#что-попадает-в-отчёт).

На одном ядре CPU отчёт строится около 16 мин, почти всё время уходит на бутстрап.

Входы (все пути в `configs/euclid_q1/report.yaml`):

- `P_final_<сид>.json` (история обучения, id и z валидации 1 071) и `P_final_<сид>_pred.npz`;
- `classical/<модель>/predictions.npz`;
- Phosphoros: `phosphoros.files` — предсказания `phosphoros/out/predictions/<SET>.parquet` для
  CDFS, D2–D5, F_TRAIN, F_VALID, HO, N_A, N_B, `phosphoros.hetdex` — H6. Phosphoros без N
  (`phosphoros_zpf`): север из варианта `north_zpf`, юг — те же файлы, что у Phosphoros. Файлы
  читаются в порядке имён, при повторе `object_id` берётся первое значение;
- PHZ Euclid: `phz_lookups/phz_{lookup,cdfs,ho,d2,d3,d4,d5,h6}.npz`, для N — колонка `phz`
  таблицы `labelled_n_table.parquet`;
- метки: `labelled_n_table.parquet`, `labels/<набор>/<набор>_labels.parquet` (колонка `z_desi`
  для D2–D4, `z_ext` для D5), `hetdex/build/h6_{labels,meta}.parquet`, `cdfs_train.parquet`,
  `reference_phz.parquet` и `ho_native_photometry.npz`;
- тайлы — `owner_tile` пакетов; счётчики выборки 1M — `pretrain/store/rows.npz`.

Результаты в `runs/euclid_clip_p_final/report/`:

| Файл | Что внутри | Код |
|---|---|---|
| `facts.json` | все метрики, интервалы, бины, кривые обучения, счётчики меток | [Сборка отчёта](../../../../photoz/euclid_report.py) |
| `tables/metrics.tex`, `tables/metrics_delta.tex` | таблица метрик и ΔNMAD с 95 % ДИ | `metrics_tables` |
| `tables/classical.tex` | классические модели против нашей | `classical_table` |
| `figures/fig_{dist,scatter_N,scatter_Nall,modes,bins,baselines,train}.pdf` | рисунки отчёта | [Генератор рисунков](../../../../photoz/figures.py) |
| `metrics/results_final_vs_{pub,zpf}.json` | описательная оценка по наборам с бутстрапом по тайлам и сидам | `photoz.euclid_eval.comparison_results` |
| `metrics/results_h6_P_final.json` | HETDEX [OII]: модель и гибрид с Phosphoros | `photoz.euclid_eval.hetdex_results` |

## Форматы результатов

- `P_final_<сид>_pred.npz`: для каждого набора `<set>` ∈ {`valid`, `north`, `nb`, `ho`, `d2`,
  `d3`, `d4`, `d5`, `h6`, `zval`} есть ключи `<set>_object_id`, `<set>_base`, `<set>_mu`, `<set>_s`
  и `<set>_phz_ok`. Здесь `north` — N-A, `valid` — F VALID, `zval` — валидация 1 071. Оценка
  z = expm1(`base` + `mu`), где `mu` — медиана распределения по бинам log(1+z), `s` — логарифм
  полуширины 16–84 %. Предсказание ансамбля — среднее z по 6 сидам.
- `classical/<модель>/predictions.npz`: `<set>_object_id`, `<set>_z` для `valid`, `north`, `nb`,
  `d2`…`d5`, `h6`.
- `phosphoros/out[/<вариант>]/predictions/<SET>.parquet`: `object_id`, `ppub_median`, `ppub_lo68`,
  `ppub_hi68`, `ppub_mode`, `input_status`, `has_prediction`.

## Откуда берутся числа отчёта

В таблицах приведены NMAD и процент выбросов по [общим определениям метрик](../experiment_setup.md#метрики).
Границы выборок и доступность прогнозов определяют, какие строки входят в каждую оценку.

Основная таблица публикации сравнивает P_final с Phosphoros и PHZ Euclid (`PHZ_MEDIAN`,
отрицательные значения отбрасываются). Классические модели вынесены в отдельную таблицу.
Расчёт для Phosphoros без N (`north_zpf`) сохранён в JSON как проверка влияния калибровки.
Выборки собирает [модуль подготовки данных отчёта](../../../../photoz/data/euclid_report.py).

- `north_frame` — общие объекты N-A + N-B из `labelled_n_table.parquet`, где конечны z и все
  четыре метода. Общая маска оставила 36 584 из 36 876 исходных объектов N-A/N-B. Этот набор
  используется для `fig_scatter_N`, `fig_modes`, `fig_bins` и `N_common`.
- `hetdex_frame` — H6, страта `oii`, конечны z, модель, Phosphoros и PHZ, z > 0: 12 859.
- `sources_frame` — N, все источники: 36 584 строки N, D2–D4 (DESI), D5 (NEP-Wide) и HETDEX.
  Полный северный набор отчёта содержит 53 620 объектов. Общая маска после требования `z > 0` и
  конечных прогнозов всех сравниваемых методов оставила 53 328, в том числе 8 802 при `z ≥ 1`.
  В таблице отчёта 39 721 строка относится к группе `DESI`, 748 к NEP-Wide и 12 859 к HETDEX.
  Имя `DESI` объединяет N-A/N-B и D2–D4. В исходных N-A/N-B также были 23 метки SDSS. Результаты
  записаны в `N_sources` в `facts.json`, рисунки — `fig_scatter_Nall` и `fig_baselines`.
- `zval_inputs` — валидация F+S: 1 071 объект из `P_final_<сид>.json` → `zval`. Каждый метод
  считается на своих конечных строках (у PHZ Euclid их 1 063), в таблице стоит n = 1 071.
- `classical_frames` — блок `classical` в `facts.json`: N (все, VIS ≥ 22,5, z ≥ 1), D2–D5,
  F VALID и HETDEX.

Метрики считает `photoz/euclid_eval.py`:

- `source_metrics` → `N_sources`: NMAD, выбросы, смещение по выборкам ALL, ALL_z1, DESI,
  NEP-Wide, HETDEX; ΔNMAD = NMAD(наша) − NMAD(метод) с 95 % ДИ;
- `method_block` → `classical`;
- `zval_metrics` → `VAL`.

ДИ в таблицах — бутстрап по тайлам (`photoz.bootstrap.tile_boot`): 2000 повторов, сид
20261105, ансамбль из 6 сидов фиксирован. В `results_final_vs_{pub,zpf}.json` тайлы и сиды
пересэмплируются вместе (`seed_tile_boot`, 2000 повторов, сид 20261104). Для каждого набора там
три варианта: модель, `+ppub` (среднее log(1+z) модели и Phosphoros с весом 0,5) и `+ppub_ivw`
(веса обратны дисперсиям). Наборы: F_VALID, N_all, N-A, N-B, N_vis_*, N_z_*, HO_S, HO_F_MUSE,
D2–D5. В `results_h6_P_final.json` для HETDEX [OII] `arm_boot` тоже пересэмплирует тайлы и
сиды (2000 повторов, сид 20261208) и сравнивает модель и её гибрид с Phosphoros, Phosphoros без
N и PHZ Euclid. В `arm_boot` варианты с одинаковым числом сидов получают общие индексы сидов.
Границы интервала — процентили 2,5 и 97,5. SciPy берёт по одному повтору за раз (`batch=1`),
чтобы сохранить порядок генератора. [Код сравнения](../../../../photoz/bootstrap.py) и [реализация пересэмплирования](../../../../lib/metrics/bootstrap.py).

Откуда берутся числа таблиц:

- `tables/metrics.tex`: строка «F+S: валидация» — `facts.json` → `VAL`; строки N —
  `N_sources.{ALL, ALL_z1, DESI, NEP-Wide, HETDEX}`, колонки `ml`, `ppub`, `poff`.
- `tables/metrics_delta.tex`: `N_sources.<выборка>.d_vs_ppub` и `d_vs_poff`.
- `tables/classical.tex`: `N_sources.{ALL, DESI, NEP-Wide, HETDEX}.<метод>` и
  `N_sources.ALL.d_vs_<метод>`.

Например, на N по всем источникам NMAD 0,0308 у нашей модели, 0,0370 у Phosphoros и 0,0452 у
PHZ Euclid; ΔNMAD относительно Phosphoros −0,0062 [−0,0069; −0,0055]. Значения исходного прогона
сохранены в [сводке по методам](../../../../reports/weekly/2026-11-06/facts.json), [таблицах](../../../../reports/weekly/2026-11-06/tables/)
и [расчётах интервалов](../../../../reports/weekly/2026-11-06/metrics/).

## Проверка воспроизведения и исторические pins

- Проверка конфигурации: `uv run python -m runtime.pipeline --config configs/flows/euclid_clip_p_final.yaml --check`.
- Синтетические тесты: `uv run --extra tracking python -m unittest tests.test_euclid_clip_flow -v`.
  Они проверяют исторические seed-пары, материализацию YAML, пропуск готовых весов, запуск именно
  Prefect-флоу, порядок стадий и исключения `stage-old` на разрывных списках ID. Полный научный
  прогон этими тестами не заменяется.
- Исходный `fthead_v11.py`: SHA-256 `1654616a8c6bbcb72119186a9e48976eabd41392d3968e30f22a7a3aa4bbca97`;
  `v2common.py`: `37eef08c47b7b6bf3ea4886d16c1d568398516d5f6068c081d9b421745c3793d`;
  нормировки: `c951e1699d889c028f746d324552d9e7bacef5b0aaccc35e0398232415432f6c`;
  `zpc_f.json`: `aa9f422c9abcc26c200828685581fdf5206894d65199fdff40dabcb44d704c82`.
- Для фактического CLIP-1M использовался серверный `pretrain_1m.py` с SHA-256
  `afd48e4fb5cc134b231c800d8ea98a56c3c27a7ecc853489a85dc5e0fe2c8965`, а не более поздний
  `pretrain_1m_prefetch.py`, который был только smoke-вариантом. Публичный Prefect-флоу в этом
  репозитории является канонической формой воспроизведения, а не копией того smoke-варианта.

## Ограничения

- Число «без перевода фотометрии NMAD 0,057 вместо 0,026» в отчётах получено отдельным
  вариантом модели без перевода F/S в полосы UNIONS. Для его воспроизведения нужны код и
  артефакты соответствующей абляции, опубликованный рецепт P_final выполняет вариант с переводом.
- Сверены с исходным прогоном: загрузка весов и прогноз, разбиение на обучение и валидацию,
  обучающие массивы, перевод фотометрии, классические модели и этап отчёта (таблицы, числа,
  рисунки). Инструменты сборки данных (пакеты, отбор 1 млн объектов, вырезки, индекс, MER-фотометрия,
  подготовка и постобработка Phosphoros, метки) перенесены по исходному коду, но заново
  не прогонялись.
- При проверке на замороженных предсказаниях и входах исходного прогона повторная сборка дала
  побайтное совпадение `tables/*.tex`, точное совпадение чисел в общих результатах JSON и
  попиксельное совпадение рисунков при 100 dpi. У [архива публикации](../../../../reports/weekly/2026-11-06/)
  и повторной сборки различается состав JSON.
  - Архивный `facts.json` включает HistGradBoost (`hgb`) и блоки `forest` и `ablation`.
    Рисунки для этих двух блоков в публикацию не вошли.
    Повторная сборка пропускает их, в `model_args` оставляет метаданные P_final и записывает
    счётчики из `rows.npz` под ключом `store` вместо архивного `store_v1`.
  - Только архивные `results_final_vs_*.json` включают `vs_phosphoros`, сравнение со старой
    колонкой `phosphoros` таблицы меток N из другого прогона.
  - Только архивный `results_h6_P_final.json` включает плечи более ранней модели `R6s_B0`
    и поле `note`.
- Обучение на GPU недетерминировано: включены `cudnn.benchmark` и TF32. Повторный прогон
  совпадает с исходными предсказаниями только с точностью до шума. Для замороженных весов при
  сравнении CPU с GPU медиана |Δ log(1+z)| составляет 4·10⁻⁵–7·10⁻⁵ в зависимости от набора,
  у отдельных объектов с двугорбым распределением по бинам |Δz| доходит до 0,13, а NMAD одного
  сида сдвигается до 3·10⁻⁴ (например, F VALID 0,0202 на CPU против 0,0201 на GPU). На CPU
  повторный прогон совпадает с исходным кодом побитово.
- Скачивание вырезок по объектам (`products/`), реестр объектов F/S, исходная 14-полосная
  фотометрия пакетов и наборы меток (DESI, SDSS, MUSE, D2–D5) подготовлены отдельно.
  Соответствующие файлы перечислены в [раскладке данных](#раскладка-данных).
- Phosphoros запускался на Mac (osx-arm64, 6 потоков). Остальная цепочка выполнялась на
  Linux-сервере с GPU.
- Поздний разбор происхождения перевода уточнил: `zpc_f` обучается на F, но его две итерации
  начинаются с опубликованных эмпирических поправок, у которых возможно унаследованное влияние N.
  Величина такого влияния не измерена; это не обнаруженная утечка градиента N. Рецепт сохранён as is,
  но утверждение о полностью доказанной независимости калибровки от N было бы слишком сильным.
