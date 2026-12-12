# Честный F/S → N классификатор Euclid: frozen protocol

Дата: 2026-12-12. Статус: **SOURCE, fitting ещё не выполнялся**.

Локальный scope: `runs/euclid_q1_fs_honest_classifier_2026_12_12`.
Серверный scope: `/home/kadyrov/mash/astro/experiments/euclid_q1_fs_honest_classifier_2026_12_12`.

## 1. Вопрос и жёсткая граница

Построить новый классификатор STAR / GALAXY / QSO/AGN на Euclid, используя только F/S для формирования когорты, обучения, калибровки, выбора модели и внутреннего теста.

**До frozen N inference запрещено:**

- читать N-метки, N-targets или N reference rows;
- загружать старые N-predictions и N-метрики;
- использовать N для выбора признаков, архитектуры, split, seed, class weights, калибровки, порогов или модели;
- запускать N forward, даже target-free.

Пользователь явно разрешил использовать `P_final`, изображения, фотометрию и другие разрешённые данные. Историческое происхождение `P_final` фиксируется как ограничение, но не запрещает его использование в этом scope. Новый эксперимент доказывает отсутствие доступа к N во время текущего обучения/выбора, а не стирает историю старых весов.

N historically disclosed. После frozen inference результат будет однократной оценкой новой модели, но не новым pristine blind test.

## 2. Что установлено предварительным read-only аудитом

- `processed_5m_v6` содержит преимущественно redshift labels, а не полную STAR/GALAXY/QSO разметку. Нельзя восстанавливать класс из z или названия источника.
- Основой служит уже исправленная F/S-only когорта на 19 511 объектов: 1 697 STAR, 16 901 GALAXY, 913 QSO/AGN; 18 184 F и 1 327 S; 92 owner tiles.
- SDSS использует исходные `class_original`, `z_original`, `zwarning_original`; `CLASS_NOQSO` запрещён. PRIMUS AGN остаётся QSO/AGN proxy.
- В старой когорте 1 092 строки образуют 541 группу повторного `(source, source_id)` с согласованными классами. После дедупликации ожидаются 18 960 независимых source-labels: 1 592 STAR, 16 485 GALAXY, 883 QSO/AGN.
- Старые роли train/valid/test не имеют полного пространственного guard и уже использовались в development. Для нового scope они не сохраняются: строится новый split.
- Для всех 19 511 ID уже есть 84 pixel-derived features. Для всех них также есть frozen native `P_final` 514 features в router artifacts.
- В 84 features есть 58 NaN и нет inf. HGB поддерживает NaN напрямую; imputation не требуется.
- Старые classifier heads, PHZ/SPE predictions, teacher/autolabels и старые QSO scores как входы запрещены.

Предварительный аудит был read-only, без N-меток и N-predictions. Его результаты не являются метриками новой модели.

## 3. Когорта и дедупликация

Вход только F/S:

`/home/kadyrov/mash/astro/experiments/euclid_q1_qso_improvement_2026_12_07/cohort_v1/{train,valid,test}.parquet`.

Старые builders, требующие `--n-reference`, не запускать. Объединить три готовых F/S файла по ID, не обращаясь к all-fields/N таблицам.

1. Проверить уникальность `object_id`, `field ∈ {F,S}`, `target ∈ {0,1,2}` и согласованность классов внутри `(source,source_id)`.
2. Для каждой непустой группы `(source,source_id)` оставить один объект: минимальный `separation_arcsec`, при равенстве — минимальный `object_id`. Это target-free правило. ID используется только как deterministic tie-break, не как признак.
3. Пустые/missing source IDs не объединять между собой.
4. Сохранить counts удалённых дубликатов по классу/источнику/полю и SHA всех role ID sets.

`z_reference`, RA/DEC, source, field, tile, separation и ID не подаются в модель. RA/DEC и owners используются только для split/audit.

## 4. Пространственные компоненты и новый split

Начальный owner — `(field,tile)`. Объединить в одну компоненту:

- все объекты одного owner;
- любые объекты с парой ближе 10 arcsec;
- любые повторные `(source,source_id)` до дедупликации; после дедупликации таких повторов остаться не должно.

Координаты переводятся на единичную сферу; пары ищутся через `scipy.spatial.cKDTree`, компоненты — детерминированным union-find. Порог в chord-единицах вычисляется из 10 arcsec, без приближения RA small-angle.

Одна заранее заданная попытка:

- `StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=20261212)`;
- stratum = `(field,target)`;
- group = `component`;
- fold 0 → `test`;
- fold 1 → `calibration`;
- fold 2 → `validation`;
- folds 3–6 → `train`.

Проверки после split:

- нулевые пересечения ID, `(field,tile)`, component между любыми ролями;
- ни одной пары ближе 10 arcsec между ролями;
- все три класса присутствуют в каждой роли;
- в каждой held роли каждое поле F/S содержит все три класса;
- минимум 100 QSO/AGN в каждой из validation/calibration/test;
- train содержит все классы в F и S.

Если заранее заданная попытка не проходит проверки — **STOP с диагностикой**, без поиска нового seed. Изменение протокола возможно только отдельным явно версионированным scope до fitting, не по результатам модели.

Labels нужны builder для детерминированной стратификации. После этого train/validation/calibration/test targets используются только их назначенными фазами. Test target не читается до закрытия test predictions.

## 5. Входные признаки

Все признаки заранее материализованы только для F/S ID. Собрать единый target-free bundle с `object_id` и двумя блоками:

### `pixel84`

`/home/kadyrov/mash/astro/experiments/euclid_q1_qso_improvement_2026_12_07/features_v1/features.npy`.

Соответствие ID через:

`/home/kadyrov/mash/astro/experiments/euclid_q1_qso_improvement_2026_12_07/cache_v1/index.parquet`.

84 признака: aperture flux/SNR/coverage на радиусах 2/4/8/16 пикселей, colours, concentration и background annulus 20–28. NaN сохраняются как missing; inf запрещены.

### `pfinal514`

Объединить по ID только F/S:

`/home/kadyrov/mash/astro/experiments/euclid_q1_photoz_router_2026_12_08/pfinal_{train,valid,test}_v2/pfinal_predictions.npz`.

Использовать только `object_id` и `features`: 256 image + 256 table + 2 availability. Не загружать `probabilities`, `logits`, median или photo-z outputs для model input.

Frozen state:

`/home/kadyrov/mash/astro/experiments/euclid_q1_clip_v2_2026_11/ft/P_final/P_final_20261025_state.pt`.

SHA-256: `b2e968521820bf0789450034e1d3164b41498694401d0d1bb4d172476bed10f0`.

Проверить полное покрытие deduplicated cohort, уникальность ID, отсутствие inf и точное совпадение ID alignment. Нормировка новых статистик по held roles не выполняется.

## 6. Ограниченный model grid

Три входа:

| Название | Состав | Размер |
|---|---|---:|
| `pixel` | pixel84 | 84 |
| `pfinal` | pfinal514 | 514 |
| `fused` | pixel84 + pfinal514 | 598 |

Для каждого входа — `HistGradientBoostingClassifier` с class-weight exponent α ∈ {0, 0.5, 1}. Всего ровно **9 ячеек**.

Общие параметры:

- `learning_rate=0.05`;
- `max_iter=200`;
- `max_leaf_nodes=15`;
- `min_samples_leaf=20`;
- `l2_regularization=1.0`;
- `early_stopping=False`;
- `random_state=20261212`.

Class weights вычисляются только на train:

\[
w_c=(n_{train}/(3n_c))^\alpha.
\]

Sample weight строки — `w_target`. Других архитектур, seeds, порогов, feature engineering, fine-tuning и скрытых дополнительных ячеек нет.

## 7. Calibration и selection

Каждая из девяти моделей обучается только на train. Для неё независимо fitting calibrator только на calibration:

\[
p_{cal}=softmax\left(\frac{\log clip(p,10^{-8},1)}{T}+[b_{STAR},0,b_{QSO}]\right).
\]

- параметры `[logT,b_STAR,b_QSO]`, старт `[0,0,0]`;
- `T ∈ [0.25,4]`, оба bias ∈ [−4,4];
- L-BFGS-B;
- objective = mean multiclass NLL + `1e-4 * mean(parameters²)`;
- техническая несходимость останавливает фазу до selection, без смены метода по результатам.

После применения соответствующего calibrator к validation:

**Primary criterion:** среднее balanced accuracy по F и S, `(BA_F + BA_S)/2`, максимум.

**Tie-break:** меньший pooled validation multiclass NLL, затем лексикографическое имя ячейки.

Сохранить все девять validation records и calibration parameters. Не выполнять refit на train+validation+calibration. Замораживаются обученная train-only модель и её calibrator.

Классовое правило — calibrated argmax. QSO ranking использует calibrated QSO probability. Никакого дополнительного threshold selection в этом scope.

## 8. Freeze и F/S test

До test predictions создать model freeze receipt:

- cohort/components/split/source/config hashes;
- все input SHA и feature schema;
- train class counts/weights;
- все девять validation records;
- selected model/calibrator SHA и параметры;
- подтверждение отсутствия N доступа и test-target доступа во время fitting/selection/calibration/prediction; builder использует labels только для заранее заданной стратификации.

F/S test prediction worker получает только test IDs и target-free feature bundle. Сохранить `object_id`, три probabilities, argmax, model/calibration/input/source SHA и status `PREDICTIONS_CLOSED_BEFORE_EVALUATION`.

После независимого closure audit — одна F/S test evaluation. Метрики:

- balanced accuracy, accuracy, macro-F1, NLL, multiclass Brier;
- per-class precision/recall/F1/AP/ROC-AUC;
- QSO AP и confusion matrix;
- pooled и отдельно F/S, PRIMUS/SDSS;
- reliability/calibration diagnostics.

95% CI — whole-component paired bootstrap, 2 000 draws, seed 20261212. F/S test остаётся development holdout, поскольку исходные F/S labels использовались ранее. Новый split ограничивает downstream fitting, но не доказывает cold-независимость от исторического SSL/P_final: эти веса могли содержать часть текущих F/S owners в своих обучающих данных.

## 9. Разрешённый N inference только после freeze

Только после завершения F/S selection, model freeze и закрытия F/S test predictions разрешается новый N target-free feature extraction/inference.

До этого момента N файлы не открываются. На N-фазе:

1. Прочитать из заранее выбранного N reference только `object_id` и image availability; targets/PHZ/SPE не читать.
2. Вычислить новые pfinal514 через тот же frozen native pipeline и pixel84 через `StrongImageStore + image_features`; не использовать старые N-predictions.
3. Проверить feature schema, model/calibrator SHA и ID coverage.
4. Применить замороженные model/calibrator, сохранить N predictions и closure receipt с input/output/source/model SHA.
5. Независимый closure audit проверяет whitelist входов и отсутствие target/PHZ/SPE/stарых predictions.
6. Только после audit PASS открыть заранее выбранные N labels и PHZ/SPE baselines для одной оценки на общих ID.

Сравнение ours/PHZ/SPE — на общей ID mask; отдельно опубликовать coverage каждого метода. PHZ bitmask анализировать отдельно, multi-bit/no-class не превращать в одноклассовую истину. Те же метрики и whole-component bootstrap, что на F/S.

После N evaluation любые изменения модели относятся к новому exposed-development scope.

## 10. Проверки и доставка

Минимальные тесты до fitting:

- original SDSS QSO selector против NOQSO;
- deterministic source dedup;
- spatial components и synthetic cross-role 10″ guard;
- запрет N/all-fields paths в cohort/train/selection phases;
- exact ID → pixel/pfinal alignment и полное покрытие;
- class weights, девять grid cells и selection по mean F/S BA;
- calibration bounds, finite normalized probabilities, objective/regularization;
- prediction closure без target columns и проверку model/calibrator SHA;
- bootstrap с missing-class resamples.

Ruff, полный profile unittest с `-W error`, стандартные проверки проекта из `AGENTS.md`; сначала малые synthetic/smoke на новых output dirs. Научные вычисления на gpu, большие inputs/models/predictions остаются на сервере.

Независимый аудит без импорта producer metric module пересчитывает dedup/components/split boundaries, probabilities, masks, metrics и bootstrap. Сохраняются малые JSON/PNG, `REPORT_RU.md` и SHA manifest. Старые runs и веса не изменяются; без новых пакетов, commit/push.
