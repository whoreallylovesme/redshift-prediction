# Новый честный Euclid-классификатор: F/S → frozen N inference

Дата: 2026-12-12. Статус: обучение, выбор, F/S test, frozen N inference и независимые аудиты завершены.

## Короткий вывод

Новый трёхклассовый классификатор STAR / GALAXY / QSO/AGN обучен и выбран **только на F/S**. До закрытия model/calibrator и F/S test predictions N-файлы, N-метки, PHZ/SPE и старые N-predictions не читались.

На 57 309 общих с PHZ объектах N:

- balanced accuracy: **0.92908 у новой модели против 0.67435 у PHZ**;
- QSO precision / recall / AP: **0.79956 / 0.82555 / 0.86532** у новой модели;
- у PHZ argmax precision / recall: **0.20099 / 0.24943**; AP по непрерывной PHZ QSO probability: **0.21355**;
- paired whole-owner ΔBA = **+0.25473**, CI95 **[+0.24755, +0.26268]**.

На 49 792 общих со SPE объектах balanced accuracy **0.93157 против 0.47784**. На общих 48 748 объектах всех трёх методов: **0.93224 / 0.67789 / 0.47493** для ours / PHZ / SPE.

Это сильный исследовательский классификатор и подтверждённый выигрыш относительно PHZ/SPE на использованной DESI N-выборке. Это **не свежий blind test и не production adoption**.

## Протокол и граница N

Протокол зафиксирован до fitting: `PREREG.md`, SHA-256 `28e6aa826ad08b2dbc591175185f7aac21674915fe5c3e29b243fb69e0e8df41`.

Последовательность:

1. Read-only аудиты F/S данных, весов, прежнего кода и протокола через Agent Swarm.
2. Дедупликация F/S labels и новый split с пространственными компонентами.
3. Target-free feature bundle.
4. Ровно девять HGB-моделей на train, калибровка на calibration, selection на validation.
5. Независимый training audit и freeze model/calibrator.
6. Target-free F/S test predictions → closure audit → одна F/S test evaluation.
7. Только после этого новый N target-free feature extraction и frozen inference.
8. N prediction closure audit → только затем чтение N targets и PHZ/SPE для одной оценки.

N исторически уже использовался в прежних исследованиях. Поэтому текущий результат — однократная оценка новой замороженной модели, а не новый pristine blind test. Пользователь явно разрешил `P_final`; его историческое происхождение не переписывалось.

## Данные и разбиение

Основа — исправленная F/S-когорта на 19 511 объектов. SDSS использует исходные классы и строгие флаги; PRIMUS AGN остаются QSO/AGN proxy. `CLASS_NOQSO`, PHZ/SPE как обучающие метки и старые classifier outputs не использовались.

Удалён 551 повторный detection по `(source, source_id)`: минимальная separation, tie — минимальный ID. Осталось **18 960 независимых source-labels**.

Пространственные компоненты объединяют `(field,tile)` и пары ближе 10″. Одна попытка `StratifiedGroupKFold(7, seed=20261212)`, без поиска seed.

| Роль | Объекты | STAR | GALAXY | QSO/AGN | F | S |
|---|---:|---:|---:|---:|---:|---:|
| train | 9 022 | 837 | 7 702 | 483 | 8 281 | 741 |
| validation | 3 223 | 247 | 2 841 | 135 | 3 037 | 186 |
| calibration | 3 374 | 276 | 2 962 | 136 | 3 188 | 186 |
| test | 3 341 | 232 | 2 980 | 129 | 3 156 | 185 |

Независимый cohort/features audit: **72 проверки PASS**, ноль пар ближе 10″ между ролями, побитовое совпадение признаков источникам.

## Признаки и модели

Три заранее заданных входа:

- `pixel`: 84 aperture flux/SNR/coverage, colours, concentration и background;
- `pfinal`: 514 frozen native features — 256 image + 256 table + 2 availability;
- `fused`: 84 + 514 = 598 признаков.

Для каждого входа — HGB с class-weight exponent 0, 0.5, 1. Общие параметры: 200 итераций, learning rate 0.05, 15 листьев, min_samples_leaf 20, L2=1, seed 20261212. Других архитектур, дополнительных seeds и скрытых ячеек не было.

Выбор: максимум `(BA_F + BA_S)/2` на validation после калибровки, tie — NLL и имя. Калибратор: температура + STAR/QSO bias, fit только на calibration.

| Кандидат | Validation mean F/S BA |
|---|---:|
| **fused_w0.5** | **0.929310** |
| fused_w0 | 0.925071 |
| pixel_w1 | 0.921092 |
| fused_w1 | 0.921077 |
| pfinal_w0 | 0.919740 |
| pfinal_w0.5 | 0.916712 |
| pfinal_w1 | 0.912296 |
| pixel_w0.5 | 0.906455 |
| pixel_w0 | 0.904269 |

Выбран `fused_w0.5`:

- model SHA `eda1a0d06db5bfd30f77246ba3ebd7e3898f4a3196afc999af11385a32667fc0`;
- calibrator SHA `94e4e56f88d247c03c30104256454ca0441da5c84394627aa8b0654040a93212`.

Независимый audit калибровок, сохранённых probabilities, метрик, ID, hashes и selection: **3 870 проверок PASS**. Независимый refit и raw model forward в этом аудите не выполнялись; см. `DEVIATIONS.md`.

## F/S test

Test labels использовались builder для стратификации и дообучающим independent audit для проверки классовых ограничений split. Fitting/selection/calibration их не использовали; prediction worker получал только `object_id, role`, а evaluation выполнена после closure. Отклонение от буквального «не читать target до closure» описано в `DEVIATIONS.md`. Closure audit — **15 проверок PASS**, evaluation audit с 2 000 whole-component bootstrap draws — **570 проверок PASS**.

N=3 341; QSO/AGN=129.

| Метрика | Значение |
|---|---:|
| Accuracy | 0.979946 |
| Balanced accuracy | 0.925661 |
| Mean F/S balanced accuracy | 0.929849 |
| NLL | 0.067814 |
| STAR precision / recall / AP | 0.9042 / 0.9353 / 0.9402 |
| GALAXY precision / recall / AP | 0.9896 / 0.9889 / 0.9973 |
| QSO precision / recall / AP | 0.8943 / 0.8527 / 0.9292 |

F/PRIMUS остаётся труднее S/SDSS: QSO precision 0.7551 против 0.9865, AP 0.8413 против 0.9825.

F/S test — development holdout: исходные labels использовались ранее, а исторический `P_final` мог содержать часть текущих F/S owners в обучении.

## N: сравнение с PHZ на общих ID

N reference содержит 58 937 объектов. Новые target-free features и predictions получены для всех них. PHZ valid probabilities доступны для 57 309; ниже только эта общая маска.

| Класс | Ours precision | Ours recall | Ours AP | PHZ precision | PHZ recall | PHZ AP |
|---|---:|---:|---:|---:|---:|---:|
| STAR | **0.99282** | **0.97079** | **0.99585** | 0.87965 | 0.85892 | 0.94316 |
| GALAXY | **0.98405** | **0.99089** | **0.99580** | 0.92072 | 0.91469 | 0.96467 |
| QSO | **0.79956** | **0.82555** | **0.86532** | 0.20099 | 0.24943 | 0.21355 |

Общие метрики на этой маске:

| Метод | Accuracy | Balanced accuracy | Macro-F1 | NLL |
|---|---:|---:|---:|---:|
| **Ours** | **0.97775** | **0.92908** | **0.92716** | **0.09304** |
| PHZ | 0.86882 | 0.67435 | 0.66982 | 0.36837 |

Paired whole-owner bootstrap, 2 000 draws:

- ΔBA **+0.254734**, CI95 **[+0.247548, +0.262682]**;
- ΔSTAR recall **+0.111870**, CI95 [+0.102929, +0.121494];
- ΔGALAXY recall **+0.076202**, CI95 [+0.072653, +0.079568];
- ΔQSO recall **+0.576129**, CI95 **[+0.555050, +0.599382]**.

## N: сравнение с PHZ и SPE

| Метод | Общие ID | Accuracy | Balanced accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| Ours | ours–PHZ 57 309 | **0.97775** | **0.92908** | **0.92716** |
| PHZ | ours–PHZ 57 309 | 0.86882 | 0.67435 | 0.66982 |
| Ours | ours–SPE 49 792 | **0.97875** | **0.93157** | **0.93212** |
| SPE | ours–SPE 49 792 | 0.67710 | 0.47784 | 0.48234 |
| Ours | все три 48 748 | **0.97912** | **0.93224** | **0.93263** |
| PHZ | все три 48 748 | 0.87608 | 0.67789 | 0.67817 |
| SPE | все три 48 748 | 0.67841 | 0.47493 | 0.47962 |

На общих ours–SPE объектах ΔBA = **+0.453731**, CI95 **[+0.447086, +0.459815]**; ΔQSO recall = **+0.679409**, CI95 **[+0.660211, +0.698043]**.

PHZ/SPE — алгоритмические baseline-классификации, а не ground truth. Метки оценки — DESI reference.

## Официальная PHZ bitmask

Отдельно от argmax:

- valid bits: 57 309;
- accepted any: 55 722 (94.55% всего N reference);
- multi-class: 3 369;
- no class: 1 587;
- QSO accepted: 1 100, precision **0.40273**, recall **0.16755** (443/2 644 по всему N reference; на valid-bits mask 443/2 614 = 0.16947).

Multi-bit/no-class не превращались в одноклассовую истину.

## Калибровка: отрицательный перенос

Frozen calibrator нельзя считать успешно перенесённым на N.

| N, все 58 937 | Balanced accuracy | NLL | Brier | QSO precision | QSO recall | QSO AP |
|---|---:|---:|---:|---:|---:|---:|
| Calibrated | 0.92596 | 0.09646 | 0.04115 | **0.79815** | 0.81808 | 0.86045 |
| Raw diagnostic | **0.93876** | **0.09088** | **0.03840** | 0.77023 | **0.85325** | **0.87397** |

Calibrated − raw:

- ΔBA **−0.012804**, CI95 **[−0.015136, −0.010342]**;
- ΔQSO recall **−0.035174**, CI95 [−0.042213, −0.027717];
- ΔNLL **+0.005580**, CI95 [+0.002438, +0.008615] — хуже;
- ΔBrier **+0.002757**, CI95 [+0.001928, +0.003547] — хуже.

На F/S test калибровка также снизила BA на 0.011279, CI95 [−0.027567, −0.002854]. Raw показан только как диагностика уже замороженного результата. **Не переключаться на raw post hoc** и не выбирать версию по N. Для изменения калибровки нужен новый F/S-only протокол и новая оценка.

## Проверки и воспроизводимость

- 37/37 тестов локально и на сервере с `-W error`: PASS.
- Ruff локально и на сервере: PASS.
- Cohort/features independent audit: **72 проверки PASS**.
- Training/selection independent audit: **3 870 проверок PASS**.
- F/S prediction closure: **15 проверок PASS**; evaluation: **570 проверок PASS**.
- N feature integrity: 58 937 × 84 и 58 937 × 514, SHA совпал.
- N prediction closure: **17 проверок PASS**.
- N evaluation independent audit: **556 проверок PASS**, включая все метрики, общие маски, PHZ bitmask и 2 000 paired whole-owner bootstrap draws.

В исходном workspace `uv run mypy .` остановлен на уже существующей ошибке вне scope: `python_sh/acquire_euclid_halpha_parallel.py:34` — `No parent module -- cannot perform relative import`. В чистом PR checkout `uv run mypy .` — **171 source file PASS**.

Основные артефакты:

- `artifacts/train_grid_v1/selection.json`;
- `artifacts/model_freeze_v1/freeze.json`;
- `artifacts/test_eval_v1/metrics.json`;
- `artifacts/n_eval_v1/metrics.json`;
- `artifacts/n_eval_audit_v1/audit.json`;
- `SHA256.json` — локальные и серверные хеши;
- `RECIPE.md` — полный рецепт воспроизведения;
- `DEVIATIONS.md` — фактические отклонения и portability-правки;
- `source_history/` — исполненные версии изменённых позднее исходников.

Большие features, predictions и model weights остаются на сервере в `/home/kadyrov/mash/astro/experiments/euclid_q1_fs_honest_classifier_2026_12_12`. Старые runs и веса не изменялись. Commit/push не выполнялись.

## Ограничения

1. N historically disclosed: результат не является свежим blind test.
2. DESI N ярче и иначе отобран, чем полный Euclid; качество на всём каталоге и слабых объектах отдельно не доказано.
3. PRIMUS AGN — QSO/AGN proxy, не полный аналог DESI QSO.
4. F/S test development, а исторический `P_final` имеет собственную историю обучения/selection.
5. Один HGB seed и заранее ограниченный grid; устойчивость по seeds не оценивалась.
6. Калибратор требует отдельной доработки только на F/S; текущий frozen вариант нельзя объявлять идеально откалиброванным.

Итог: **новая F/S-only обученная модель получена, frozen N inference выполнен по протоколу, превосходство над PHZ/SPE на использованной DESI N-выборке статистически подтверждено.**
