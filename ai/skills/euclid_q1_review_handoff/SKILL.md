---
name: euclid_q1_review_handoff
description: Независимо проверить Euclid Q1 photo-z high-z2 + owner-OOF median calibration и связанные результаты. Использовать при передаче работы другому агенту на проверку, обзоре high-z/TabPFN/classical native2d baselines и 2D representation measurement+error.
---

# Euclid Q1 photo-z — передача работы на проверку

Дата сборки: **30 ноября 2026, 17:35 MSK**.

Назначение: самодостаточный вход для независимого агента, который должен проверить результаты, рецепты, артефакты и ограничения без повторного запуска дорогих обучений. Полная хронология дополнительно находится в `AGENTS.md:1` и `docs/status.md:1`.

**Корень первичных артефактов:** `/Users/erkinkadyrov/Desktop/mash/astro`. Относительные пути `runs/...` ниже разрешаются относительно этого основного checkout, а не worktree с skill. Worktree используется только для оформления пакета и PR.

## 1. Главное текущее состояние

- **Лучший результат на N46 884:** high-z2 oversampling + owner-OOF median calibration. Он лучше прежнего champion и по NMAD, и по доле выбросов; обе paired whole-owner CI95 полностью ниже нуля.
- **На fixed1071/fixed997 прежний physical32 distribution остаётся лучше по NMAD.** Robust fixed win отсутствует. Это development, не blind test и не production/general champion replacement.
- **Лучший internal ensemble:** high-z 5% + final50 90% + old 5%, internal NMAD **0.026454802**. Robust improvement на fixed/N относительно текущей high-z calibration отсутствует.
- **Все классические native2d baselines проверены:** CatBoost, Random Forest, MLP, LLR и GAM. Все существенно хуже physical32/high-z calibrated по NMAD; соответствующие ΔNMAD CI95 полностью выше нуля.
- **2D representation measurement+error реализован и проверен.** Ошибки не отбрасываются: они являются отдельными признаками и используются для SNR. Для vector models формируются прежние 51 feature.
- На момент сборки **нет активных background tasks или own workers**. Большие models/predictions остаются на сервере; локально сохранены source, tests, reports и малые receipts.

## 2. Лучший N-результат

### Рецепт high-z2 + owner-OOF median

1. Для train объектов с `z > 1` применён deterministic factor 2 через repeated fit indices, без физического дублирования данных.
2. Final fit: **28 183 weighted rows = 25 309 unique + 2 874 high-z repeats**. Internal: 20 214 + 2 212 = 22 426.
3. Expanded summary: mean/median/mode = `0/0.25/0.75`.
4. Blend: **40% high-z expanded + 60% old champion**.
5. Затем owner-2-fold median calibration, seed `20261126`. Кандидаты: `identity`, `median`, `affine`, `bins4`, `affine_vis`, `bins8`; выбор только по internal OOF. OOF NMAD **0.026760610**, identity **0.026803590**.
6. Fixed1071/997 и N не использовались в selection/calibration. Final predictions закрыты до reference evaluation.

### Метрики против old champion

| Выборка | Модель | NMAD | Bias | Выбросы |
|---|---|---:|---:|---:|
| N46 884 | old champion | 0.039850130 | −0.000420 | 9.5576% |
| N46 884 | **high-z2 + calibration** | **0.039589981** | **−0.000320** | **9.4766%** |

Paired whole-owner bootstrap, 2 000 draws:

- ΔNMAD = **−0.000260149**, CI95 **[−0.000483029, −0.000018178]**;
- Δoutlier fraction = **−0.000810511**, CI95 **[−0.001572988, −0.000038429]**.

Следовательно, `N_robust_win_vs_old = true`: point NMAD и outlier fraction ниже, обе CI95 ниже нуля. Selection audit и final/N independent audits PASS.

### Почему это не общая победа

| Выборка | Модель | NMAD | Выбросы |
|---|---|---:|---:|
| fixed1071 | previous physical32 | 0.036876177 | 10.9244% |
| fixed1071 | high-z2 + calibration | 0.037400686 | 10.9244% |
| fixed997 | previous physical32 | 0.034309133 | 10.3310% |
| fixed997 | high-z2 + calibration | 0.035098405 | 10.2307% |

Обе NMAD CI95 включают ноль, `robust_fixed_win = false`. Для production/generalization нужна новая независимая проверка.

Основной отчёт: `runs/euclid_q1_tabpfn_champion_expansion_2026_11_25/high_z2_calibrated_report_v1/REPORT_RU.md:1`
SHA256: `b37415636d7cd4480b7dcdbedf06e298ce8d94e84880acf4ba8ca17e455e9d6f`.

## 3. Данные и фотометрическая структура

### Расширение данных

- Dataset 5M: **5 000 000 unique F/S IDs = 2 402 418 F + 2 597 582 S**; прежний 2M сохранён как exact prefix, добавлены 3M new. Raw14 independent audit: 430 packets, 2 998 263 objects с ≥2 valid bands, 949 no-valid retained. PHZ только weak supervision, не strong truth. Полный calibrated 5M image/CLIP coverage не заявлен.
- Strong N/S/F: **248 494 = N184 898 + F60 683 + S2 913**. Strong-quality: **72 999 objects / 77 796 measurements**, raw14 и calibrated images **248 494/248 494**, 285 owners, pending 0. N fitting запрещено.
- Текущий champion dataset: **29 408 train = 21 156 original + 8 252 expanded**; original x/mask/z сохранены. Fixed1071, прежний subset997, N46 884. Internal fit 22 953, valid 6 455 = 3 654 primary old + 2 801 new diagnostic.
- Для fractional50: final fit **25 309 = 21 156 old + 4 153 new**; internal fit 20 214. Выбор новых долей детерминирован SHA256(`20261125:{object_id}`), без z/errors/fixed/N.

Ссылки:

- `runs/euclid_q1_dataset_5m_2026_11_22/REPORT_RU.md:1`
- `runs/euclid_q1_strong_allfields_2026_11_22/REPORT_RU.md:1`
- `runs/euclid_q1_tabpfn_champion_expansion_2026_11_25/dataset_audit_v1/audit.json:1`

### 2D table measurement+error

`band_table_v1/source/band_table.py:71` реализует immutable `BandTable`:

- `values(objects,9,2)` с каналами `flux_ujy` и `fluxerr_ujy`;
- отдельные `valid` и champion `mask(objects,9)`;
- явные band names и read-only arrays;
- `from_native`, `from_normalized`, `to_native`, `to_normalized`, `physical_features`, `model_feature_names`, `to_model_matrix`.

Model boundary для TabPFN/CatBoost остаётся обычной матрицей `(objects,51)`:

- 9 normalized flux;
- 9 normalized error;
- 9 mask;
- 9 `arcsinh(SNR)`;
- 15 colours.

**Ошибка не игнорируется и не появилась лишь теперь:** она уже присутствовала в normalized recipe и использовалась для SNR. Новый класс делает это явным и сохраняет provenance. Для простого classical ML специальный класс не обязателен — можно подавать numpy arrays напрямую.

NaN/±inf/negative flux/nonpositive errors сохраняются в raw table без imputation. Base/physical medians вычисляются только по fit и применяются только на model boundary. Normalized provenance даёт bit-exact `to_normalized()` roundtrip без скрытого dtype cast. Информация, уже стёртая в старом normalized `NaN` (включая исходное invalid error), не восстанавливается и не импутируется.

Ограничение fixed997: пять внешних bands отсутствуют в native raw14, поэтому полный native physical32 из них не восстанавливается; full fixed1071 восстановлен exact из normalized source. Для четырёх Euclid bands legacy float32 cast необходим для bit equality и не применяется скрыто.

Проверки:

- real replay: train 29 408, internal valid 6 455, fixed 1 071, N 46 884; native new 8 252 и N 46 884;
- independent audit: **8 704 194 comparisons, mismatches=0, max_abs=0**;
- synthetic checks 7/7;
- production 6/6 + independent 8/8 + прежний 18/18 tests PASS с `-W error`;
- Ruff и local/remote SHA-readback PASS.

Ссылки:

- `runs/euclid_q1_tabpfn_champion_expansion_2026_11_25/band_table_v1/REPORT_RU.md:1`
- `runs/euclid_q1_tabpfn_champion_expansion_2026_11_25/band_table_independent_audit_v1/results_v1/REPORT_RU.md:1`

## 4. Основные эксперименты и их результаты

### TabPFN fraction50 и joint summary

| Модель | fixed1071 NMAD / outliers | fixed997 NMAD / outliers | N NMAD / outliers |
|---|---:|---:|---:|
| Previous physical32 | 0.036876177 / 10.9244% | 0.034309133 / 10.3310% | 0.039850130 / 9.5576% |
| 30% expanded50 + 70% old | 0.036943432 / 11.2045% | 0.035282930 / 10.6319% | 0.039766332 / 9.6472% |
| Joint summary + blend 35/65 | 0.037006894 / 11.1111% | 0.034814018 / 10.4313% | 0.040143177 / 9.7048% |
| High-z2, no calibration | 0.037448036 / 11.1111% | 0.035142829 / 10.4313% | 0.039640103 / 9.4617% |
| High-z2 + owner-OOF median | 0.037400686 / 10.9244% | 0.035098405 / 10.2307% | 0.039589981 / 9.4766% |
| High-z × final50 × old ensemble | 0.036981466 / 11.0177% | 0.035161857 / 10.4313% | 0.039681245 / 9.6387% |
| Final50 + median calibration | 0.036912248 / 11.2045% | 0.035253127 / 10.6319% | 0.039732738 / 9.6280% |

- Final50 internal: NMAD 0.026539873 против champion 0.026932748; fixed robust win false.
- Joint expanded-summary/blend: 315 internal candidates, выбран `mode=1`, blend 0.35, internal NMAD 0.026503451; fixed robust win false.
- High-z2 internal: blend 0.4, selected NMAD 0.026803581; independent internal audit PASS.
- High-z2 без calibration на N: outlier CI95 ниже нуля, но NMAD CI включает ноль. Calibration добавляет отрицательные CI95 и для NMAD, и для outliers.
- Final50 median calibration: OOF улучшение 0.026484194 против identity 0.026539869, но fixed robust win false; calibrated−old N CI95 включают ноль.

Отчёты:

- `runs/euclid_q1_tabpfn_champion_expansion_2026_11_25/final_report_v1/REPORT_RU.md:1`
- `runs/euclid_q1_tabpfn_champion_expansion_2026_11_25/joint_report_v1/REPORT_RU.md:1`
- `runs/euclid_q1_tabpfn_champion_expansion_2026_11_25/high_z2_report_v1/REPORT_RU.md:1`
- `runs/euclid_q1_tabpfn_champion_expansion_2026_11_25/high_z2_calibrated_report_v1/REPORT_RU.md:1`
- `runs/euclid_q1_tabpfn_champion_expansion_2026_11_25/calibration_report_v1/REPORT_RU.md:1`

### High-z × final50 × old ensemble

231 simplex-кандидата, выбраны веса high-z 0.05, final50 0.90, old 0.05; затем owner-OOF identity.

| Модель | internal NMAD | fixed1071 NMAD | fixed997 NMAD | N NMAD / outliers |
|---|---:|---:|---:|---:|
| New ensemble | **0.026454802** | 0.036981466 | 0.035161857 | 0.039681245 / 9.6387% |
| High-z selected (internal до calibration; fixed/N после прежней owner-OOF median calibration) | 0.026803581 | 0.037400686 | 0.035098405 | 0.039589981 / 9.4766% |
| Final50 selected | 0.026539873 | 0.036943432 | 0.035282930 | 0.039766332 / 9.6472% |
| Old champion | 0.026932748 | 0.036876177 | 0.034309133 | 0.039850130 / 9.5576% |

Это лучший internal результат, но robust improvement на N/fixed отсутствует. Selection/final audits PASS, 9/9 tests, Ruff PASS.
Отчёт: `runs/euclid_q1_tabpfn_champion_expansion_2026_11_25/highz_final50_ensemble_v1/report_v2/REPORT_RU.md:1`
SHA256: `d583518e0965251debb70d9ed9823f1d8ce0558f5d9689a5a7ee862759254f9e`.

### Nonlinear, outlier gate и isotonic

- `highz_nonlinear_calibration_v1`: 2D bins и local affine хуже OOF; выбран прежний median. Predictions совпадают с прежним N robust win, нового улучшения нет. 13/13 tests PASS.
- `highz_outlier_gate_v1`: risk-gate выбрал identity, 0% internal switches. Нового эффекта нет; N robust win только inherited. 15/15 tests PASS.
- `highz_isotonic_calibration_v1`: isotonic NMAD 0.035925291, quantile-median 0.030522523 против identity 0.026803590; выбран identity. Нового fixed/N improvement нет. 9/9 tests PASS.

Отчёты по этим трём направлениям:

- `runs/euclid_q1_tabpfn_champion_expansion_2026_11_25/highz_nonlinear_calibration_v1/report_v1/REPORT_RU.md:1`
- `runs/euclid_q1_tabpfn_champion_expansion_2026_11_25/highz_outlier_gate_v1/report_v1/REPORT_RU.md:1`
- `runs/euclid_q1_tabpfn_champion_expansion_2026_11_25/highz_isotonic_calibration_v1/report_v1/REPORT_RU.md:1`

### Другие закрытые negative результаты

- ResMLP fixed997 NMAD 0.076814;
- multimodal Fusion fixed997 NMAD 0.067940;
- robust 5-fold TabPFN fixed997 NMAD 0.035749;
- все они не превзошли previous distribution и не должны перезапускаться как новые эксперименты.

## 5. Весь классический native2d baseline

Все модели обучались на measurement+error (51 features). Internal fit 20 214 / valid 6 455, final all 29 408, target-free fixed1071 и N46 884. Imputation/standardization только по соответствующему train, CPU2, GPU и hyperparameter search не использовались.

| Метод | internal primary NMAD | fixed1071 NMAD | fixed997 NMAD | N NMAD / outliers |
|---|---:|---:|---:|---:|
| CatBoost | 0.049230 | 0.065692 | 0.063263 | 0.068875 / 15.1459% |
| Random Forest | 0.062263 | 0.096161 | 0.095371 | 0.084375 / 17.6243% |
| MLP | 0.056071 | 0.071300 | 0.066496 | 0.068686 / 16.2443% |
| LLR | 0.049965 | 0.066519 | 0.063011 | 0.338331 / 58.2054% |
| GAM | 0.078177 | 0.102944 | 0.100585 | 0.111780 / 24.2663% |
| previous physical32 | 0.026933 | 0.036876 | 0.034309 | 0.039850 / 9.5576% |
| high-z calibrated | 0.026761 | 0.037401 | 0.035098 | 0.039590 / 9.4766% |

Все paired whole-owner ΔNMAD CI95 полностью выше нуля: ни одного robust fixed или N NMAD win. LLR сохранил **149 nonfinite N predictions** после unclipped `expm1`; они не удалялись и не клиппировались.

Независимый consolidated audit четырёх non-CatBoost моделей (RF, MLP, LLR, GAM): strict load, exact inference replay, **435 280 prediction values**, 32 comparisons и 64 000 bootstrap draws. CatBoost проверен отдельным независимым `CATBOOST_NATIVE2D_INDEPENDENT_AUDIT_PASS` со strict CBM load: **108 820 prediction values**, 8 comparisons и 16 000 draws. Итог для пяти методов — **544 100 prediction values, 40 comparisons и 80 000 draws**; именно этот отдельный CatBoost audit используется в итоговой сумме. Другой producer receipt `catboost_native2d_v1/independent_audit_v1/audit.json` содержит 6 comparisons/12 000 draws и в итоговую сумму не входит. Полный integration **50/50 tests и Ruff PASS**, активных процессов нет.

Ссылки:

- `runs/euclid_q1_tabpfn_champion_expansion_2026_11_25/catboost_native2d_v1/REPORT_RU.md:1`
- `runs/euclid_q1_tabpfn_champion_expansion_2026_11_25/catboost_native2d_independent_audit_v1/results_v1/audit.json:1` — источник CatBoost 8 comparisons/16 000 draws и итоговых 40/80 000;
- `runs/euclid_q1_tabpfn_champion_expansion_2026_11_25/catboost_native2d_independent_audit_v1/results_v1/REPORT_RU.md:1`
- `runs/euclid_q1_tabpfn_champion_expansion_2026_11_25/classical_native2d_independent_audit_v1/REPORT_RU.md:1`
- `runs/euclid_q1_tabpfn_champion_expansion_2026_11_25/classical_native2d_independent_audit_v1/consolidated_audit_v1/audit.json:1`

## 6. Provenance и численное восстановление old champion

Первый old recovery вычислил fixed+N predictions, но остановился на exact fixed gate: mismatch только в последнем batch из 47 объектов, ensemble max abs 0.0001810789. Это не scientific blend result.

Проверки показали:

- train 21 156×51 и fixed 1 071×51 matrices: 0 different cells;
- normalizer identical;
- отдельный fixed-only numerical replay побитно воспроизвёл original champion по всем 1 071 и всем summaries.

Поэтому final old fixed использует **direct saved original predictions**, N — сохранённый recovery. Independent final audit отдельно проверяет direct fixed identity, diagnostic SHA и expanded ensemble. Первый failed recovery не переименован в успешный и не должен перезапускаться без необходимости.

## 7. Проверки и их статус

- High-z2 + calibration: selection/final/N independent audits PASS; 8 artifacts local SHA-readback PASS.
- High-z × final50 × old ensemble: selection/final audits PASS; 9/9 tests.
- Четыре follow-up scopes: 46/46 tests и Ruff PASS.
- BandTable: production 6/6 + independent 8/8 + прежний 18/18 tests PASS с `-W error`; independent audit 8 704 194 comparisons.
- Classical native2d: 50/50 tests и Ruff PASS; consolidated strict-load replay и 32 comparisons/64 000 draws; отдельный CatBoost independent audit 8 comparisons/16 000 draws; совокупно 544 100 prediction values, 40 comparisons и 80 000 draws.
- Local SHA-readback выполнен для итоговых отчётов и receipts.
- Активных own workers/background tasks на момент сборки нет.

Эти проверки подтверждают артефакты и вычисления, а не blind-качество модели.

## 8. Карта исходников и отчётов

### Главный run

- Локально: `runs/euclid_q1_tabpfn_champion_expansion_2026_11_25`
- Сервер: `/home/kadyrov/mash/astro/experiments/euclid_q1_tabpfn_champion_expansion_2026_11_25`

### Ключевые источники

- Feature recipe: `source/run_internal.py`, `source/champion_features.py`
- High-z oversampling: `source/oversample_high_z.py`
- Owner calibration: `source/owner_calibration.py`
- 2D adapter: `band_table_v1/source/band_table.py`
- CatBoost native2d: `catboost_native2d_v1/source/`
- Classical consolidated audit: `classical_native2d_independent_audit_v1/source/`

### Основные отчёты

- Best N: `high_z2_calibrated_report_v1/REPORT_RU.md`
- Ensemble: `highz_final50_ensemble_v1/report_v2/REPORT_RU.md`
- Final50: `final_report_v1/REPORT_RU.md`
- Joint: `joint_report_v1/REPORT_RU.md`
- Final50 calibration: `calibration_report_v1/REPORT_RU.md`
- BandTable: `band_table_v1/REPORT_RU.md`
- Classical: `catboost_native2d_v1/REPORT_RU.md` и `classical_native2d_independent_audit_v1/REPORT_RU.md`
- Хронология: `AGENTS.md` и `docs/status.md`

Все пути выше относительные к `runs/euclid_q1_tabpfn_champion_expansion_2026_11_25`, если не указан другой корень.

## 9. Ограничения для проверяющего агента

- Не изменять старые source/artifacts, models, predictions и normalizers. Работать в новом review namespace.
- Не повторять завершённые fits/downloads. Сначала читать receipts и independent audits.
- Fixed1071/997 и N уже раскрыты: это development, не blind test. Не использовать их для selection/tuning/calibration.
- N fitting остаётся запрещённым для прежних strong-data протоколов. Не считать PHZ/SPE strong truth.
- Не добавлять пакеты, не менять shared environment, не трогать чужие процессы, cloud, Slides, Telegram и commits.
- Большие predictions/models остаются на сервере. Локально передавать только source/tests/reports/receipts.
- CatBoost: `/home/kadyrov/mash/astro/repo/.venv/bin/python` (1.2.10). TabPFN env: `/home/kadyrov/mash/astro/experiments/euclid_q1_meeting_followup_2026_11_20/env_tabpfn2_v1/bin/python`.
- CatBoost не установлен в TabPFN env. Не устанавливать его туда и не менять существующие env.
- Все fixed/N failures и negative результаты сохранить, не скрывать и не переиначивать в победу.

## 10. Как проверять без повторного обучения

1. Прочитать этот handoff и `high_z2_calibrated_report_v1/REPORT_RU.md`.
2. Сверить `high_z2_calibration_final_audit_v1/audit.json` и N independent audit: point NMAD/outliers и обе CI95 ниже нуля.
3. Проверить fixed tables: previous physical32 остаётся лучше по NMAD; robust fixed win false.
4. Сверить `classical_native2d_independent_audit_v1/consolidated_audit_v1/audit.json`: все ΔNMAD CI95 выше нуля.
5. Для BandTable проверить shapes `(objects,9,2)`, mask shapes, feature names и independent audit 8 704 194 comparisons.
6. При необходимости повторить только unit/integration tests, а не полный fit. Пример:

```bash
PYTHONPATH="$PWD/runs/euclid_q1_tabpfn_champion_expansion_2026_11_25" \
  .venv/bin/python -W error -m unittest discover \
  -s runs/euclid_q1_tabpfn_champion_expansion_2026_11_25/tests -p 'test_*.py' -v
```

7. Проверить SHA из `SHA256.json` этого пакета. Не считать source-only receipts доказательством blind-качества.

## 11. Открытые вопросы для следующего этапа

- Как получить robust fixed improvement без подбора по уже раскрытым fixed/N?
- Подтвердить high-z2 + calibration на действительно независимой проверке, не превращая disclosed N в новый blind test.
- Улучшить internal-best ensemble без ухудшения N и fixed.
- Сохранить provenance при другой photometry/dtype без скрытого округления или imputation.
- Оценить nonfinite LLR predictions как ошибку метода/покрытия, не удалять их молча.
- Не считать появление нового класса BandTable научным улучшением качества: это representation/compatibility work.

**Итог:** найден рабочий TabPFN high-z2 + owner-OOF median с robust N improvement. Fixed/general champion не заменён. Все остальные результаты, включая отрицательные classical baselines, сохранены и доступны для независимой проверки.


## 12. Инструкция для проверяющего агента

- Начать с разделов 1–4: сначала установить фактический N-результат и отсутствие fixed-выигрыша, затем перейти к данным и рецептам.
- Сопоставить каждое ключевое число с `MANIFEST.json` и указанными первичными reports/audits; не использовать этот handoff как единственное доказательство.
- Отдельно проверить: N robust win, отсутствие fixed robust win, отрицательные classical baselines, exact 2D representation, отсутствие активных процессов и SHA.
- Сформировать заключение по четырём пунктам: `N_result`, `fixed_result`, `representation_result`, `validation_result`. Не объединять их в неопределённое «всё работает».
- Не запускать дорогие fits/downloads и не менять исходные artifacts. При проверке использовать unit/integration tests и strict-load replay сохранённых моделей.
- Сообщить любое несоответствие с указанием файла, строки/поля, ожидаемого и фактического значения. Не подгонять рецепт или метрику под ожидаемый результат.
