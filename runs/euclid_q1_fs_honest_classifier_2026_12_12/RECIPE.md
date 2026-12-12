# Рецепт: F/S-only классификатор Euclid → frozen N inference

Документ описывает, как получен результат в `REPORT_RU.md`, как проверить готовые artifacts и как повторить эксперимент в новом server execution root.

Сначала прочитать `DEVIATIONS.md`: там зафиксированы фактические отклонения от буквального PREREG и portability-правки, не меняющие научные результаты.

## 1. Что включено в PR

- `source/`: весь pipeline;
- `tests/`: 37 synthetic/integration тестов;
- `vendor/`: текстовые dependencies P_final runtime;
- `source_history/`: исполненные версии файлов, изменённых после closure;
- `artifacts/train_grid_v1/*/model.pkl`: **все девять HGB-моделей**;
- `artifacts/train_grid_v1/*/calibrator.json` и `record.json`;
- `artifacts/model_freeze_v1/model.pkl`: выбранная frozen модель;
- 19 JSON receipts/metrics/audits плюс smoke receipts;
- `PREREG.md`, `REPORT_RU.md`, `DEVIATIONS.md`, `DUPLICATE_OWNER_CHECK.json`, `SHA256.json`.

Веса девяти кандидатов занимают около 16 МБ. Git LFS не требуется.

Большие features, predictions, image chunks и исходные каталоги не включены. Они остаются на сервере и идентифицируются по SHA.

## 2. Два режима

### A. Использовать готовую модель

Frozen model и calibrator уже находятся в PR:

```text
artifacts/model_freeze_v1/model.pkl
artifacts/model_freeze_v1/calibrator.json
```

Model SHA-256:

`eda1a0d06db5bfd30f77246ba3ebd7e3898f4a3196afc999af11385a32667fc0`

Calibrator SHA-256:

`94e4e56f88d247c03c30104256454ca0441da5c84394627aa8b0654040a93212`

Для inference нужны только входные признаки в порядке `pixel84 + pfinal514 = 598`. Обучение не требуется.

### B. Повторить эксперимент

Все выходные CLI используют `mkdir(exist_ok=False)`. Нельзя направлять их в исходный scope. Нужен новый пустой execution root `$E`, куда копируются `source`, `vendor` и `tests` из PR.

## 3. Окружение

Исходный прогон на `gpu`:

- Python 3.13.15;
- numpy 2.4.2, scipy 1.16.3, scikit-learn 1.8.0;
- pandas 3.0.1, pyarrow 23.0.1;
- torch 2.10.0+cu128, CUDA 12.8.

Локальные проверки выполняются через `uv` с Python ≥3.13. Для побитового повторения HGB/pickle нужны совместимые версии. Поле `seconds` и производные receipt SHA могут отличаться.

Научные вычисления — на сервере. HGB использует два CPU threads. N feature extraction требует одну видимую CUDA device; использованный memory fraction — 0.05.

## 4. Server roots и входные файлы

```bash
A=/home/kadyrov/mash/astro
E=$A/experiments/euclid_q1_fs_honest_classifier_repro_v1

Q=$A/experiments/euclid_q1_qso_improvement_2026_12_07
R=$A/experiments/euclid_q1_photoz_router_2026_12_08
I=$A/experiments/euclid_q1_image_classifier_2026_12_07
S=$A/experiments/euclid_q1_strong_allfields_2026_11_22
D=$A/datasets/euclid_q1/processed_5m_v6
P=$A/experiments/euclid_q1_clip_v2_2026_11/ft/P_final/P_final_20261025_state.pt
PY=$A/repo/.venv/bin/python
```

| Вход | Server path | SHA-256 |
|---|---|---|
| F/S train | `$Q/cohort_v1/train.parquet` | `394fd97af58c5a72e1e6dcf8d123e970c8b317ea893ad3a0d21b684a764e0a04` |
| F/S valid | `$Q/cohort_v1/valid.parquet` | `d07a46183e518210b1b2562eb02006282f03a5a25cdd458141d139be2db20b1b` |
| F/S test | `$Q/cohort_v1/test.parquet` | `98eafd4144f43b33d84e1bba8eaed2e9926bbff3ab035e1932739bcdf4e5d4b0` |
| pixel84 | `$Q/features_v1/features.npy` | `c91f7dfff25bc02a1630869b4d27fd0b1bd2b172297c4d24f3433bc03b8f25ab` |
| pixel index | `$Q/cache_v1/index.parquet` | `630eff13993d74f1e448ff98c92a3837b403353c9a694a8b2b07ba7f11cdf6a4` |
| P_final train | `$R/pfinal_train_v2/pfinal_predictions.npz` | `166030789a6bebea8d8219f5d30b3079f7646a5cdea6caa6e2a960f08713ab47` |
| P_final valid | `$R/pfinal_valid_v2/pfinal_predictions.npz` | `09759088ad8c5c1481fe09855ca9513ffdcdd2a5a3794ce6cae049beebd7c63d` |
| P_final test | `$R/pfinal_test_v2/pfinal_predictions.npz` | `97bbcf41220cb453a46cb25309e88288dc44d66cbf863906f1bc0d5a629ceb2b` |
| P_final state | `$P` | `b2e968521820bf0789450034e1d3164b41498694401d0d1bb4d172476bed10f0` |
| N DESI reference | `$I/reference_n_v2/reference.parquet` | `4dbc80d6b656b813cd06846f80ac78248c23d9f3777abe32b143c42078b52e4b` |
| raw14 | `$R/raw14_v1/raw14.npz` | `5e79075711d016b697af890868e13016718e647ead785aadd0d72edd615e3be8` |
| image index | `$S/final_image_index_v1/image_index.parquet` | `3dbff295c9eb756bae84d7a9eb2b88c92f122223b35163d663c8cea608aa0c09` |
| PHZ/baselines | `$I/phz_n_v2/phz.parquet` | `711a12f18ac017eabacc3203c6fe136d5126f411917326590e5d55f60070e368` |
| normalizers | `$D/metadata/normalizers.json` | `c951e1699d889c028f746d324552d9e7bacef5b0aaccc35e0398232415432f6c` |
| band descriptors | `$D/metadata/band_descriptors.npy` | `0fa64e08eba19f84a8912d9e7f3b2824bd701d1fee10929a9a92ae0e13f5bab5` |

SPE probabilities и PHZ bitmask читаются из объединённой reference+PHZ таблицы; отдельный SPE CLI input не нужен.

Перед запуском проверить входные SHA через `sha256sum`. Не создавать `$E`, если он уже содержит результаты другого запуска.

## 5. Локальные проверки PR

Из корня checkout:

```bash
uv run python -W error -m unittest discover \
  -s runs/euclid_q1_fs_honest_classifier_2026_12_12/tests -v

uv run ruff check \
  runs/euclid_q1_fs_honest_classifier_2026_12_12/source \
  runs/euclid_q1_fs_honest_classifier_2026_12_12/tests
```

Ожидается 37/37 PASS и Ruff PASS. Общий `uv run mypy .` имеет старую ошибку вне scope; см. `DEVIATIONS.md`.

## 6. Подготовка execution root

Из корня checkout:

```bash
R=runs/euclid_q1_fs_honest_classifier_2026_12_12
mkdir -p "$E"
cp -R "$R/source" "$R/vendor" "$R/tests" "$E/"
cd "$E"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
```

Для воспроизведения frozen model без обучения дополнительно скопировать нужный `model.pkl` и `calibrator.json` в `$E/model_freeze_v1/` вместе с `freeze.json` из PR artifacts.

## 7. F/S cohort: dedup и guarded split

```bash
"$PY" source/build_cohort.py \
  --cohort "$Q/cohort_v1/train.parquet" \
  --cohort "$Q/cohort_v1/valid.parquet" \
  --cohort "$Q/cohort_v1/test.parquet" \
  --min-qso 100 \
  --out "$E/cohort_v1"
```

Правила: минимальная separation в `(source,source_id)`, tie — минимальный ID; owners `(field,tile)` и пары ближе 10″ объединяются; один `StratifiedGroupKFold(7, seed=20261212)` без поиска seed.

Ожидается 19 511 → 18 960 объектов, 551 удалённый detection, 85 components.

| Роль | N | STAR | GALAXY | QSO/AGN | ID-set SHA-256 |
|---|---:|---:|---:|---:|---|
| train | 9 022 | 837 | 7 702 | 483 | `1642ff285e91330d260faeb283678ceb079b7ddad6db4658afb4279d6dc7912d` |
| validation | 3 223 | 247 | 2 841 | 135 | `bdc9e043922651609f9ea51767715a87f94baad4785780f28221184436b1e705` |
| calibration | 3 374 | 276 | 2 962 | 136 | `cba5035203623b803bd9bbd1759e6f2e81e4a497b47c978e51b65df525c90d72` |
| test | 3 341 | 232 | 2 980 | 129 | `c1288beaa56c8cbb4c1727bcc6a98659956f8f1c38ae28bd91ebcd1c2075d8e8` |

## 8. Target-free F/S features и audit

```bash
"$PY" source/build_features.py \
  --cohort-dir "$E/cohort_v1" \
  --pixel-features "$Q/features_v1/features.npy" \
  --pixel-index "$Q/cache_v1/index.parquet" \
  --pfinal "$R/pfinal_train_v2/pfinal_predictions.npz" \
  --pfinal "$R/pfinal_valid_v2/pfinal_predictions.npz" \
  --pfinal "$R/pfinal_test_v2/pfinal_predictions.npz" \
  --out "$E/features_v1"
```

Из P_final NPZ используются только `object_id` и `features`, не photo-z outputs. Fused order — 84 pixel + 514 P_final.

Ожидаемый bundle SHA:

`3f3dae978803eb127c96806d398d33d81ab35c821dd7fc1cf20067831293910d`.

Target-free pre-training audit:

```bash
"$PY" source/audit_cohort.py \
  --source-cohort "$Q/cohort_v1/train.parquet" \
  --source-cohort "$Q/cohort_v1/valid.parquet" \
  --source-cohort "$Q/cohort_v1/test.parquet" \
  --cohort-dir "$E/cohort_v1" \
  --features "$E/features_v1/features.npz" \
  --pixel-features "$Q/features_v1/features.npy" \
  --pixel-index "$Q/cache_v1/index.parquet" \
  --pfinal "$R/pfinal_train_v2/pfinal_predictions.npz" \
  --pfinal "$R/pfinal_valid_v2/pfinal_predictions.npz" \
  --pfinal "$R/pfinal_test_v2/pfinal_predictions.npz" \
  --out "$E/audit_v1"
```

Ожидается `FS_COHORT_FEATURES_INDEPENDENT_AUDIT_PASS`, **68 checks**, `test_target_read=false`. Исходный исполненный audit имел 72 checks и дополнительно читал test labels; см. `DEVIATIONS.md`.

## 9. Девять HGB, calibration и selection

```bash
"$PY" source/train_grid.py \
  --cohort-dir "$E/cohort_v1" \
  --features "$E/features_v1/features.npz" \
  --out "$E/train_grid_v1"
```

Grid: `{pixel,pfinal,fused} × class-weight exponent {0,0.5,1}`.

HGB: learning rate 0.05, 200 итераций, 15 листьев, min_samples_leaf 20, L2=1, `early_stopping=False`, seed 20261212.

Selection: максимум `(BA_F+BA_S)/2` на calibrated validation; ties — pooled NLL и имя. Победитель `fused_w0.5`, criterion 0.9293104604412681. Refit на train+validation+calibration отсутствует.

Независимый audit и freeze:

```bash
"$PY" source/audit_training.py \
  --training-dir "$E/train_grid_v1" \
  --cohort-dir "$E/cohort_v1" \
  --out "$E/train_audit_v1"

"$PY" source/freeze_model.py \
  --training-dir "$E/train_grid_v1" \
  --audit "$E/train_audit_v1/audit.json" \
  --out "$E/model_freeze_v1"
```

Ожидается 3 870 checks PASS. Область аудита описана в `DEVIATIONS.md`; это не независимый refit.

## 10. F/S test: closure перед evaluation

```bash
"$PY" source/predict_frozen.py \
  --cohort-dir "$E/cohort_v1" \
  --features "$E/features_v1/features.npz" \
  --freeze-dir "$E/model_freeze_v1" \
  --out "$E/test_predictions_v1"

"$PY" source/audit_prediction.py \
  --cohort-dir "$E/cohort_v1" \
  --features "$E/features_v1/features.npz" \
  --freeze-dir "$E/model_freeze_v1" \
  --predictions "$E/test_predictions_v1/predictions.npz" \
  --out "$E/test_prediction_audit_v1"
```

Требуется `FS_TEST_PREDICTION_CLOSURE_AUDIT_PASS`, 15 checks. Prediction worker читает только `object_id, role`.

Только затем evaluation:

```bash
"$PY" source/evaluate_frozen.py \
  --cohort-dir "$E/cohort_v1" \
  --predictions "$E/test_predictions_v1/predictions.npz" \
  --prediction-audit "$E/test_prediction_audit_v1/audit.json" \
  --freeze-dir "$E/model_freeze_v1" \
  --draws 2000 \
  --out "$E/test_eval_v1"

"$PY" source/audit_evaluation.py \
  --cohort-dir "$E/cohort_v1" \
  --predictions "$E/test_predictions_v1/predictions.npz" \
  --prediction-audit "$E/test_prediction_audit_v1/audit.json" \
  --results "$E/test_eval_v1" \
  --out "$E/test_eval_audit_v1"
```

Ожидается 570 checks PASS и predictions SHA:

`e2628277f9d5c89de55b238c95320f1e6759bc0480c98908383ad398c132a9c6`.

F/S test: accuracy 0.979946, BA 0.925661, mean F/S BA 0.929849; QSO precision/recall/AP 0.89431/0.85271/0.92922.

## 11. Frozen N target-free features

Эта фаза разрешена только после model freeze и F/S test evaluation audit. N reference loader читает только `object_id,image_available`.

```bash
export CUDA_VISIBLE_DEVICES=2

"$PY" source/build_n_features.py \
  --reference "$I/reference_n_v2/reference.parquet" \
  --raw14 "$R/raw14_v1/raw14.npz" \
  --image-index "$S/final_image_index_v1/image_index.parquet" \
  --freeze-dir "$E/model_freeze_v1" \
  --test-audit "$E/test_eval_audit_v1/audit.json" \
  --state "$P" \
  --processed "$D" \
  --batch 128 \
  --device cuda \
  --mem-frac 0.05 \
  --out "$E/n_features_v1"
```

Для smoke сначала использовать отдельный `$E/n_smoke_v1` и `--max-objects 8 --batch 8`.

Ожидается 58 937 объектов; full features SHA:

`755e2c3abcf38db3a8ffe949aa300b13cbe39fc91c4596ee0e0fbb06a24b6e00`.

## 12. Frozen N predictions и closure

```bash
"$PY" source/predict_n.py \
  --reference "$I/reference_n_v2/reference.parquet" \
  --features "$E/n_features_v1/features.npz" \
  --freeze-dir "$E/model_freeze_v1" \
  --test-audit "$E/test_eval_audit_v1/audit.json" \
  --out "$E/n_predictions_v1"

"$PY" source/audit_n_prediction.py \
  --reference "$I/reference_n_v2/reference.parquet" \
  --features "$E/n_features_v1/features.npz" \
  --freeze-dir "$E/model_freeze_v1" \
  --test-audit "$E/test_eval_audit_v1/audit.json" \
  --predictions "$E/n_predictions_v1/predictions.npz" \
  --out "$E/n_prediction_audit_v1"
```

Требуется `N_PREDICTION_CLOSURE_AUDIT_PASS`, 17 checks. Predictions SHA:

`aa302110304fc08690f0e6a0b0e0e8502623fc6f3f06122b32a0f0bad8f88383`.

## 13. N labels/PHZ/SPE: одна evaluation

Только после closure audit:

```bash
"$PY" source/evaluate_n.py \
  --reference "$I/reference_n_v2/reference.parquet" \
  --phz "$I/phz_n_v2/phz.parquet" \
  --predictions "$E/n_predictions_v1/predictions.npz" \
  --prediction-audit "$E/n_prediction_audit_v1/audit.json" \
  --freeze-dir "$E/model_freeze_v1" \
  --draws 2000 \
  --out "$E/n_eval_v1"

"$PY" source/audit_n_evaluation.py \
  --reference "$I/reference_n_v2/reference.parquet" \
  --phz "$I/phz_n_v2/phz.parquet" \
  --predictions "$E/n_predictions_v1/predictions.npz" \
  --prediction-audit "$E/n_prediction_audit_v1/audit.json" \
  --results "$E/n_eval_v1" \
  --out "$E/n_eval_audit_v1"
```

Ожидается 556 checks PASS. Все N CI — **whole-owner**, не whole-component.

### Контрольные результаты

- Ours–PHZ, N=57 309: BA 0.92908 против 0.67435; ΔBA +0.254734, CI95 [+0.247548,+0.262682].
- QSO ours: precision/recall/AP 0.79956/0.82555/0.86532.
- QSO PHZ: precision/recall 0.20099/0.24943; AP по непрерывной probability 0.21355.
- Ours–SPE, N=49 792: BA 0.93157 против 0.47784.
- Общие все три, N=48 748: BA 0.93224/0.67789/0.47493 для ours/PHZ/SPE.
- Calibrated − raw ΔBA −0.012804; raw остаётся диагностикой, а не post-hoc выбором.

## 14. Готовые artifacts и проверка повторения

Полная цепочка:

```text
cohort_v1 → features_v1 → audit_v1
→ train_grid_v1 → train_audit_v1 → model_freeze_v1
→ test_predictions_v1 → test_prediction_audit_v1 → test_eval_v1 → test_eval_audit_v1
→ n_features_v1 → n_predictions_v1 → n_prediction_audit_v1
→ n_eval_v1 → n_eval_audit_v1
```

В PR локальные receipts лежат в `artifacts/<phase>/`; на сервере фазы находятся непосредственно в execution root. Это учитывается в командах.

Для проверки повторения сравнивать:

- ID-set SHA и class counts;
- `features.npz` и predictions SHA;
- model/calibrator SHA;
- selection и все метрики;
- статусы независимых аудитов.

`seconds` и зависящие от времени/пути receipt SHA могут отличаться. Все основные payload hashes перечислены в `SHA256.json`.

## 15. Ограничения результата

- N historically disclosed: это не новый pristine blind test и не production adoption.
- DESI N ярче и иначе отобран, чем полный Euclid.
- F/S test — development holdout; исторический P_final имеет собственную историю.
- PRIMUS AGN — QSO/AGN proxy. В этой когорте F=PRIMUS и S=SDSS, поэтому field/source effects не разделяются.
- Один HGB seed; seed stability не оценивалась.
- Калибратор не перенёсся успешно на N. Не переключаться на raw по N.
- Полный список фактических отклонений и portability-правок — `DEVIATIONS.md`.
