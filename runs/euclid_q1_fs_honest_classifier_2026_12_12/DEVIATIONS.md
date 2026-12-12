# Отклонения, ограничения аудита и отличия PR-кода от исполненного

Этот файл не меняет результаты. Он описывает, что фактически было выполнено, какие формулировки нельзя делать и что исправлено только для воспроизведения из PR.

Исторический `PREREG.md` и исходные receipts остаются неизменными. Исполненные версии изменённых позднее исходников находятся в `source_history/`.

## 1. Доступ к F/S test labels до prediction closure

PREREG разрешил labels builder для детерминированной стратификации, но сформулировал более строгий запрет на последующее чтение test target до closure.

Фактически исполненный `audit_cohort.py` дополнительно читал test target и пересчитывал классовые ограничения split до обучения. Этот аудит не выполнял fitting, selection или calibration и не передавал target дальше. Доказанной утечки в обучение из кода нет, но буквальное утверждение «test target вообще не читался до closure» было бы неверным.

Правильная формулировка:

- labels использовались для стратификации и независимой проверки split;
- fitting, model selection и calibration их не использовали;
- prediction worker получал только `object_id, role`;
- evaluation читал labels только после prediction closure.

Исправление для PR:

- текущий `source/audit_cohort.py` по умолчанию не запрашивает test target;
- `artifacts/pr_smoke/audit_safe_v1/audit.json`: 68 проверок PASS, `test_target_read=false`;
- исходная исполненная версия сохранена в `source_history/audit_cohort_executed.py` и давала 72 проверки;
- `--include-test-labels` существует только для post-closure сверки.

## 2. Порядок dedup и spatial components

PREREG описывал объединение повторных `(source,source_id)` до дедупликации. Исполненный код сначала дедуплицировал, затем строил components.

Проверка исходной F/S-когорты нашла **0 повторных source-групп, пересекающих разные `(field,tile)` owners**, и 0 строк в таких группах. Поэтому для этой когорты различие порядка не меняет owner linkage и split. См. `DUPLICATE_OWNER_CHECK.json`.

Receipt дополнительно сохраняет removed counts по классу и источнику, но не по полю; поле присутствует в role summaries.

## 3. N bootstrap по owners, не по spatial components

PREREG требовал тот же whole-component bootstrap, что для F/S. Исполненная N-оценка использовала `owner_tile` как bootstrap cluster.

Все N CI в отчёте и PR называются **whole-owner**, не whole-component. Поле `components` в JSON фактически содержит число owners. Точечные метрики не затронуты. Пересчёт по spatial components не выполнялся и относится к отдельному post-evaluation анализу.

## 4. F/S float16 cache против N float32 extraction

F/S pixel84 и P_final features использовали сохранённый float16 image cache. Новый N extraction получал float32 images из physical chunks и вычислял pixel84/P_final514 напрямую.

Это фактический численный input path, а не побитово одинаковый preprocessing. Raw14, P_final state, normalizers и descriptors имеют совпадающие SHA. Изменение dtype после N evaluation было бы новой exposed-development итерацией; сохранённые predictions не меняются.

## 5. Сила training audit

Аудит на 3 870 проверок независимо пересчитал калибровку сохранённых raw probabilities, метрики, ID, hashes и selection. Он не выполнял refit девяти HGB, не проверял raw model forward из feature bundle и не повторял оптимизатор калибратора.

Producer-код train-only fit, class weights и роли проверен статически. Теперь в PR дополнительно включены все девять `model.pkl`, их `calibrator.json` и `record.json`, что позволяет проверить raw forward и параметры моделей без повторного обучения. Нельзя называть исходный аудит независимым доказательством refit.

## 6. Исполненный `n_inference.py` и последующий evaluation gate

N features и N predictions были получены с `n_inference.py` SHA:

`b4b3367f9607336d72ba845a78ab43ae226785d03e5a30b1dc496db0d90db773`.

После N closure добавлен `validate_n_evaluation_gate`, изменивший SHA текущего файла. Исходная версия сохранена байт-в-байт в `source_history/n_inference_pre_evaluation.py`; её SHA совпадает с receipt. Текущий файл — совместимое расширение.

## 7. Freeze layout и полнота receipt

Исходный `freeze_model.py` искал source в `<training-dir.parent>/source`, поэтому работал только в исходной серверной раскладке. PR-версия берёт исходники от `__file__`; `test_freeze_works_outside_original_server_layout` проходит.

Исторический `freeze.json` не содержит непосредственно все cohort/input hashes и девять validation records. Он ссылается на training/selection/audit receipts, в которых эти данные есть. `RECIPE.md` и `SHA256.json` связывают полную цепочку. Исторический freeze receipt не переписывался: его SHA входит в последующие closures.

## 8. Vendor runtime и raw14

Исполненный N runtime импортировал `fthead_v11` и `v2common` из абсолютного legacy server path. В PR добавлены текстовые dependencies в `vendor/`; исходный `v2common.py` сохранён в `source_history/vendor_v2common_executed.py`.

PR-версия `n_runtime.py` использует packaged vendor, а vendor `v2common.py` вычисляет пути относительно `vendor/`. Это portability patch, а не другая научная версия. Проверка:

- 37/37 тестов локально и на сервере PASS;
- `artifacts/pr_smoke/n_vendor_smoke_v2/complete.json`: N feature smoke на 8 объектов PASS;
- smoke features SHA `15b1964120df99d509b783e6063bf93377d5732f3ebbdda26887c43e7fad1e97`, совпадает с исходным smoke.

Исторический raw14 не содержит ключ `bands`. PR-версия проверяет порядок полос только если ключ присутствует; shape `(N,14)` проверяется всегда, а сам исторический архив фиксируется SHA `5e790757…`. Первый vendor smoke остановлен на отсутствии `bands`; после исправления v2 прошёл.

## 9. N input paths, окружение и фигуры

N receipts содержат SHA, но не все исходные paths. Они восстановлены по совпадающим upstream manifests и явно записаны в `RECIPE.md`. Команды в рецепте восстановлены по CLI и server layout; исторические logs не являются полными argv-записями.

Исходное server environment:

- Python 3.13.15;
- numpy 2.4.2, scipy 1.16.3, scikit-learn 1.8.0;
- pandas 3.0.1, pyarrow 23.0.1;
- torch 2.10.0+cu128, CUDA 12.8.

Точное bitwise-воспроизведение pickle требует совместимых версий. Поле `seconds` и производные receipt SHA могут отличаться при повторе.

Фигуры в исходном scope не создавались; поставляются JSON, исходники и отчёт.

## 10. Общий mypy

В исходном workspace `uv run mypy .` останавливался на ранее существовавшей ошибке `python_sh/acquire_euclid_halpha_parallel.py:34` (`No parent module -- cannot perform relative import`). Она вне эксперимента и не исправлялась в этом PR. В чистом PR checkout `uv run mypy .` — **171 source file PASS**. Ruff и все профильные тесты проходят.
