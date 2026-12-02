---
name: handoff
description: Use when preparing a complete project handoff for another agent, especially when prior experiments must not be repeated or a static report could be mistaken for a reusable skill.
---

# Handoff

## Overview

Скилл — переиспользуемая процедура и инструменты сборки. `HANDOFF.md`, `DIALOGUE.jsonl` и receipts — отдельные результаты применения. Статический отчёт, переименованный в `SKILL.md`, скиллом не является.

Передайте результаты всех экспериментов, состояние данных, исходники, сведения о сбоях, хронологию и доступную историю диалога после удаления секретов. Укажите, какие операции завершены и какие результаты можно использовать повторно.

## When to use

- Нужна полная передача работы другому агенту без повторения fits/downloads.
- Есть несколько runs, positive/negative results, receipts и независимые проверки.
- Требуются воспроизводимый handoff, artifact hashes и архив диалога.

Не использовать вместо научного отчёта или презентации: они становятся evidence внутри handoff.

## Required contract

Пакет содержит `TEMPLATE.md`, `build_handoff.py`, `export_dialogue.py`, synthetic example и behavioral-тесты.

Manifest обязан содержать:

- `title`, `generated_at`, `audience`, `purpose`, `project_root`, `summary`, `sections`;
- `artifacts` с относительными путями и SHA256 первичных reports/audits/dialogue;
- `experiments`: name, status, run_path, recipe, result, reuse, do_not_repeat, evidence;
- `data_assets`: location, фактическое coverage, ограничения и evidence;
- `source_map`: entry points и их роли, location и SHA для локальных источников;
- `operations`: active tasks, own workers, server paths, pending и notes;
- `chronology`: даты решений/переходов и evidence;
- `dialogue`: artifact, число records/redactions и фактический coverage;
- `verification`, `constraints`, `next_actions`.

У каждого эксперимента должно быть поле `evidence` со списком имён из `artifacts`. Для `PENDING` и `NOT_RUN` подходит пустой список `[]`. Для `READY`, `COMPLETE`, `PARTIAL`, `FAILED` и `NEGATIVE` нужен хотя бы один артефакт. Последние четыре статуса также требуют `do_not_repeat=true`. Неизвестный результат отмечайте явно.

## Procedure

1. Зафиксировать цель передачи и проверить планы: выполнено, частично, pending. Составить реестр всех runs и запретов на повтор.
2. Собрать фактическое состояние данных и источников. Разделять raw14, native images, calibrated images, labels и usable model coverage. Сохранить failures и negative results.
3. Экспортировать события из `session/wire.jsonl`. В этом формате каждая непустая строка содержит JSON-объект с типом события в поле `type`. В примере `work/` — каталог для файлов передачи.

```bash
uv run python ai/skill/handoff/export_dialogue.py \
  --input session/wire.jsonl \
  --output work/DIALOGUE.jsonl \
  --receipt work/DIALOGUE_RECEIPT.json
```

Экспортёр сохраняет `context.append_message`, `context.append_loop_event`, `context.apply_compaction`, `context.undo` и `context.clear`. В receipt поле `coverage` перечисляет поддерживаемые типы, `included_records` и `skipped_records` показывают фактические количества, `redactions` — число замен. Для файла другого формата результат может быть пустым даже при успешном завершении. Укажите в манифесте фактический охват переписки и проверьте экспорт на наличие секретов перед передачей. Публикация дампа требует отдельной проверки конфиденциальности.

4. Заполнить manifest по `example/handoff.json`. Числа брать только из первичных артефактов и свежих read-only checks.
5. Собрать handoff:

```bash
uv run python ai/skill/handoff/build_handoff.py \
  --input work/handoff.json \
  --output work/HANDOFF.md \
  --receipt work/SHA256.json
```

6. Повторить обе команды и проверить побайтовую идентичность. Сверить SHA всех artifacts/dialogue/output, прочитать handoff как следующий агент и составить список возможных повторов, которые теперь закрыты.

## Quick reference

| Проверка | Команда |
|---|---|
| Все behavioral-тесты | `python -m unittest discover -s ai/skill/handoff/tests -p 'test_*.py' -v` |
| Synthetic example | В командах выше подставить `ai/skill/handoff/example/dialogue.jsonl` и `ai/skill/handoff/example/handoff.json`, сохранить результаты в отдельный каталог |
| Полнота | Проверить Experiment registry, Data assets, Source map, Operations, Chronology и Dialogue archive |
| Anti-repeat | Для каждого закрытого эксперимента есть evidence и `do_not_repeat=true` |

## Common mistakes

| Ошибка | Исправление |
|---|---|
| Готовый отчёт помещён в `SKILL.md` | Вернуть переиспользуемую процедуру, отчёт формировать отдельно |
| Перечислены только лучшие результаты | Добавить все runs, failures, negative results и pending |
| Следующий агент может повторить fit | Заполнить run_path/reuse/evidence и `do_not_repeat=true` |
| Raw/native data выданы за calibrated coverage | Разделить состояния каждого data asset |
| Дамп содержит credentials | Не передавать его; проверить redaction receipt и повторить privacy review |
| Сборщик отклоняет путь локального файла | Для `artifacts` и локального `source_map` укажите существующий файл внутри `project_root`, относительный путь и SHA-256. У записи `source_map` с `location: server` допустим абсолютный серверный путь. Сборщик сохраняет описание без проверки файла на сервере. |
