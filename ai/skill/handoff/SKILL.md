---
name: handoff
description: Use when preparing a project handoff for another agent, especially when a static report must not be mistaken for a reusable skill.
---

# Handoff

## Overview

Скилл — это переиспользуемая процедура и инструмент сборки. `HANDOFF.md` — отдельный результат её применения к конкретному проекту. Статический отчёт, переименованный в `SKILL.md`, скиллом не является.

## When to use

- Нужно передать другому агенту текущее состояние, доказательства, ограничения и следующий шаг.
- Есть результаты нескольких экспериментов, receipts и независимые проверки.
- Нужен воспроизводимый handoff с SHA256, а не пересказ отчёта по памяти.

Не использовать для научного отчёта или презентации: они могут быть evidence, но не заменяют operational handoff.

## Required contract

Пакет скилла содержит эту инструкцию, `TEMPLATE.md`, `build_handoff.py`, synthetic example и behavioral-тесты. Результат применения содержит отдельные `HANDOFF.md` и `SHA256.json` и не подменяет файлы скилла.

Входной JSON обязан включать:

- `title`, `generated_at`, `audience`, `purpose`, `project_root`;
- `summary` и произвольные `sections` с текущим состоянием, методами и ограничениями выводов;
- `artifacts` с относительными путями и SHA256 первичных reports/audits;
- `verification` со статусами `PASS`, `FAIL`, `BLOCKED` или `UNKNOWN` и evidence;
- `constraints` и `next_actions` для следующего агента.

`project_root` может быть абсолютным или относительным к manifest. Artifact paths должны оставаться внутри него. Незавершённые или failed проверки сохраняются и приводят к статусу `HANDOFF_GENERATED_WITH_UNVERIFIED_ITEMS`, а не к фиктивному PASS.

## Procedure

1. Зафиксировать, что следующий агент должен проверить или продолжить, что уже закрыто и что нельзя повторять.
2. Собрать первичные reports/audits. Сохранить отрицательные результаты, development-ограничения и failed receipts. Не повторять дорогие fits/downloads ради оформления.
3. Заполнить manifest по `example/handoff.json`. Числа брать из первичных артефактов, а не из памяти.
4. Выполнить:

```bash
python ai/skill/handoff/build_handoff.py \
  --input <work/handoff.json> \
  --output <work/HANDOFF.md> \
  --receipt <work/SHA256.json>
```

5. Повторить команду и проверить побайтовую идентичность. Сверить SHA256 артефактов и выхода, прочитать итоговый `HANDOFF.md` как следующий агент.

## Quick reference

| Проверка | Команда |
|---|---|
| Behavioral-тесты | `python -m unittest discover -s ai/skill/handoff/tests -p 'test_*.py' -v` |
| Synthetic example | Запустить builder для `example/handoff.json` в новый output |
| Полный diff | Проверить, что в PR есть generator/template/tests, а не только отчёт |

## Common mistakes

| Ошибка | Исправление |
|---|---|
| Готовый отчёт помещён в `SKILL.md` | Вернуть в `SKILL.md` переиспользуемую процедуру, отчёт формировать отдельно |
| В handoff только успехи | Добавить negative results, ограничения и статусы непроверенного |
| Пути ведут за `project_root` | Исправить manifest; builder обязан отклонить их |
| SHA записан без readback | Пересчитать SHA файлов и выхода через builder |
| Скилл нельзя применить к другому проекту | Убрать предметные данные из generator и вынести их в manifest |
