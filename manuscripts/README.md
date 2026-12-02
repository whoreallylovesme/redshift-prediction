# Тексты работ

## Правила для текстов и отчётов

Текст каждой работы ведите в основном `.tex`-файле. Рисунки генерируйте кодом, таблицы и числа сверяйте с артефактами конкретного опыта (`facts.json`, `metrics/*.json`, журналы обучения). Указывайте выборку и единицы измерения. В отчётах и планах упоминайте ИИ-агентов только при исследовании самих агентов.

Используйте Unicode-кавычки «ёлочки», тире — в тексте и знак – в диапазонах. Шаблонные маркеры `<<…>>` перед сборкой заменяйте. Для русских текстов с `fontspec` и `polyglossia` нужен XeLaTeX или Tectonic. Формат научного отчёта и представление результатов описаны в [навыке отчёта по эксперименту](../ai/skills/make_report/SKILL.md), состав двух документов для кафедры — в [навыке месячного отчёта](../ai/skills/make_monthly_report/SKILL.md).

## Курсовая, май 2026

«Прогноз космологического красного смещения по фотометрическим признакам».

- [Курсовая работа](coursework/coursework.pdf) — архивный PDF, 40 страниц.
- [Презентация](coursework/presentation.pdf) — архивный PDF, 39 слайдов.
- [Исходник LaTeX](coursework/coursework.tex), [58 рисунков](coursework/figures/) и [эмблема МГУ](coursework/msu.jpg).

## Сборка курсовой

Потребуются Tectonic и системные шрифты Times New Roman и Courier New.
Выполните из корня репозитория:

```sh
cd manuscripts/coursework
mkdir -p build
tectonic -X compile --outdir build coursework.tex
```

Собранный PDF появится в `manuscripts/coursework/build/coursework.pdf`. Архивный PDF
хранится отдельно в `manuscripts/coursework/coursework.pdf`.
