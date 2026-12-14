# P_final_no_stars: результат

Повторён полный Prefect-рецепт `P_final`: selection, два CLIP pretrain по 12 эпох, шесть fine-tune по
40 эпох, standalone inference, CatBoost/RF/ANNz/LLR/GAM и отчёт. Из supervised train, zval и всех
evaluation-панелей удаляются объекты с классом `STAR` от frozen F/S-only классификатора
`euclid_q1/fs_honest_classifier/v1` (calibrated argmax). Это predicted STAR, а не спектроскопические
метки. QSO/AGN сохранены. SSL pretrain выполнен as-is.

## Состав выборок

- Дообучение: **21 020** объектов против 21 156 у исходного `P_final` (удалено 136).
- ZVAL: **1 056** против 1 071 (удалено 15); исходный split сохранён, новый RNG не использовался.
- N-A/N-B: **36 858** против 36 876 (удалено 18).
- H6 overall: **17 300** против 18 155 (удалено 855).
- Весь union selection: 81 209 ID; 1 101 уникальный predicted STAR, 80 108 non-STAR ID.
- Selection SHA-256: `75b74056faf0eb8feb48e23b1a4de555b6f576530e79ebd81dcc630eba27d132`.

## Главные метрики

Все сравнения с исходным `P_final` выполнены на одинаковых kept-ID. Δ = new − baseline.

| Выборка | n | New NMAD | Baseline NMAD | Δ NMAD | 95% CI Δ |
|---|---:|---:|---:|---:|---:|
| ZVAL, F/S development | 1 056 | 0.032661 | 0.032015 | +0.000646 | [−0.002537; +0.002792] |
| N-A/N-B | 36 858 | 0.025420 | 0.025878 | −0.000459 | [−0.001723; +0.000743] |
| N, все источники, common-finite | 52 799 | 0.029704 | 0.030302 | −0.000598 | точечная оценка |
| HETDEX H6, paired | 12 430 | 0.048936 | 0.046348 | +0.002589 | [+0.000375; +0.005865] |
| F VALID | 1 095 | 0.018693 | 0.019676 | −0.000983 | [−0.002107; +0.001314] |

На N-A/N-B доля выбросов: **2.8813%** у new против **2.8759%** у baseline; разница не разрешена.
На H6: **19.4047%** против **18.5841%**, Δ = **+0.8206 п.п.**, CI95 **[+0.1617; +1.8873] п.п.**
На ZVAL доля выбросов одинакова: **5.1136%**.

Для общего N sources на 52 799 ID доля выбросов **7.6327%** у new против **7.3600%** у baseline,
Δ = **+0.2727 п.п.** Для этой дополнительной paired-агрегации вычислены точечные значения без
отдельного bootstrap CI. В `facts.json` использована та же common-finite маска всех методов.

Внешние сравнения на N sources (`n=52 799`): Phosphoros NMAD **0.036336**, PHZ Euclid **0.044619**;
new — **0.029704**. H6 hybrid имеет NMAD **0.044479** против **0.052958** у Phosphoros; pure new против
Phosphoros имеет пограничный CI, поэтому преимущество на H6 не утверждается.

## Интерпретация

Единого улучшения от фильтрации нет. На N-A/N-B и общем N sources NMAD стал немного ниже, но на H6
NMAD и доля выбросов статистически заметно ухудшились. Улучшения в отдельных N-подгруппах (`VIS≥22.5`
и `0.6≤z<1`) являются номинальными результатами без поправки на множественные сравнения.

Paired Δ одновременно включает изменение supervised train, новый CLIP pretrain и фильтрацию test IDs;
его нельзя приписывать только удалению звёзд. Классификатор может удалять галактики/QSO и оставлять
звёзды. ZVAL — повторно используемая development-выборка. H6 paired `n=12 430` отличается от primary
`n=12 384`, поскольку primary дополнительно требует finite Phosphoros и PHZ; ухудшение сохраняется и на
primary (`Δ NMAD +0.002563`, CI95 `[+0.000341; +0.005822]`).

## Проверка

- Независимый пересчёт всех 19 paired-блоков и пяти `N_sources` groups: **PASS**, расхождения `0.0`.
- Два CLIP checkpoint, шесть fine-tune checkpoint, шесть standalone NPZ и пять classical models: **PASS**.
- Training-time и standalone predictions совпадают побитово.
- Все kept-ID non-STAR; baseline после selection имеет те же ID и порядок.
- Полный unittest: **216/216 PASS**; Ruff и mypy: **PASS**; GitHub CI: **PASS**.
- Независимый audit HTML/report-data/metrics/CSV, JSON, TeX и семи PDF: **PASS**.

Источники: [facts.json](facts.json), [независимая проверка](independent_verification.json),
[selection audit](selection_audit.json), [pretrain](pretrain_verification.json),
[fine-tune](finetune_verification.json), [inference](inference_verification.json),
[metrics](metrics/), [tables](tables/), [figures](figures/), [configs](configs/).
Полные HTML, report-data, object-level predictions и checkpoints остаются на GPU-сервере.
