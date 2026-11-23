# Викладацький план лабораторної роботи № 3

> Цей план є пропозиційним для викладача й не подає вимоги як офіційну політику навчального закладу.

## Мета заняття

Перевірити, чи студент розуміє Gini/entropy, impurity gain, переобучення, bootstrap, feature subsampling, OOB, stratified CV і impurity-based feature ranking.

## Попередні вимоги

- виконано Lab2 або освоєно train/test split;
- встановлено стабільний Python >3.13;
- встановлено NumPy, scikit-learn, Matplotlib і pytest;
- студент знає macro-F1 і confusion matrix.

## Розклад: 120 хвилин

| Час | Дія викладача | Дія студента | Контрольна точка |
|---|---|---|---|
| 0–10 хв | перевірити runtime | створити .venv-stable і встановити deps | python --version |
| 10–25 хв | пояснити Gini/entropy | реалізувати TODO 1–2 | чистий node = 0 |
| 25–40 хв | перевірити weighted gain | доповнити split tests | ліві/праві sizes сумуються |
| 40–55 хв | перевірити stratified split | реалізувати TODO 3–4 | Wine 133/45 |
| 55–75 хв | пояснити depth/gap | реалізувати depth experiment | train/test table |
| 75–95 хв | пояснити GridSearchCV | реалізувати TODO 6 | 108 combinations, f1_macro |
| 95–105 хв | перевірити Random Forest API | реалізувати TODO 10–12 | forest/OOB і tree-vs-forest |
| 105–115 хв | перевірити forest CV | реалізувати TODO 13–16 | 48 combinations, plot і importances |
| 115–120 хв | oral defense | пояснити evidence | 3–4 deep answers |

## Процедура перевірки

```powershell
.\.venv-stable\Scripts\python.exe main.py
.\.venv-stable\Scripts\python.exe -m pytest tests/test_implementation.py -v
.\.venv-stable\Scripts\python.exe -m pytest tests/test_template.py -v
.\.venv-stable\Scripts\python.exe -m pytest -v
```

До повного запуску перевірити, що студент створив `student_implementation.py`.

## Контрольні точки

1. Gini/entropy — скінченні й pure node=0.
2. Weighted split gain враховує розміри гілок.
3. Train/test split має fixed random_state і stratify.
4. Test не фігурує в parameter search.
5. GridSearchCV uses f1_macro.
6. Feature names і importances мають однакову довжину.
7. Feature ranking не називається causal effect.
8. Plot і confusion matrix збережені реально.
9. Random Forest uses bootstrap і max_features.
10. OOB score доступний лише при bootstrap=True і oob_score=True.
11. Forest n_estimators порівнюється за train/test/OOB evidence.
12. Test forest parameters не обираються за test score.

## Здача студента

- student implementation;
- доповнений student tests;
- звіт;
- depth table;
- final test metrics;
- plot/tree/confusion evidence;
- 25 control answers або повний evidence-відповідь;
- реальний pytest log.

## Критерії

Базова 100-point rubric наведена в [README.md](README.md#критерії-оцінювання).

Рекомендований порядок перевірки:

1. baseline tests і reference;
2. validation/edge cases;
3. depth/CV evidence;
4. test metrics і feature importances;
5. report і oral defense.

## Діагноз і несправності

- Entropy NaN — перевірити нульові probabilities.
- Train=1.0 і test lower — перевірити depth/leaf/pruning.
- Wrong split counts — перевірити stratify і test_size.
- GridSearch params !=108 — перевірити сітку 2×6×3×3.
- Ranking до fit — заборонити reading before fit.
- Test used для parameter selection — позначити leakage.
- OOB з bootstrap=False — перевірити pairing параметрів.
- Forest GridSearch params !=48 — перевірити сітку 2×2×3×2×2.
- Перше RF-дерево названо середнім forest — пояснити majority/average ensemble.

## Аудит пробілів

### Покрито

- impurity;
- stratified split;
- depth і pruning;
- GridSearchCV;
- metrics;
- feature importance;
- random forest bootstrap, feature subsampling і OOB;
- forest GridSearchCV і n_estimators comparison;
- report і oral defense.

### Критичні прогалини

- test не має обирати параметри;
- OOB не називається independent test;
- teacher answers не віддавати студенту;
- student TODO залишаються явними.
