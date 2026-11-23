# Звіт до лабораторної роботи № 3

## 1. Мета роботи

Коротко опишіть мету й предметну задачу: класичного дерева рішень на наборі Wine.

## 2. Постановка задачі

- набір даних і кількість спостережень;
- ознаки й три класи;
- train/test split;
- параметри model search;
- очікуваний формат метрик і графіка.

## 3. Ручний приклад impurity

Для labels `[A,A,B,B]`:

| Значення | Розрахунок | Результат |
|---|---|---:|
| Gini parent | ... | ... |
| Entropy parent | ... | ... |
| Weighted children | ... | ... |
| Gain | ... | ... |

## 4. Реалізовані функції

| Функція | Що реалізовано | Перевірка |
|---|---|---|
| `class_impurity` | ... | ... |
| `split_impurity_gain` | ... | ... |
| `split_data` | ... | ... |
| `build_decision_tree` | ... | ... |
| `search_tree_parameters` | ... | ... |
| `top_feature_importances` | ... | ... |
| `build_random_forest` | ... | ... |
| `compare_forest_sizes` | ... | ... |
| `search_forest_parameters` | ... | ... |

Додайте лише ключові фрагменти коду, які пояснюють subject behavior.

## 5. Глибина й переобучення

| Глибина | Train accuracy | Test accuracy | Різниця |
|---|---:|---:|---:|
| 1 | | | |
| 2 | | | |
| 3 | | | |
| 4 | | | |
| 6 | | | |
| None | | | |

Поясніть спостережуваний train/test gap і вплив pruning.

## 6. GridSearchCV

- найкращий criterion;
- max_depth;
- min_samples_leaf;
- ccp_alpha;
- CV macro-F1;
- як test залишалася поза parameter selection.

## 7. Фінальна оцінка

Наведіть один фінальний refit:

- test accuracy;
- test macro-F1;
- confusion matrix;
- precision і recall за Wine-класами.

Поясніть помилкові класи й одне normal/boundary/failure приклад.

## 8. Feature importances

Додайте таблицю п'яти найважливіших ознак із важливостями. Поясніть, що ranking описує fitted tree і не доводить causality.

## 9. Random Forest порівняння

| Кількість дерев | Train accuracy | Test accuracy | OOB accuracy | Macro-F1 |
|---:|---:|---:|---:|---:|
| 25 | | | | |
| 50 | | | | |
| 100 | | | | |

Окремо наведіть:

- найкращі forest parameters;
- forest CV macro-F1;
- test accuracy і macro-F1;
- OOB score;
- порівняння Decision Tree і Random Forest;
- пояснення bootstrap, `max_features` і majority vote.

## 10. Візуальні докази

- перші рівні дерева;
- матриця помилок;
- [workflow-схема](diagrams/decision-tree-workflow.svg);
- [impurity-split схема](diagrams/impurity-split.svg).
Додайте [Random Forest workflow](diagrams/random-forest-workflow.svg) і поясніть OOB/majority vote.

## 11. Перевірка й помилки

Вставте реальний результат:

```powershell
.\.venv-stable\Scripts\python.exe main.py
.\.venv-stable\Scripts\python.exe -m pytest tests/test_implementation.py -v
.\.venv-stable\Scripts\python.exe -m pytest -v
```

Опишіть виявлену помилку, diagnosis і виправлення.

## 12. Контрольні запитання

Дайте власні відповіді на питання з README. Не копіюйте викладацький answer key.

## 13. Висновок

Назвіть найкращу конфігурацію, ознаки переобучення, компроміс pruning і обмеження висновку.

