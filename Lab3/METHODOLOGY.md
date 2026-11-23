# METHODOLOGY: покрокове виконання Lab3

## 1. Мета й очікуваний результат

Лабораторна формує вміння будувати й перевіряти дерево рішень на наборі Wine:

- обчислювати Gini, ентропію й приріст неоднорідності;
- порівнювати глибину й pruning-параметри;
- проводити stratified CV лише на train-вибірці;
- отримувати accuracy, macro-F1 і confusion matrix;
- пояснювати impurity-based feature importances як опис моделі.

Наступний крок — порівняти одиночне дерево з `RandomForestClassifier`:

- пояснювати bootstrap і `max_features`;
- аналізувати majority vote декількох дерев;
- порівнювати n_estimators за train/test/OOB метриками;
- добирати forest parameters через Stratified CV без test-leakage;
- інтерпретувати ensemble feature importances без causal claim.

Фінальний результат — [student_template.py](student_template.py), файл власної реалізації, доповнений student test, реальні графіки й звіт.

## 2. Prerequisites

Перед початком потрібні:

- стабільний Python новішого за 3.13 релізу;
- NumPy, scikit-learn, Matplotlib і pytest;
- навички train/test split і stratified sampling;
- поняття accuracy, precision, recall і матриці помилок.

Корисно переглянути Lab2 і порівняти дерево рішень із k-NN.

## 3. Вхідні дані й контракт

Вбудований Wine містить 178 рядків і 13 числових ознак.

```python
wine = load_wine()
features = np.asarray(wine.data, dtype=np.float64)
labels = np.asarray(wine.target)
```

Реалізуйте public API з [README contract](README.md#вхідні-дані-та-точний-контракт). Не змінюйте назви параметрів і типи повернення. Порожні дані, mismatch довжини й не-scalar impurity мають піднімати `ValueError`.

Нормальні, граничні й помилкові ситуації:

| Ситуація | Очікування |
|---|---|
| чистий вузол | Gini й entropy дорівнюють 0 |
| `[A,A,B,B]` | батьківські Gini/entropy дорівнюють 0.5/1 |
| поділ `[A,A]` і `[B,B]` | weighted impurity 0, приріст дорівнює impurity батька |
| порожній масив | `ValueError` |
| non-finite ознаки | `ValueError` |
| sizes left/right не сумуються до parent | `ValueError` |
| test_size поза (0,1) або NaN | `ValueError` |
| unfitted classifier для importances | `ValueError` |

## 4. Середовище й структура

Створіть і активуйте `.venv-stable` у папці Lab3:

```powershell
py -0p
& "<шлях до стабільного python.exe>" -m venv .venv-stable
.\.venv-stable\Scripts\python.exe -m pip install --upgrade pip
.\.venv-stable\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv-stable\Scripts\python.exe main.py
.\.venv-stable\Scripts\python.exe -m pytest tests/test_implementation.py -v
```

Структура доповнень:

```text
Lab3/
  METHODOLOGY.md
  STUDENT_REPORT_TEMPLATE.md
  TEACHER_PLAN.md
  TEACHER_ANSWERS.md
  docs/
  diagrams/
  student_template.py
  student_implementation.py
  solution.py
  tests/
```

Не копіюйте готовий алгоритм із `solution.py` у студентський файл.

## 5. Stage 1: impurity вузла

Реалізуйте `class_impurity`.

```python
counts = np.unique(targets, return_counts=True)[1]
probabilities = counts / len(targets)
if criterion == "gini":
    return 1.0 - np.sum(probabilities**2)
return -np.sum(probabilities * np.log2(probabilities))
```

Перевірте чистий вузол і нерівномірні частки. Пам'ятайте: entropy логарифмує лише додатні ймовірності.

Контрольний запуск:

```powershell
.\.venv-stable\Scripts\python.exe -m pytest tests/test_template.py -v
```

Поширена помилка: обчислювати Gini як одну різницю й забувати нормувати counts.

## 6. Stage 2: weighted impurity gain

Реалізуйте `split_impurity_gain`.

Weighted impurity:

$$
I_{children}=\frac{n_L}{n}I(L)+\frac{n_R}{n}I(R)
$$

Приріст:

$$
\Delta I=I(parent)-I_{children}
$$

Перевірте приклад `[A,A,B,B]`; чистий поділ має gain рівний impurity батька.

## 7. Stage 3: split і parameters

Реалізуйте `split_data` зі stratify і fixed `random_state`.

Очікуваний Wine split:

- train: 133;
- test: 45;
- train counts: `[44,53,36]`;
- test counts: `[15,18,12]`.

Потім реалізуйте `build_decision_tree` і перевірте:

- criterion — gini/entropy;
- max_depth — positive integer або None;
- min_samples_leaf — positive integer;
- ccp_alpha — finite nonnegative float;
- random_state — integer або None.

## 8. Stage 4: depth experiment

Реалізуйте `compare_tree_depths`. Для кожної depth навчіть окреме дерево на train і обчисліть train/test accuracy.

Потрібні depth:

```text
1, 2, 3, 4, 6, None
```

Не обирайте найкращу depth за test accuracy. Test тут може використовуватися як evidence уже після CV selection або окремого справжнього depth experiment для навчальної ілюстрації — але для фінальної моделі не виводьте параметри з тесту.

## 9. Stage 5: GridSearchCV

Реалізуйте 5-fold або параметризований stratified CV:

- criterion: gini/entropy;
- max_depth: 1,2,3,4,6,None;
- min_samples_leaf: 1,2,4;
- ccp_alpha: 0.0,0.005,0.02;
- scoring: f1_macro.

Сітка дає 108 комбінацій. CV має навчатися на train, а test залишається зовні до фінального refit/predict.

## 10. Stage 6: metrics і feature importances

Реалізуйте `evaluate_classifier` і `top_feature_importances`.

Для feature importances перевірте:

- classifier fitted;
- names і importances мають однакову довжину;
- values finite і nonnegative;
- порядок — за спаданням;
- sum може дорівнювати 1 у моделі з поділами.

Це impurity-based ranking конкретного fitted дерева, не proof of causality.

## 11. Stage 7: Random Forest

Реалізуйте TODO 10–15:

- `build_random_forest` — validation і створення `RandomForestClassifier`;
- `compare_forest_sizes` — 25/50/100 дерев із train/test/OOB метриками;
- `compare_tree_and_forest` — порівняння baseline tree і forest;
- `search_forest_parameters` — GridSearchCV із 48 комбінацій і macro-F1;
- `forest_oob_score` — читання OOB accuracy;
- `top_forest_feature_importances` — усереднений top-5 ranking.

Параметри пошуку:

```text
criterion: gini/entropy
n_estimators: 50/100
max_depth: 2/4/None
min_samples_leaf: 1/2
max_features: sqrt/log2
```

Перевірте bootstrap/OOB pairing:

- `bootstrap=True`, `oob_score=True` — OOB доступний;
- `bootstrap=False`, `oob_score=True` — підняти `ValueError`;
- default/false OOB — explicit error у `forest_oob_score`.

Контрольний результат: forest score не слід переобирати за тестом. OOB може порівнюватися з train/CV, але фінальний test виконується один раз після parameter search.

## 12. Stage 8: visual evidence

Реалізуйте `plot_tree_and_confusion` або запустіть reference demo з `--plot`.

Графік має показувати:

- перші три рівні дерева;
- класовий склад вузлів;
- пороги ознак;
- confusion matrix;
- реальний test або переданий feature space.

```powershell
.\.venv-stable\Scripts\python.exe student_implementation.py --plot
```

## 13. Student tests і звіт

Доповніть `tests/test_student_implementation.py` для:

- impurity;
- split gain;
- stratified split;
- parameter validation;
- depth comparison;
- search and macro-F1;
- classification metrics;
- feature ranking;
- forest builder і forest OOB;
- compare forest sizes і tree vs forest;
- forest GridSearchCV;
- forest plot.
- save/show plot.

Заповніть [STUDENT_REPORT_TEMPLATE.md](STUDENT_REPORT_TEMPLATE.md) і додайте реальний `pytest -v` log.

## 14. Oral defense і звіт

Для усної відповіді:

1. дайте точне визначення поняття;
2. простежте execution у конкретній функції;
3. назвіть train/CV/test evidence;
4. поясніть edge case або помилку;
5. порівняйте альтернативу й trade-off;
6. назвіть обмеження висновку.

Звіт має містити ручний Gini/entropy приклад, depth table, forest n_estimators/OOB table, best tree/forest parameters/CV score, test metrics, confusion matrix, feature ranking і графік.

## 15. Типові помилки й діагностика

| Симптом | Ймовірна причина | Перевірка |
|---|---|---|
| entropy дорівнює NaN | probability нульова потрапляє в log | фільтруйте нульові ймовірності |
| train score завжди 1.0 | необмежена глибина | порівняйте depth та test gap |
| test split має інші counts | втрачено stratify | очікуйте Wine 15/18/12 |
| CV params більше 108 | неправильна сітка або дублі параметра | перевірте 2×6×3×3 |
| feature ranking не змінюється | importances читано до fit | викликайте `.fit(...)` перед ranking |
| plotting падає у headless | не задано Agg/save_path | встановіть Matplotlib backend і save |
| forest OOB дорівнює 1.0 або NaN | bootstrap/OOB налаштовано неправильно або forest не fitted | перевірте bootstrap=True, oob_score=True і `.fit(...)` |
| 48 forest combinations не збіглись | неправильна сітка параметрів | очікуйте 2×2×3×2×2 комбінацій |
| forest importances близькі до 0 | мало дерев або ознаки корельовані | збільште n_estimators і порівняйте multiple splits |

## 16. Final checklist

- [ ] TODO 1–16 реалізовані в `student_implementation.py`;
- [ ] Gini/entropy Gini чистого вузла дорівнює нулю;
- [ ] split sizes сумуються до parent;
- [ ] train/test stratified і відтворювані;
- [ ] test не використовувався для parameter selection;
- [ ] CV score — f1_macro;
- [ ] test metrics наведені для одного фінального refit;
- [ ] feature importances названі без causal claim;
- [ ] графік і матриця помилок збережені реально;
- [ ] forest порівнюється за n_estimators, test і OOB;
- [ ] majority vote, bootstrap і max_features пояснені джерелом коду;
- [ ] forest feature importances описані без causal claim;
- [ ] звіт містить усі RF control answers або посилання на власні відповіді;
- [ ] повний pytest passed або skipped student TODO окремо позначено.

