# METHODOLOGY: покрокове виконання Lab2

## 1. Мета й очікуваний результат

У лабораторній студенти порівнюють два різні способи роботи з даними:

- `K-Means` групує спостереження без міток видів;
- `k-NN` навчається за відомими мітками й передбачає вид для нової точки.

Фінальний результат — реалізований [student_template.py](student_template.py), власні тестові assertions, повні результати виводу, графік і звіт із evidence.

## 2. Prerequisites

Перед початком:

- Python із стабільним релізом новішим за 3.13;
- NumPy, scikit-learn, Matplotlib і pytest;
- базове розуміння векторів, евклідової відстані та матриць помилок;
- виконана Lab1 або вміння обчислювати норми й відстані вручну.

## 3. Вхідні дані й контракт

Програму завантажує набір `Iris` і бере лише довжину й ширину пелюстки:

```python
iris = load_iris()
features = np.asarray(iris.data[:, 2:4], dtype=np.float64)
labels = iris.target
```

Реалізуйте публічні функції зі [структурою README](README.md#вхідні-дані-та-точний-контракт). Не змінюйте назви параметрів і типи повернення, бо тести імпортують саме ці сигнатури.

Нормальний, граничний і помилковий контракти:

| Ситуація | Очікування |
|---|---|
| Перший і другий вектори мають однакову довжину | повернути скінченний `float` |
| `order` дорівнює 1, 2 або 3 | виконати відповідну формулу |
| порожній або неодновимірний вектор | підняти `ValueError` |
| `NaN`, `inf` або різна довжина | підняти `ValueError` |
| стала ознака | не ділити на нуль; повернути нульовий/стійкий окремий стовпець |
| тестова вибірка в Iris | містити по 10 спостережень кожного виду |
| крос-валідація | кожен fold має бути стратифікованим і навчальний scaler — fitted лише на fold-train |

## 4. Структура проєкту

```text
Lab2/
  main.py
  student_template.py
  student_implementation.py  # створює студент
  solution.py
  tests/
  images/
  diagrams/
  docs/
  METHODOLOGY.md
  STUDENT_REPORT_TEMPLATE.md
  TEACHER_PLAN.md
  TEACHER_ANSWERS.md
```

Не копіюйте реалізацію з `solution.py` у шаблон; це запобігає перевірці власного розуміння.

## 5. Середовище

1. Відкрийте теку `Lab2`.
2. Створіть стабільне віртуальне середовище:

```powershell
py -0p
& "<шлях до стабільного python.exe>" -m venv .venv-stable
.\.venv-stable\Scripts\python.exe -m pip install --upgrade pip
.\.venv-stable\Scripts\python.exe -m pip install -r requirements-dev.txt
```

3. Виберіть `.venv-stable` у VS Code через `Ctrl+Shift+P → Python: Select Interpreter`.

## 6. Stage 1: базова перевірка й перша функція

Скопіюйте шаблон:

```powershell
Copy-Item student_template.py student_implementation.py
.\.venv-stable\Scripts\python.exe -m pytest tests/test_template.py -v
```

У `minkowski_distance` перевірте:

- тип і діапазон `order`;
- розмірність і довжину векторів;
- наявність `NaN`/`inf`;
- степінь усіх абсолютних різниць;
- коректний корінь степені `1 / order`.

Контрольна перевірка: від `(3, -4, 12)` до `(1, -2, 2)` порівняйте L1, L2 і L3 з ручним розрахунком у звіті.

Поширена помилка: використовувати лише `sqrt(sum(...))` замість загальної формули для `p=1` і `p=3`.

## 7. Stage 2: масштабування

Реалізуйте `scale_features`:

- `none` — повернути копію вхідних даних;
- `minmax` — MinMax до `[0, 1]`;
- `standard` — нульове середнє й одиничне стандартне відхилення;
- стала ознака — не спричиняти ділення на нуль.

Очікуваний evidence:

```powershell
.\.venv-stable\Scripts\python.exe -m pytest tests/test_student_implementation.py -k scale_features -v
```

Перш ніж продовжувати, перевірте, чи не змінився оригінальний масив.

## 8. Stage 3: K-Means і внутрішні метрики

Реалізуйте `run_kmeans`, `silhouette_for_clusters` і `adjusted_rand_for_species`.

Для кожного способу масштабування запустіть `n_clusters` у `{2, 3, 4, 5}`.

Запитання до себе:

- чи передали ви мітки в `KMeans.fit_predict`? Слід передати лише ознаки;
- чи silhouette і K-Means працюють в одному й тому самому масштабованому просторі;
- чи номери кластерів означають назви видів? Ні;
- чи ARI впливає на навчання K-Means? Ні — він рахується тільки після fit.

Очікуваний результат у графіку: двовимірна діаграма трьох панелей із справжніми видами, номерами кластерів і межами k-NN.

## 9. Stage 4: стратифікований поділ

Реалізуйте `split_data` з:

- `test_size=0.2`;
- `random_state=7`;
- `stratify=targets`.

Перевірка з Iris має дати 120 навчальних і 30 тестових спостережень, по 40/10 видів у тренувальній/тестовій частині.

Не сортуйте набори вручну і не змішайте train/test перед перевіркою.

## 10. Stage 5: Pipeline і пошук параметрів

У `build_knn_pipeline` назви кроків мають бути:

```text
scaler -> knn
```

У `search_knn_parameters` побудуйте:

- `scaler`: none/minmax/standard;
- `n_neighbors`: 1, 3, 5, 7, 9;
- `p`: 1, 2, 3;
- CV: 5-fold `StratifiedKFold`;
- score: `f1_macro`.

Під час CV кожен train-fold має самостійно навчати scaler. Тестова вибірка не має фігурувати ні в параметричній сітці, ні в scoring.

Можлива перевірка:

```python
assert search.scoring == "f1_macro"
assert isinstance(search.cv, StratifiedKFold)
assert set(search.best_params_) == {
    "scaler",
    "knn__n_neighbors",
    "knn__p",
}
```

## 11. Stage 6: фінальна оцінка й графік

Одноразово виконайте `search.predict(x_test)` і передайте `y_test` у `evaluate_classifier`.

Зберіть:

- accuracy;
- macro-F1;
- confusion matrix;
- precision і recall із `classification_report`;
- найкращі scaler, `k` і `p`;
- зображення трьох панелей.

Не змінюйте параметри після перегляду тестових метрик і не перераховуйте тестову вибірку для повторного підбору.

## 12. Stage 7: власні тести

Доповніть `tests/test_student_implementation.py`:

- `minkowski_distance`;
- `scale_features`;
- `run_kmeans`;
- silhouette і ARI;
- split;
- Pipeline і search;
- metrics;
- збереження графіка.

Очікувані значення беріть із `conftest.py`/незалежних формул, а не з еталону.

## 13. Stage 8: звіт і oral defense

Заповніть [STUDENT_REPORT_TEMPLATE.md](STUDENT_REPORT_TEMPLATE.md). Додайте:

- ручний приклад відстані;
- таблиці K-Means і k-NN;
- test accuracy та macro-F1;
- справжній лог `pytest -v`;
- три графіки;
- пояснення помилок і компромісів;
- власні відповіді на контрольні запитання.

Для усного захисту пояснюйте одну зміну джерела й очікуваний вплив на behavior; називайте evidence, який підтверджує висновок.

## 14. Типові помилки й діагностика

| Симптом | Ймовірна причина | Перевірка |
|---|---|---|
| silhouette не змінюється для none/minmax | порівнюєте мітки замість масштабованих ознак | передайте у score саме повернуті `scaled_features` |
| модель виглядає занадто точною | scaler fitted на всьому наборі до split/CV | перенесіть scaler у Pipeline |
| train/test розміри інші | неправильний `test_size` або пропущена stratify | очікуйте 120/30 на Iris |
| GridSearchCV має 135+ комбінацій замість очікуваної | неправильні назви параметрів | перевірте `scaler`, `knn__n_neighbors`, `knn__p` |
| графік не зберігається | `matplotlib.use("Agg")` не встановлено у headless environment | передайте `save_path` і перевірте розмір файлу |
| K-Means повертає інші номери кластерів | k-means++/локальний мінімум не зафіксовані | передайте `random_state` і `n_init=20` |

## 15. Фінальний checklist

- [ ] `minkowski_distance` і `scale_features` проходять тестові перевірки;
- [ ] усі 8 TODO реалізовані в `student_implementation.py`;
- [ ] `solution.py` не змінювався під час студента;
- [ ] тестова вибірка не використовувалася для scaler або добору;
- [ ] тестові `accuracy` та macro-F1 наведені для одного фінального fit;
- [ ] додано таблицю тестів/метрик і реальний графік;
- [ ] всі relative links із README і methodology існують;
- [ ] звіт містить власні, а не скопійовані відповіді;
- [ ] повний `pytest -v` перевірено після завершення реалізації;
- [ ] [rubric](README.md#критерії-оцінювання) пройдено як 100-бальну перевірку без прихованого бонусу.

