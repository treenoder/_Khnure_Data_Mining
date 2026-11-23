# Викладацький план лабораторної роботи № 2

> Цей план є пропозиційним для викладача і не подає додаткові вимоги як офіційну політику навчального закладу.

## Мета заняття

Перевірити, чи студент розрізняє кластеризацію без учителя й класифікацію з учителем, чи вміє реалізувати відстані й масштабування та чи не допускає витоку тестових даних у CV/добрік.

## Попередні вимоги

- виконано Lab1 або освоєно Манхеттен/Euclidean/L3 відстані;
- встановлено стабільний Python >3.13 і залежності з `requirements-dev.txt`;
- студент знає pytest, NumPy і мінімальний scikit-learn Pipeline;
- доступні файли `student_template.py`, `solution.py`, тестова фікстура та вбудований Iris.

## Розклад: 120 хвилин

| Час | Дія викладача | Дія студента | Контрольна точка |
|---|---|---|---|
| 0–10 хв | перевірити runtime і структуру | створити `.venv-stable`, встановити requirements | `python --version`, `pytest --collect-only` |
| 10–20 хв | показати baseline main | запустити `main.py` | мають бути K-Means і k-NN у виводі |
| 20–35 хв | пояснити TODO 1 і Minkowski | реалізувати/перевірити першу функцію | `test_template.py` не пропускає TODO 1 |
| 35–55 хв | перевірити scaling і сталу ознаку | реалізувати TODO 2–4 | власний тест scale/KMeans/метрики |
| 55–70 хв | нагадати про train/test і leakage | реалізувати split/Pipeline | стратифікація 120/30 |
| 70–90 хв | пояснити макросереднє і stratified CV | реалізувати TODO 6–7 | CV використовує macro-F1 |
| 90–105 хв | перевірити графіки й report evidence | реалізувати TODO 8 і доповнити звіт | збережений PNG/figure |
| 105–120 хв | oral defense | відповісти на 3–4 random questions | evidence і trade-off |

## Процедура перевірки

```powershell
.\.venv-stable\Scripts\python.exe --version
.\.venv-stable\Scripts\python.exe main.py
.\.venv-stable\Scripts\python.exe -m pytest tests/test_implementation.py -v
.\.venv-stable\Scripts\python.exe -m pytest tests/test_template.py -v
.\.venv-stable\Scripts\python.exe -m pytest -v
```

Критично перевірити повний набір тільки після того, як студент створив `student_implementation.py`; до цього `test_template.py` може пропускати навчальний тест із поясненням причини.

## Контрольні точки

1. `minkowski_distance` перевіряє порядок, форму й non-finite data.
2. `scale_features` не змінює вхідний масив.
3. K-Means навчається лише на ознаках.
4. ARI обчислюється лише після кластеризації.
5. `Pipeline` містить scaler і k-NN в одному об'єкті.
6. GridSearchCV налаштовано на `StratifiedKFold` і `f1_macro`.
7. Тестові метрики зчитуються лише один раз після перебору параметрів.
8. Графік зберігається або показується через реальний Matplotlib runtime.

## Здача студента

- `student_implementation.py`;
- доповнений `tests/test_student_implementation.py`;
- звіт за шаблоном;
- таблиці K-Means і k-NN;
- реальний terminal log `pytest -v`;
- реальні графіки видів, кластерів і меж рішень;
- відповіді на контрольні запитання;
- необов'язковий bonus — тільки окремо від базових 100 балів.

## Критерії

Базова рубрика залишає суму 100 балів і наведена в [README.md](README.md#критерії-оцінювання).

Рекомендований порядок перевірки:

1. спочатку test/implementation і demo;
2. потім структура та edge cases;
3. потім таблиці й метрики;
4. потім власні тестові assertions;
5. останнім — oral defense і report narrative.

## Диагноз і контроль несправностей

- Якщо silhouette однаковий для різних scaling, перевірте окремий простір для метрики.
- Якщо train/test зміщені, перевірте, чи справді scaler fitted всередині CV.
- Якщо ARI відсутній або дорівнює константі, перевірте довжину й permutability labels.
- Якщо студент називає cluster ID видом, попросити пояснити зовнішнє порівняння.
- Якщо студент вибирає параметри за тестом, позначити витік і зменшити pass у відповідній category.

## Аудит пробілів

### Покрито

- функціональні TODO;
- власні тестові assertions;
- KMeans/KNN порівняння;
- 100-бальний rubric;
- student report;
- teacher answer key.

### Критичні прогалини

- reference solution має бути окремим;
- тестові метрики мають бути тільки фінальними;
- teacher answers не віддавати студенту.

### Рекомендований порядок виправлення

1. виконайте baseline reference tests;
2. перевірте TODO і контракти;
3. перевірте звіт і plot;
4. проведіть oral defense.

