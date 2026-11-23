# Random Forest: bootstrap, ознаки та majority vote

## Навчальна мета

Навчитися пояснювати, як Random Forest об'єднує декілька дерев рішень і чому ensemble може зменшувати дисперсію окремого дерева.

## Ключові терміни

- **base estimator** — дерево, яке навчається одним членом ensemble;
- **bootstrap** — вибірка з навчальних рядків із поверненням;
- **OOB** — out-of-bag рядки, не включені в bootstrap цього дерева;
- **max_features** — число ознак, доступних для split у вузлі;
- **majority vote** — вибір класу з найбільшою кількістю голосів;
- **n_estimators** — кількість дерев в ensemble.

## Bootstrap

При кожному дереві train matrix зразковується з поверненням. У bootstrap-вибірці можуть з'явитися повтори і пропущені рядки.

```text
X_train -> випадкова bootstrap-вибірка -> дерево 1
X_train -> інша bootstrap-вибірка -> дерево 2
X_train -> інша bootstrap-вибірка -> дерево 3
```

При великому наборі приблизно `36.8%` рядків пропускається окремим bootstrap-sample. Ці рядки стають OOB-рядками саме для цього дерева.

## Feature subsampling

У кожному вузлі доступна лише випадкова підмножина ознак:

- `max_features="sqrt"` — квадратний корінь із числа ознак;
- `max_features="log2"` — логарифмічна підмножина;
- `max_features=None` — усі ознаки доступні.

Це зменшує кореляцію дерев і дає відносно слабким ознакам шанс створити поріг.

## Majority vote

Кожне дерево повертає prediction або probabilistic leaf distribution. Random Forest агрегує прогнози:

```text
дерево 1 -> клас 1
дерево 2 -> клас 2
дерево 3 -> клас 1
дерево 4 -> клас 1
модель -> majority class 1
```

У scikit-learn classifier усереднює ймовірності окремих дерев або голосує передбачені класи, а точна aggregation-логіка залежить від API. У лабораторній достатньо пояснити majority/averaged behavior у термінах ensemble.

```mermaid
flowchart LR
    Train["Train data"] --> BS["Bootstrap sample"]
    BS --> T1["Дерево 1"]
    BS --> T2["Дерево 2"]
    BS --> TM["Дерево M"]
    T1 --> Vote["Aggregated vote"]
    T2 --> Vote
    TM --> Vote
    Vote --> Class["Передбачений клас"]
```

## OOB score

Для кожного training-рядка збирають прогнози дерев, які не бачили цей рядок у bootstrap training. OOB accuracy — частка правильних OOB-прогнозів.

```python
forest = build_random_forest(
    n_estimators=100,
    bootstrap=True,
    oob_score=True,
)
forest.fit(x_train, y_train)
oob = forest_oob_score(forest)
```

OOB є внутрішньою оцінкою train, а не замінником test. Він корисний для порівняння ensemble і n_estimators до фінальної тестової перевірки.

## Вправа

1. Порівняйте 25, 50 і 100 дерев.
2. Для кожного forest запишіть train, test і OOB accuracy.
3. Навчіть конфігурації з `sqrt`, `log2` і `None`.
4. Поясніть, чи стабілізується test/OOB score зі збільшенням n_estimators.
5. Порівняйте forest із одиночним Decision Tree.

## Типові помилки

- вимагати OOB для `bootstrap=False`;
- називати OOB score тестовою accuracy;
- вважати перше дерево середньою моделлю ensemble;
- обирати n_estimators за тестовими метриками;
- називати feature_importances feature причинності.

## Trade-offs

| Параметр | Менше значення | Більше значення |
|---|---|---|
| n_estimators | швидше, слабша стабільність | стабільніше, повільніше |
| max_depth | менша складність базового дерева | сильніше переобучення базових дерев |
| min_samples_leaf | дрібніші leaf | сильніше сгладжування |
| max_features | більша decorrelation | схожіші корельовані дерева |

## Структура усної відповіді

Поясніть bootstrap, feature subsampling, majority vote, OOB і один experimental result. Назвіть trade-off параметра та evidence з реального Wine run.
