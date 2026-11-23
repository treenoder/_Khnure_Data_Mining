# Крос-валідація та оцінка дерева рішень

## Навчальна мета

Навчитися розділяти навчання, parameter search і фінальну оцінку без витоку test-вибірки.

## Ключові поняття

- **train** — навчання параметрів моделі;
- **validation fold** — перевірка candidate-параметра всередині CV;
- **test** — одноразова фінальна оцінка;
- **stratified fold** — приблизно однакове співвідношення класів;
- **macro-F1** — однаково середнє F1 по кожному класу.

## Чому train accuracy недостатня

Дерево без depth/leaf constraints може добре запам'ятати train дані. Порівняння train/test accuracy показує можливий gap і переобучення.

## GridSearchCV

```python
search = GridSearchCV(
    estimator=DecisionTreeClassifier(random_state=7),
    param_grid=parameter_grid,
    scoring="f1_macro",
    cv=StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=7,
    ),
)
search.fit(x_train, y_train)
```

Тестова вибірка не передається у `fit`, `scoring` або `param_grid`.

```mermaid
flowchart LR
    All["Wine: ознаки і мітки"] --> Split["Stratified train/test split"]
    Split --> Train["Train"]
    Split --> Test["Test: фінальна оцінка"]
    Train --> CV["StratifiedKFold"]
    CV --> Cand["Candidates у GridSearchCV"]
    Cand --> Ref["Refit найкращої моделі на train"]
    Ref --> Predict["Один predict для test"]
    Test --> Predict
    Predict --> Metrics["accuracy, macro-F1, matrix"]
```

## Вправа

Побудуйте table для depth `(1,2,3,4,6,None)`:

- train accuracy;
- test accuracy;
- accuracy gap;
- спостережувані ознаки переобучення.

Потім порівняйте `criterion=gini/entropy`, `min_samples_leaf` і `ccp_alpha` за CV macro-F1.

## Типові помилки

- rerun GridSearch після перегляду test;
- читати test labels під час parameter selection;
- порівнювати train-only score як generalization;
- використовувати macro-F1 для незбалансованого набору неправильно;
- вважати CV score гарантованою точністю production.

## Структура усної відповіді

Назвіть три фази, покажіть, де проходить fit і predict, поясніть stratification і назвіть один конкретний risk для test leakage.

