# Важливість ознак у дереві рішень

## Навчальна мета

Навчитися ранжувати ознаки конкретного fitted дерева і пояснювати межі impurity-based feature importance.

## Ключові терміни

- **feature_importances_** — impurity-based вклад кожної ознаки;
- **top_n** — кількість найбільших значень у ранжуванні;
- **correlated feature** — ознака з частково схожою інформацією;
- **causality** — причинний вплив, який не доводиться ranking.

## Як обчислюється ranking

Після fit scikit-learn повертає масив важливостей для вхідних ознак. Сума показників дорівнює `1`, якщо дерево зробило поділи і model API має очікувану нормалізацію.

```python
ranked = np.argsort(-classifier.feature_importances_, kind="stable")
top = [
    (str(feature_names[index]), float(classifier.feature_importances_[index]))
    for index in ranked[:top_n]
]
```

## Чому це не причинний вплив

Важливість враховує зменшення impurity на окремих навчених порогах:

- корельовані ознаки можуть розділяти роль;
- перестановка ознак може змінити вибір порога;
- нові дані можуть змінити ranking;
- асоціація в training не доводить зміну yield/класу через втручання.

```mermaid
flowchart TD
    Fit["Fitted DecisionTreeClassifier"] --> Split["Поділи по ознаках"]
    Split --> Gain["Weighted impurity decrease"]
    Gain --> Sum["Сума gain по кожній ознаці"]
    Sum --> Normalize["Нормалізація feature_importances_"]
    Normalize --> Rank["Top-n ranking"]
    Rank --> Interpret["Опис конкретної моделі"]
    Interpret --> NotCause["Не є доказом причинності"]
```

## Вправа

1. Навчіть дерево з depth 3 на всіх 13 ознак Wine.
2. Виведіть top 5 feature names і значень.
3. Перенавчіть дерево з іншою random_state або мінімальним leaf.
4. Порівняйте ranking і знайдіть ознаки, які опинилися поруч.
5. Назвіть одне alternative explanation для зміни rank.

## Типові помилки

- назвати найважливішу ознаку причиною виду;
- порівнювати ranking з розміром одиниці ознаки;
- читати importances до fit;
- пропускати перевірку length mismatch;
- робити висновок лише з одного train split.

## Структура усної відповіді

Поясніть, що саме сумується, наведіть fitted example, назвіть correlated feature alternative і сформулюйте безпечний висновок: «для цієї моделі й цього split ознака найчастіше знижує impurity».

