# k-NN, Pipeline і крос-валідація

## Навчальна мета

Навчитися з'єднати scaler, KNeighborsClassifier і стратифіковану крос-валідацію так, щоб параметри не залежали від test split.

## Ключові поняття

- `n_neighbors` — кількість сусідів;
- `p` — порядок Minkowski distance;
- `scaler` — fold-specific preprocessing;
- stratified CV — збереження пропорцій класів у folds;
- macro-F1 — однакова вага кожного виду в середньому.

## Pipeline

```python
pipeline = Pipeline([
    ("scaler", MinMaxScaler()),
    ("knn", KNeighborsClassifier(
        n_neighbors=5,
        metric="minkowski",
        p=2,
    )),
])
```

У крос-валідації train fold fitted scaler, а validation fold лише transform. Це запобігає використанню статистики validation у тренуванні.

## Grid search

Перебираються:

- `scaler`: none, minmax, standard;
- `n_neighbors`: 1, 3, 5, 7, 9;
- `p`: 1, 2, 3;
- `scoring`: macro-F1;
- `cv`: StratifiedKFold із fixed random_state.

```mermaid
sequenceDiagram
    participant D as Train data
    participant CV as Stratified fold
    participant P as Pipeline
    participant V as Validation fold
    D->>CV: Розділити train/validation
    loop Кожна комбінація параметрів
        CV->>P: Fit scaler і k-NN на fold-train
        P->>V: Transform і predict validation
        V-->>CV: F1 macro для fold
    end
    CV-->>D: Середній CV macro-F1
```

## Вправа: розклад параметрів

Для кожного scaler і кожного `k/p` запишіть 5-fold CV macro-F1. Поясніть, чи найкраще `k` однакове для різних `p`.

## Вправа: перевірка витоку

Порівняйте два кодові варіанти:

```python
# Варіант A: scaler fitted до train/test split
scaled = scaler.fit_transform(all_features)

# Варіант B: scaler всередині Pipeline і GridSearchCV
pipeline = build_knn_pipeline("minmax", n_neighbors=5, order=2)
search = GridSearchCV(pipeline, parameter_grid, ...)
```

Назвіть статистику, що могла мати доступ до тесту у варіанті A, і покажіть відповідну перевірку у варіанті B.

## Типові помилки

- fit scaler до поділу;
- використати test labels під час selection;
- відтворювати test prediction кілька разів;
- вважати macro-F1 середнім з recall/precision вручну;
- брати значення `k` більше за training fold.

## Структура усної відповіді

1. поясніть train/validation/test;
2. назвіть точку fit scaler;
3. поєднайте `p` і `k`;
4. наведіть fitted config;
5. додайте test evidence;
6. назвіть edge case і обмеження.

