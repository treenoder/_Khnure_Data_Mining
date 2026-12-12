"""Власні тести для реалізації лабораторної роботи № 2."""

from __future__ import annotations

import inspect
from math import comb
from typing import Any, Callable, Iterable

import numpy as np
import pytest
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

RELATIVE_TOLERANCE = 1e-7
ABSOLUTE_TOLERANCE = 1e-9
RANDOM_STATE = 7
CLUSTER_COUNTS = (2, 3, 4, 5)
NEIGHBOR_COUNTS = (1, 3, 5, 7, 9)
ORDERS = (1, 2, 3)
SCALINGS = ("none", "minmax", "standard")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def load_student_implementation() -> Any:
    """Завантажує реалізацію студента або пропускає тест до її створення."""
    return pytest.importorskip(
        "student_implementation",
        reason="Створіть student_implementation.py на основі student_template.py.",
    )


def assert_close(actual: Any, expected: Any) -> None:
    """Порівнює результати зі спільними для всіх тестів допусками."""
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=RELATIVE_TOLERANCE,
        atol=ABSOLUTE_TOLERANCE,
    )


def pair_counting_ari(first: Iterable[int], second: Iterable[int]) -> float:
    """Обчислює ARI за таблицею спряженості без scikit-learn."""
    left = np.asarray(list(first))
    right = np.asarray(list(second))
    same_pairs = sum(
        comb(int(np.sum((left == left_value) & (right == right_value))), 2)
        for left_value in np.unique(left)
        for right_value in np.unique(right)
    )
    left_pairs = sum(comb(int(np.sum(left == value)), 2) for value in np.unique(left))
    right_pairs = sum(comb(int(np.sum(right == value)), 2) for value in np.unique(right))
    expected_pairs = left_pairs * right_pairs / comb(len(left), 2)
    maximum_pairs = (left_pairs + right_pairs) / 2.0
    return (same_pairs - expected_pairs) / (maximum_pairs - expected_pairs)


def fold_scaling_statistics(
    fold_train: np.ndarray,
    scaling: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Повертає зсув і масштаб, оцінені лише за навчальною частиною фолду."""
    if scaling == "none":
        return np.zeros(fold_train.shape[1]), np.ones(fold_train.shape[1])
    if scaling == "minmax":
        minima = fold_train.min(axis=0)
        return minima, fold_train.max(axis=0) - minima
    return fold_train.mean(axis=0), fold_train.std(axis=0)


def manual_cv_macro_f1(
    features: np.ndarray,
    labels: np.ndarray,
    scaling: str,
    neighbors: int,
    order: int,
    reference_metrics: Callable[..., dict[str, Any]],
) -> float:
    """Повторює крос-валідацію вручну: scaler навчається лише на fold-train."""
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    classes = tuple(int(value) for value in np.unique(labels))
    scores: list[float] = []
    for train_index, validation_index in folds.split(features, labels):
        shift, scale = fold_scaling_statistics(features[train_index], scaling)
        classifier = KNeighborsClassifier(
            n_neighbors=neighbors,
            metric="minkowski",
            p=order,
        )
        classifier.fit((features[train_index] - shift) / scale, labels[train_index])
        predicted = classifier.predict((features[validation_index] - shift) / scale)
        metrics = reference_metrics(labels[validation_index], predicted, classes)
        scores.append(metrics["macro_f1"])
    return float(np.mean(scores))


def test_minkowski_distance(
    vector_pair,
    minkowski_order: int,
    reference_minkowski_distance,
) -> None:
    """Перевіряє відстань Мінковського за незалежною фікстурою."""
    student = load_student_implementation()
    first, second = vector_pair
    originals = first.copy(), second.copy()
    expected = reference_minkowski_distance(first, second, minkowski_order)

    result = student.minkowski_distance(first, second, minkowski_order)

    assert isinstance(result, float)
    assert result == pytest.approx(expected, rel=1e-12, abs=1e-12)
    # Властивості метрики: симетрія та нульова відстань до самої себе.
    assert student.minkowski_distance(second, first, minkowski_order) == pytest.approx(
        expected
    )
    assert student.minkowski_distance(first, first, minkowski_order) == 0.0
    np.testing.assert_array_equal(first, originals[0])
    np.testing.assert_array_equal(second, originals[1])


def test_minkowski_distance_decreases_with_order(
    vector_pair,
    reference_minkowski_distance,
) -> None:
    """Перевіряє, що для тієї самої пари точок L1 >= L2 >= L3."""
    student = load_student_implementation()
    first, second = vector_pair

    distances = [student.minkowski_distance(first, second, order) for order in ORDERS]

    assert distances == sorted(distances, reverse=True)
    assert_close(
        distances,
        [reference_minkowski_distance(first, second, order) for order in ORDERS],
    )


def test_minkowski_order_changes_nearest_neighbor(
    reference_minkowski_distance,
) -> None:
    """Перевіряє приклад із README: порядок p змінює найближчого сусіда."""
    student = load_student_implementation()
    query = np.asarray([0.0, 0.0])
    neighbors = {"A1": np.asarray([0.0, 3.0]), "B1": np.asarray([2.0, 2.0])}

    for order in ORDERS:
        distances = {
            name: student.minkowski_distance(query, point, order)
            for name, point in neighbors.items()
        }
        expected = {
            name: reference_minkowski_distance(query, point, order)
            for name, point in neighbors.items()
        }
        assert distances == pytest.approx(expected)
        assert min(distances, key=distances.get) == min(expected, key=expected.get)

    # Для p=1 ближча точка A1, для p=2 і p=3 — точка B1.
    assert student.minkowski_distance(query, neighbors["A1"], 1) < (
        student.minkowski_distance(query, neighbors["B1"], 1)
    )
    assert student.minkowski_distance(query, neighbors["A1"], 2) > (
        student.minkowski_distance(query, neighbors["B1"], 2)
    )


def test_minkowski_distance_rejects_invalid_order(
    vector_pair,
    invalid_order: int,
) -> None:
    """Перевіряє відхилення порядків 0, -1 і 4."""
    student = load_student_implementation()
    first, second = vector_pair

    with pytest.raises(ValueError, match="Порядок Мінковського"):
        student.minkowski_distance(first, second, invalid_order)


@pytest.mark.parametrize("order", (True, 2.0, "2", None))
def test_minkowski_distance_rejects_non_integer_order(vector_pair, order: Any) -> None:
    """Перевіряє, що порядок має бути цілим числом, а не схожим значенням."""
    student = load_student_implementation()
    first, second = vector_pair

    with pytest.raises(ValueError, match="Порядок Мінковського"):
        student.minkowski_distance(first, second, order)


@pytest.mark.parametrize(
    ("first", "second", "message"),
    (
        (np.zeros((2, 2)), np.zeros((2, 2)), "одновимірними"),
        (np.asarray([1.0, 2.0]), np.asarray([1.0]), "однакову довжину"),
        (np.asarray([]), np.asarray([]), "непорожніми"),
        (np.asarray([1.0, np.nan]), np.asarray([0.0, 2.0]), "скінченні"),
        (np.asarray([1.0, 2.0]), np.asarray([0.0, -np.inf]), "скінченні"),
    ),
    ids=("matrix", "different-length", "empty", "nan", "inf"),
)
def test_minkowski_distance_rejects_invalid_vectors(
    first: np.ndarray,
    second: np.ndarray,
    message: str,
) -> None:
    """Перевіряє відхилення матриць, порожніх і нескінченних даних."""
    student = load_student_implementation()

    with pytest.raises(ValueError, match=message):
        student.minkowski_distance(first, second, 2)


def test_scale_features(
    features_data: np.ndarray,
    scaling_method: str,
    reference_scale_features,
) -> None:
    """Перевіряє всі способи масштабування та сталу ознаку."""
    student = load_student_implementation()
    original = features_data.copy()
    expected = reference_scale_features(features_data, scaling_method)

    result = student.scale_features(features_data, scaling_method)

    assert result.shape == features_data.shape
    assert_close(result, expected)
    # Функція повертає новий масив і не змінює вхідні дані.
    np.testing.assert_array_equal(features_data, original)
    assert not np.shares_memory(result, features_data)
    # Третя ознака стала: ділення на нуль не має давати NaN чи inf.
    assert np.isfinite(result).all()
    constant_column = result[:, 2]
    if scaling_method == "none":
        assert_close(constant_column, features_data[:, 2])
    else:
        assert_close(constant_column, np.zeros(len(features_data)))
    if scaling_method == "minmax":
        assert_close(result[:, :2].min(axis=0), [0.0, 0.0])
        assert_close(result[:, :2].max(axis=0), [1.0, 1.0])
    if scaling_method == "standard":
        assert_close(result[:, :2].mean(axis=0), [0.0, 0.0])
        assert_close(result[:, :2].std(axis=0), [1.0, 1.0])


def test_scale_features_none_returns_independent_copy(
    features_data: np.ndarray,
) -> None:
    """Перевіряє, що зміна результату не псує вхідну матрицю."""
    student = load_student_implementation()
    original = features_data.copy()

    result = student.scale_features(features_data, "none")
    result[0, 0] = 1234.5

    np.testing.assert_array_equal(features_data, original)


@pytest.mark.parametrize(
    ("data", "method", "message"),
    (
        (np.ones((3, 2)), "robust", "Масштабування"),
        (np.ones(3), "minmax", "двовимірною матрицею"),
        (np.empty((0, 2)), "minmax", "двовимірною матрицею"),
        (np.asarray([[1.0, np.nan], [2.0, 3.0]]), "standard", "скінченні"),
    ),
    ids=("unknown-method", "vector", "empty", "nan"),
)
def test_scale_features_rejects_invalid_input(
    data: np.ndarray,
    method: str,
    message: str,
) -> None:
    """Перевіряє відхилення невідомого методу та некоректної матриці."""
    student = load_student_implementation()

    with pytest.raises(ValueError, match=message):
        student.scale_features(data, method)


def test_run_kmeans(
    iris_petal_features: np.ndarray,
    scaling_method: str,
    reference_scale_features,
) -> None:
    """Перевіряє K-Means без передачі міток видів."""
    student = load_student_implementation()
    original = iris_petal_features.copy()
    expected_scaled = reference_scale_features(iris_petal_features, scaling_method)

    # Сигнатура не містить параметра для міток: навчання відбувається без учителя.
    assert tuple(inspect.signature(student.run_kmeans).parameters) == (
        "data",
        "n_clusters",
        "scaling_method",
        "random_state",
    )

    for cluster_count in CLUSTER_COUNTS:
        scaled, cluster_ids = student.run_kmeans(
            iris_petal_features,
            cluster_count,
            scaling_method=scaling_method,
        )
        repeated_scaled, repeated_ids = student.run_kmeans(
            iris_petal_features,
            cluster_count,
            scaling_method=scaling_method,
        )

        assert_close(scaled, expected_scaled)
        assert cluster_ids.shape == (len(iris_petal_features),)
        assert np.unique(cluster_ids).size == cluster_count
        # Фіксований random_state робить результат відтворюваним.
        np.testing.assert_array_equal(scaled, repeated_scaled)
        np.testing.assert_array_equal(cluster_ids, repeated_ids)

        # Після збіжності кожна точка лежить найближче до центра свого кластера.
        centers = np.vstack(
            [scaled[cluster_ids == cluster].mean(axis=0) for cluster in range(cluster_count)]
        )
        squared_distances = ((scaled[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        own_distances = squared_distances[np.arange(len(scaled)), cluster_ids]
        assert np.all(own_distances <= squared_distances.min(axis=1) + 1e-12)

    np.testing.assert_array_equal(iris_petal_features, original)


def test_run_kmeans_separates_distinct_groups(
    cluster_case: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Перевіряє, що три відокремлені групи відновлюються з точністю до нумерації."""
    student = load_student_implementation()
    data, expected_ids, _ = cluster_case

    _, cluster_ids = student.run_kmeans(data, 3, scaling_method="none")

    assert pair_counting_ari(cluster_ids, expected_ids) == pytest.approx(1.0)


@pytest.mark.parametrize("n_clusters", (1, 0, -2, 9, 2.5, True, "3"))
def test_run_kmeans_rejects_invalid_cluster_count(
    features_data: np.ndarray,
    n_clusters: Any,
) -> None:
    """Перевіряє межі 2 <= K < n_samples і тип кількості кластерів."""
    student = load_student_implementation()

    with pytest.raises(ValueError, match="Кількість кластерів"):
        student.run_kmeans(features_data, n_clusters=n_clusters)


def test_clustering_metrics(
    cluster_case: tuple[np.ndarray, np.ndarray, np.ndarray],
    reference_silhouette,
) -> None:
    """Перевіряє silhouette та ARI окремо від навчання кластерів."""
    student = load_student_implementation()
    data, cluster_ids, species_labels = cluster_case

    silhouette = student.silhouette_for_clusters(data, cluster_ids)

    assert isinstance(silhouette, float)
    assert -1.0 <= silhouette <= 1.0
    assert silhouette == pytest.approx(
        reference_silhouette(data, cluster_ids),
        rel=1e-8,
        abs=1e-9,
    )
    # Гірше розбиття тих самих точок має меншу оцінку.
    mixed_ids = np.asarray([0, 1, 2, 0, 1, 2])
    mixed_silhouette = student.silhouette_for_clusters(data, mixed_ids)
    assert mixed_silhouette == pytest.approx(reference_silhouette(data, mixed_ids))
    assert mixed_silhouette < silhouette

    ari = student.adjusted_rand_for_species(cluster_ids, species_labels)
    assert isinstance(ari, float)
    assert ari == pytest.approx(1.0)
    # Перестановка номерів кластерів не змінює розбиття, а отже й ARI.
    permuted_ids = np.asarray([2, 2, 0, 0, 1, 1])
    assert student.adjusted_rand_for_species(
        permuted_ids,
        species_labels,
    ) == pytest.approx(1.0)
    # Для розбиття, не узгодженого з видами, значення береться з формули пар.
    assert student.adjusted_rand_for_species(
        mixed_ids,
        species_labels,
    ) == pytest.approx(pair_counting_ari(mixed_ids, species_labels))
    assert student.adjusted_rand_for_species(mixed_ids, species_labels) < 0.0


def test_clustering_metrics_use_kmeans_feature_space(
    iris_petal_features: np.ndarray,
    iris_dataset,
    scaling_method: str,
    reference_silhouette,
) -> None:
    """Перевіряє метрики на Iris у тому просторі, де навчався K-Means."""
    student = load_student_implementation()

    scaled, cluster_ids = student.run_kmeans(
        iris_petal_features,
        3,
        scaling_method=scaling_method,
    )

    assert student.silhouette_for_clusters(scaled, cluster_ids) == pytest.approx(
        reference_silhouette(scaled, cluster_ids),
        rel=1e-8,
        abs=1e-9,
    )
    assert student.adjusted_rand_for_species(
        cluster_ids,
        iris_dataset.target,
    ) == pytest.approx(pair_counting_ari(cluster_ids, iris_dataset.target))


def test_silhouette_depends_on_feature_scale(
    cluster_case: tuple[np.ndarray, np.ndarray, np.ndarray],
    reference_silhouette,
) -> None:
    """Перевіряє, що зміна одиниць однієї ознаки змінює silhouette."""
    student = load_student_implementation()
    data, cluster_ids, _ = cluster_case
    stretched = data * np.asarray([100.0, 1.0])

    stretched_silhouette = student.silhouette_for_clusters(stretched, cluster_ids)

    assert stretched_silhouette == pytest.approx(
        reference_silhouette(stretched, cluster_ids)
    )
    assert stretched_silhouette != pytest.approx(
        student.silhouette_for_clusters(data, cluster_ids)
    )


def test_clustering_metrics_reject_invalid_input(
    cluster_case: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Перевіряє межі кількості кластерів і узгодженість довжин."""
    student = load_student_implementation()
    data, cluster_ids, species_labels = cluster_case

    for invalid_ids in (np.zeros(6, dtype=int), np.arange(6)):
        with pytest.raises(ValueError, match="Silhouette"):
            student.silhouette_for_clusters(data, invalid_ids)
    with pytest.raises(ValueError, match="збігатися"):
        student.silhouette_for_clusters(data[:-1], cluster_ids)
    with pytest.raises(ValueError, match="збігатися"):
        student.adjusted_rand_for_species(cluster_ids, species_labels[:-1])
    with pytest.raises(ValueError, match="одновимірним"):
        student.adjusted_rand_for_species(cluster_ids.reshape(2, 3), species_labels)


def test_split_data(
    iris_petal_features: np.ndarray,
    iris_dataset,
) -> None:
    """Перевіряє розмір, відтворюваність і стратифікацію поділу."""
    student = load_student_implementation()
    labels = iris_dataset.target

    x_train, x_test, y_train, y_test = student.split_data(iris_petal_features, labels)
    repeated = student.split_data(iris_petal_features, labels)

    assert x_train.shape == (120, 2)
    assert x_test.shape == (30, 2)
    assert y_train.shape == (120,)
    assert y_test.shape == (30,)
    # Стратифікація: по 40 і 10 спостережень кожного виду.
    np.testing.assert_array_equal(np.bincount(y_train), [40, 40, 40])
    np.testing.assert_array_equal(np.bincount(y_test), [10, 10, 10])
    for first, second in zip((x_train, x_test, y_train, y_test), repeated):
        np.testing.assert_array_equal(first, second)

    # Номери рядків замість ознак показують, що жоден рядок не загублено
    # і що мітки залишилися біля своїх спостережень.
    row_numbers = np.arange(len(labels), dtype=np.float64).reshape(-1, 1)
    train_rows, test_rows, train_labels, test_labels = student.split_data(
        row_numbers,
        labels,
    )
    train_index = train_rows.ravel().astype(int)
    test_index = test_rows.ravel().astype(int)
    np.testing.assert_array_equal(
        np.sort(np.concatenate([train_index, test_index])),
        np.arange(len(labels)),
    )
    np.testing.assert_array_equal(labels[train_index], train_labels)
    np.testing.assert_array_equal(labels[test_index], test_labels)
    np.testing.assert_array_equal(iris_petal_features[train_index], x_train)
    np.testing.assert_array_equal(iris_petal_features[test_index], x_test)

    # Інший random_state дає інший поділ, а інша частка — інші розміри.
    other_rows = student.split_data(row_numbers, labels, random_state=8)[1]
    assert set(other_rows.ravel()) != set(test_rows.ravel())
    assert len(student.split_data(row_numbers, labels, test_size=0.4)[1]) == 60


@pytest.mark.parametrize("test_size", (0.0, 1.0, 1.5, -0.2, "0.2"))
def test_split_data_rejects_invalid_test_size(
    iris_petal_features: np.ndarray,
    iris_dataset,
    test_size: Any,
) -> None:
    """Перевіряє, що частка тесту лежить строго між 0 та 1."""
    student = load_student_implementation()

    with pytest.raises(ValueError, match="test_size"):
        student.split_data(iris_petal_features, iris_dataset.target, test_size=test_size)


def test_split_data_rejects_mismatched_labels(
    iris_petal_features: np.ndarray,
) -> None:
    """Перевіряє відхилення міток іншої довжини."""
    student = load_student_implementation()

    with pytest.raises(ValueError, match="збігатися"):
        student.split_data(iris_petal_features, np.asarray([0, 1]))


def test_build_knn_pipeline(
    scaling_method: str,
    minkowski_order: int,
) -> None:
    """Перевіряє кроки Pipeline і параметри класифікатора."""
    student = load_student_implementation()
    scaler_types = {"minmax": MinMaxScaler, "standard": StandardScaler}

    for neighbors in NEIGHBOR_COUNTS:
        pipeline = student.build_knn_pipeline(
            scaling_method=scaling_method,
            n_neighbors=neighbors,
            order=minkowski_order,
        )

        assert isinstance(pipeline, Pipeline)
        assert [name for name, _ in pipeline.steps] == ["scaler", "knn"]
        scaler = pipeline.named_steps["scaler"]
        if scaling_method == "none":
            assert scaler == "passthrough"
        else:
            assert isinstance(scaler, scaler_types[scaling_method])
        classifier = pipeline.named_steps["knn"]
        assert isinstance(classifier, KNeighborsClassifier)
        assert classifier.n_neighbors == neighbors
        assert classifier.metric == "minkowski"
        assert classifier.p == minkowski_order
        assert classifier.weights == "uniform"


def test_knn_pipeline_fits_scaler_on_training_data_only(
    iris_petal_features: np.ndarray,
    iris_dataset,
) -> None:
    """Перевіряє, що статистики scaler беруться з переданих у fit даних."""
    student = load_student_implementation()
    x_train, x_test, y_train, _ = student.split_data(
        iris_petal_features,
        iris_dataset.target,
    )

    minmax = student.build_knn_pipeline("minmax", 5, 2).fit(x_train, y_train)
    standard = student.build_knn_pipeline("standard", 5, 2).fit(x_train, y_train)

    assert_close(minmax.named_steps["scaler"].data_min_, x_train.min(axis=0))
    assert_close(minmax.named_steps["scaler"].data_max_, x_train.max(axis=0))
    assert_close(standard.named_steps["scaler"].mean_, x_train.mean(axis=0))
    assert_close(standard.named_steps["scaler"].scale_, x_train.std(axis=0))
    assert minmax.named_steps["knn"].n_samples_fit_ == len(x_train)
    # Прогноз для тесту лише перетворює його вже навченим scaler.
    assert minmax.predict(x_test).shape == (len(x_test),)
    assert_close(minmax.named_steps["scaler"].data_max_, x_train.max(axis=0))


def test_knn_pipeline_and_search(
    iris_petal_features: np.ndarray,
    iris_dataset,
    reference_classification_metrics,
) -> None:
    """Перевіряє Pipeline та добір параметрів через CV macro-F1."""
    student = load_student_implementation()
    x_train, x_test, y_train, _ = student.split_data(
        iris_petal_features,
        iris_dataset.target,
    )
    training_copy = x_train.copy()

    search = student.search_knn_parameters(x_train, y_train)

    assert isinstance(search, GridSearchCV)
    assert search.scoring == "f1_macro"
    assert isinstance(search.cv, StratifiedKFold)
    assert search.cv.shuffle is True
    assert search.cv.random_state == RANDOM_STATE
    assert search.n_splits_ == 5
    np.testing.assert_array_equal(x_train, training_copy)

    # Сітка: 3 способи масштабування x 5 значень k x 3 порядки p.
    expected_count = len(SCALINGS) * len(NEIGHBOR_COUNTS) * len(ORDERS)
    assert len(search.cv_results_["params"]) == expected_count
    assert set(search.best_params_) == {"scaler", "knn__n_neighbors", "knn__p"}
    assert search.best_params_["knn__n_neighbors"] in NEIGHBOR_COUNTS
    assert search.best_params_["knn__p"] in ORDERS

    scores = student.cross_validation_scores(search)
    assert set(scores) == {
        (scaling, neighbors, order)
        for scaling in SCALINGS
        for neighbors in NEIGHBOR_COUNTS
        for order in ORDERS
    }
    assert all(0.0 <= score <= 1.0 for score in scores.values())
    assert search.best_score_ == pytest.approx(max(scores.values()))

    # Обрана модель перенавчена на всій навчальній частині й не бачила тесту.
    best = search.best_estimator_
    assert isinstance(best, Pipeline)
    assert best.named_steps["knn"].n_samples_fit_ == len(x_train)
    best_key = (
        student._scaling_name(best),
        search.best_params_["knn__n_neighbors"],
        search.best_params_["knn__p"],
    )
    assert scores[best_key] == pytest.approx(search.best_score_)
    assert search.predict(x_test).shape == (len(x_test),)

    # Незалежне повторення CV: scaler оцінюється лише за навчальною частиною фолду.
    checked = {best_key, ("none", 5, 1), ("minmax", 3, 2), ("standard", 9, 3)}
    for scaling, neighbors, order in checked:
        assert scores[(scaling, neighbors, order)] == pytest.approx(
            manual_cv_macro_f1(
                x_train,
                y_train,
                scaling,
                neighbors,
                order,
                reference_classification_metrics,
            )
        )


def test_search_knn_parameters_respects_cv_splits(
    iris_petal_features: np.ndarray,
    iris_dataset,
) -> None:
    """Перевіряє, що кількість фолдів і random_state передаються у StratifiedKFold."""
    student = load_student_implementation()
    x_train, _, y_train, _ = student.split_data(
        iris_petal_features,
        iris_dataset.target,
    )

    search = student.search_knn_parameters(x_train, y_train, cv_splits=3, random_state=11)

    assert search.n_splits_ == 3
    assert search.cv.random_state == 11
    assert len(search.cv_results_["params"]) == 45


def test_knn_pipeline_and_search_reject_invalid_parameters(
    cluster_case: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Перевіряє валідацію параметрів Pipeline і пошуку."""
    student = load_student_implementation()
    data, _, labels = cluster_case

    for neighbors in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match="сусідів"):
            student.build_knn_pipeline(n_neighbors=neighbors)
    for order in (0, 4, 2.0):
        with pytest.raises(ValueError, match="Порядок Мінковського"):
            student.build_knn_pipeline(order=order)
    with pytest.raises(ValueError, match="Масштабування"):
        student.build_knn_pipeline(scaling_method="robust")

    # У кожному класі лише два спостереження: три фолди побудувати неможливо.
    with pytest.raises(ValueError, match="щонайменше"):
        student.search_knn_parameters(data, labels, cv_splits=3)
    for cv_splits in (1, 2.0, True):
        with pytest.raises(ValueError, match="cv_splits"):
            student.search_knn_parameters(data, labels, cv_splits=cv_splits)
    with pytest.raises(ValueError, match="збігатися"):
        student.search_knn_parameters(data, labels[:-1])


@pytest.mark.parametrize(
    ("true_labels", "predicted_labels", "classes"),
    (
        ([0, 0, 1, 1, 2, 2], [0, 0, 1, 1, 2, 2], (0, 1, 2)),
        ([0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 2, 0], (0, 1, 2)),
        ([0, 0, 1, 1, 2, 2], [0, 0, 1, 1, 1, 1], (0, 1, 2)),
        ([0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 2, 0], (2, 0, 1)),
        ([0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0], (0, 1)),
    ),
    ids=("perfect", "two-errors", "class-never-predicted", "reordered", "imbalanced"),
)
def test_evaluate_classifier(
    reference_classification_metrics,
    true_labels: list[int],
    predicted_labels: list[int],
    classes: tuple[int, ...],
) -> None:
    """Перевіряє accuracy, macro-F1 і матрицю помилок."""
    student = load_student_implementation()
    actual = np.asarray(true_labels)
    predicted = np.asarray(predicted_labels)
    expected = reference_classification_metrics(actual, predicted, classes)

    metrics = student.evaluate_classifier(actual, predicted, class_labels=classes)

    assert set(metrics) == {"accuracy", "macro_f1", "confusion_matrix"}
    assert isinstance(metrics["accuracy"], float)
    assert isinstance(metrics["macro_f1"], float)
    assert metrics["accuracy"] == pytest.approx(expected["accuracy"])
    assert metrics["macro_f1"] == pytest.approx(expected["macro_f1"])
    matrix = metrics["confusion_matrix"]
    np.testing.assert_array_equal(matrix, expected["confusion_matrix"])
    # Рядки — справжні класи: сума рядка дорівнює кількості об'єктів класу.
    assert matrix.shape == (len(classes), len(classes))
    np.testing.assert_array_equal(
        matrix.sum(axis=1),
        [int(np.sum(actual == value)) for value in classes],
    )
    assert np.trace(matrix) == int(np.sum(actual == predicted))


def test_evaluate_classifier_distinguishes_accuracy_from_macro_f1(
    reference_classification_metrics,
) -> None:
    """Перевіряє, що за незбалансованих класів macro-F1 нижчий за accuracy."""
    student = load_student_implementation()
    actual = np.asarray([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])
    predicted = np.zeros(10, dtype=int)

    metrics = student.evaluate_classifier(actual, predicted, class_labels=(0, 1))
    expected = reference_classification_metrics(actual, predicted, (0, 1))

    assert metrics["accuracy"] == pytest.approx(expected["accuracy"])
    assert metrics["macro_f1"] == pytest.approx(expected["macro_f1"])
    assert metrics["macro_f1"] < metrics["accuracy"]


def test_evaluate_classifier_infers_classes_when_not_given(
    reference_classification_metrics,
) -> None:
    """Перевіряє роботу без явного списку класів."""
    student = load_student_implementation()
    actual = np.asarray([0, 1, 2, 2, 1, 0])
    predicted = np.asarray([0, 2, 2, 2, 1, 0])

    metrics = student.evaluate_classifier(actual, predicted)
    expected = reference_classification_metrics(actual, predicted, (0, 1, 2))

    assert metrics["accuracy"] == pytest.approx(expected["accuracy"])
    assert metrics["macro_f1"] == pytest.approx(expected["macro_f1"])
    np.testing.assert_array_equal(
        metrics["confusion_matrix"],
        expected["confusion_matrix"],
    )


def test_evaluate_classifier_rejects_invalid_input() -> None:
    """Перевіряє відхилення міток різної довжини та повторів у списку класів."""
    student = load_student_implementation()

    with pytest.raises(ValueError, match="однакову довжину"):
        student.evaluate_classifier(np.asarray([0, 1, 2]), np.asarray([0, 1]))
    with pytest.raises(ValueError, match="повторів"):
        student.evaluate_classifier(
            np.asarray([0, 1, 1]),
            np.asarray([0, 1, 0]),
            class_labels=(0, 1, 1),
        )
    with pytest.raises(ValueError, match="непорожнім"):
        student.evaluate_classifier(np.asarray([]), np.asarray([]))


def test_plot_comparison(
    iris_petal_features: np.ndarray,
    iris_dataset,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Перевіряє збереження графіків для двох ознак."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    student = load_student_implementation()
    _, cluster_ids = student.run_kmeans(iris_petal_features, 3, scaling_method="minmax")
    fitted_knn = student.build_knn_pipeline("minmax", 5, 2)
    fitted_knn.fit(iris_petal_features, iris_dataset.target)
    output_path = tmp_path / "comparison.png"

    saved_figures: list[Figure] = []
    original_savefig = Figure.savefig

    def recording_savefig(figure: Figure, *args: Any, **kwargs: Any) -> None:
        saved_figures.append(figure)
        original_savefig(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", recording_savefig)
    open_figures = plt.get_fignums()

    result = student.plot_comparison(
        iris_petal_features,
        iris_dataset.target,
        iris_dataset.target_names,
        cluster_ids,
        fitted_knn,
        save_path=output_path,
    )

    assert result is None
    assert output_path.is_file()
    assert output_path.read_bytes().startswith(PNG_SIGNATURE)
    assert output_path.stat().st_size > 10_000
    # Після збереження фігура закривається й не накопичується в пам'яті.
    assert plt.get_fignums() == open_figures

    assert len(saved_figures) == 1
    species_axis, cluster_axis, boundary_axis = saved_figures[0].axes
    species_names = [str(name) for name in iris_dataset.target_names]

    def legend_labels(axis: Any) -> list[str]:
        return [text.get_text() for text in axis.get_legend().get_texts()]

    assert legend_labels(species_axis) == species_names
    # Кластери підписано номерами, а не назвами видів.
    assert legend_labels(cluster_axis) == [
        f"кластер {cluster}" for cluster in np.unique(cluster_ids)
    ]
    assert not set(legend_labels(cluster_axis)) & set(species_names)
    assert legend_labels(boundary_axis) == species_names
    assert "k=5" in boundary_axis.get_title()
    assert "p=2" in boundary_axis.get_title()
    # На третій панелі, крім точок, є зафарбовані області рішень.
    assert len(boundary_axis.collections) > len(species_axis.collections)
    for axis in (species_axis, cluster_axis, boundary_axis):
        assert "пелюстки" in axis.get_xlabel()
        assert "пелюстки" in axis.get_ylabel()


def test_plot_comparison_rejects_invalid_input(
    iris_petal_features: np.ndarray,
    iris_dataset,
    tmp_path,
) -> None:
    """Перевіряє відхилення трьох ознак і неузгоджених довжин."""
    student = load_student_implementation()
    labels = iris_dataset.target
    names = iris_dataset.target_names
    fitted_knn = student.build_knn_pipeline("none", 5, 2)
    fitted_knn.fit(iris_petal_features, labels)
    output_path = tmp_path / "invalid.png"

    with pytest.raises(ValueError, match="дві ознаки"):
        student.plot_comparison(
            np.column_stack([iris_petal_features, iris_petal_features[:, 0]]),
            labels,
            names,
            labels,
            fitted_knn,
            save_path=output_path,
        )
    with pytest.raises(ValueError, match="однакову довжину"):
        student.plot_comparison(
            iris_petal_features,
            labels,
            names,
            labels[:-1],
            fitted_knn,
            save_path=output_path,
        )
    with pytest.raises(ValueError, match="target_names"):
        student.plot_comparison(
            iris_petal_features,
            labels,
            names[:2],
            labels,
            fitted_knn,
            save_path=output_path,
        )
    assert not output_path.exists()


def test_main_reports_both_learning_approaches(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Перевіряє, що програма виводить обидві таблиці й фінальні метрики."""
    student = load_student_implementation()

    student.main()
    output = capsys.readouterr().out

    for scaling in SCALINGS:
        # 4 рядки таблиці K-Means і 5 рядків таблиці k-NN на кожне масштабування.
        assert output.count(f"\n{scaling:13} | ") == len(CLUSTER_COUNTS) + len(
            NEIGHBOR_COUNTS
        )
    for fragment in (
        "K-Means",
        "Silhouette",
        "ARI",
        "CV macro-F1",
        "Найкращий CV macro-F1",
        "Тестова accuracy",
        "Тестовий macro-F1",
        "Матриця помилок",
    ):
        assert fragment in output
