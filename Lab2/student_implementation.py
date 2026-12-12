"""Лабораторна робота № 2: K-Means та k-NN на ознаках пелюсток Iris."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    classification_report,
    confusion_matrix,
    f1_score,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

MINKOWSKI_ORDERS = (1, 2, 3)
SCALING_METHODS = ("none", "minmax", "standard")
KMEANS_CLUSTER_COUNTS = (2, 3, 4, 5)
KNN_NEIGHBORS = (1, 3, 5, 7, 9)
KMEANS_RESTARTS = 20
RANDOM_STATE = 7

SPECIES_COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c")
SPECIES_MARKERS = ("o", "s", "^")
CLUSTER_COLORS = ("#9467bd", "#8c564b", "#17becf", "#e377c2", "#7f7f7f")
GRID_STEPS = 400
PLOT_DPI = 160

ScalingMethod = Literal["none", "minmax", "standard"]


def _validate_order(order: int) -> None:
    if (
        isinstance(order, bool)
        or not isinstance(order, (int, np.integer))
        or int(order) not in MINKOWSKI_ORDERS
    ):
        raise ValueError("Порядок Мінковського має дорівнювати 1, 2 або 3.")


def _as_features(data: np.ndarray, name: str = "Ознаки") -> np.ndarray:
    values = np.asarray(data, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError(f"{name} мають бути непорожньою двовимірною матрицею.")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} мають містити лише скінченні значення.")
    return values


def _as_labels(labels: np.ndarray, name: str = "Мітки") -> np.ndarray:
    values = np.asarray(labels)
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"{name} мають бути непорожнім одновимірним масивом.")
    return values


def _make_scaler(method: ScalingMethod) -> str | MinMaxScaler | StandardScaler:
    if method == "none":
        return "passthrough"
    if method == "minmax":
        return MinMaxScaler()
    if method == "standard":
        return StandardScaler()
    raise ValueError("Масштабування має бути 'none', 'minmax' або 'standard'.")


def minkowski_distance(
    first: np.ndarray,
    second: np.ndarray,
    order: int,
) -> float:
    """Обчислює відстань Мінковського між двома векторами."""
    _validate_order(order)
    left = np.asarray(first, dtype=np.float64)
    right = np.asarray(second, dtype=np.float64)
    if left.ndim != 1 or right.ndim != 1:
        raise ValueError("Обидва аргументи мають бути одновимірними векторами.")
    if left.size == 0 or left.shape != right.shape:
        raise ValueError("Вектори мають бути непорожніми та мати однакову довжину.")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Вектори мають містити лише скінченні значення.")

    # Сума модулів різниць координат у степені p, з якої добувається корінь степеня p.
    powered_sum = np.sum(np.abs(left - right) ** int(order))
    return float(powered_sum ** (1.0 / int(order)))


def scale_features(data: np.ndarray, method: ScalingMethod) -> np.ndarray:
    """Масштабує ознаки або повертає їхню копію без масштабування."""
    values = _as_features(data)
    scaler = _make_scaler(method)
    if scaler == "passthrough":
        return values.copy()

    # fit_transform створює новий масив; стала ознака переходить у нульовий стовпець.
    return np.asarray(scaler.fit_transform(values), dtype=np.float64)


def run_kmeans(
    data: np.ndarray,
    n_clusters: int,
    scaling_method: ScalingMethod = "minmax",
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Повертає масштабовані ознаки та кластери без використання міток видів."""
    values = _as_features(data)
    if (
        isinstance(n_clusters, bool)
        or not isinstance(n_clusters, (int, np.integer))
        or not 2 <= int(n_clusters) < len(values)
    ):
        raise ValueError("Кількість кластерів має бути від 2 до числа спостережень - 1.")

    # K-Means отримує лише масштабовані ознаки: мітки видів сюди не передаються.
    scaled = scale_features(values, scaling_method)
    model = KMeans(
        n_clusters=int(n_clusters),
        n_init=KMEANS_RESTARTS,
        random_state=random_state,
    )
    cluster_ids = model.fit_predict(scaled)
    return scaled, cluster_ids


def silhouette_for_clusters(
    scaled_features: np.ndarray,
    cluster_ids: np.ndarray,
) -> float:
    """Обчислює silhouette score для кластерів."""
    values = _as_features(scaled_features, "Масштабовані ознаки")
    clusters = _as_labels(cluster_ids, "Номери кластерів")
    if len(values) != len(clusters):
        raise ValueError("Кількість ознак має збігатися з кількістю номерів кластерів.")
    distinct_clusters = np.unique(clusters).size
    if distinct_clusters < 2 or distinct_clusters >= len(clusters):
        raise ValueError("Silhouette вимагає від 2 до n_samples - 1 кластерів.")

    # Евклідова метрика відповідає геометрії, у якій K-Means шукав центри.
    return float(silhouette_score(values, clusters, metric="euclidean"))


def adjusted_rand_for_species(
    cluster_ids: np.ndarray,
    species_labels: np.ndarray,
) -> float:
    """Порівнює кластери з мітками видів лише після кластеризації."""
    clusters = _as_labels(cluster_ids, "Номери кластерів")
    labels = _as_labels(species_labels, "Мітки видів")
    if len(clusters) != len(labels):
        raise ValueError("Кількість кластерів має збігатися з кількістю міток видів.")

    # ARI порівнює розбиття, тому не залежить від нумерації кластерів.
    return float(adjusted_rand_score(labels, clusters))


def split_data(
    data: np.ndarray,
    labels: np.ndarray,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Створює відтворюваний стратифікований поділ даних."""
    values = _as_features(data)
    targets = _as_labels(labels)
    if len(values) != len(targets):
        raise ValueError("Кількість ознак має збігатися з кількістю міток.")
    if not isinstance(test_size, (int, float)) or not 0.0 < test_size < 1.0:
        raise ValueError("test_size має бути числом між 0 та 1.")

    # stratify зберігає частки класів у навчальній і тестовій частинах.
    x_train, x_test, y_train, y_test = train_test_split(
        values,
        targets,
        test_size=test_size,
        random_state=random_state,
        stratify=targets,
    )
    return x_train, x_test, y_train, y_test


def build_knn_pipeline(
    scaling_method: ScalingMethod = "minmax",
    n_neighbors: int = 5,
    order: int = 2,
) -> Pipeline:
    """Створює Pipeline для k-NN з масштабуванням усередині конвеєра."""
    if (
        isinstance(n_neighbors, bool)
        or not isinstance(n_neighbors, (int, np.integer))
        or int(n_neighbors) < 1
    ):
        raise ValueError("Кількість сусідів має бути додатним цілим числом.")
    _validate_order(order)

    # Масштабувальник усередині конвеєра навчається лише на тих даних, що й k-NN.
    return Pipeline(
        [
            ("scaler", _make_scaler(scaling_method)),
            (
                "knn",
                KNeighborsClassifier(
                    n_neighbors=int(n_neighbors),
                    metric="minkowski",
                    p=int(order),
                ),
            ),
        ]
    )


def search_knn_parameters(
    training_features: np.ndarray,
    training_labels: np.ndarray,
    cv_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> GridSearchCV:
    """Добирає масштабування, число сусідів і p за CV macro-F1."""
    values = _as_features(training_features, "Навчальні ознаки")
    targets = _as_labels(training_labels, "Навчальні мітки")
    if len(values) != len(targets):
        raise ValueError("Кількість навчальних ознак має збігатися з мітками.")
    if (
        isinstance(cv_splits, bool)
        or not isinstance(cv_splits, int)
        or cv_splits < 2
    ):
        raise ValueError("cv_splits має бути цілим числом не меншим за 2.")
    class_counts = np.unique(targets, return_counts=True)[1]
    if class_counts.min() < cv_splits:
        raise ValueError("Кожен клас має містити щонайменше cv_splits спостережень.")

    # 3 способи масштабування x 5 значень k x 3 порядки p = 45 комбінацій.
    parameter_grid = {
        "scaler": [_make_scaler(method) for method in SCALING_METHODS],
        "knn__n_neighbors": list(KNN_NEIGHBORS),
        "knn__p": list(MINKOWSKI_ORDERS),
    }
    folds = StratifiedKFold(
        n_splits=cv_splits,
        shuffle=True,
        random_state=random_state,
    )
    search = GridSearchCV(
        estimator=build_knn_pipeline(),
        param_grid=parameter_grid,
        scoring="f1_macro",
        cv=folds,
        refit=True,
    )
    # Усередині кожного фолду Pipeline заново навчає scaler на його навчальній частині.
    search.fit(values, targets)
    return search


def evaluate_classifier(
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    class_labels: np.ndarray | tuple[int, ...] | None = None,
) -> dict[str, float | np.ndarray]:
    """Обчислює accuracy, macro-F1 і матрицю помилок."""
    actual = _as_labels(true_labels, "Справжні мітки")
    predicted = _as_labels(predicted_labels, "Передбачені мітки")
    if actual.shape != predicted.shape:
        raise ValueError("Справжні й передбачені мітки мають мати однакову довжину.")

    ordered_labels = None
    if class_labels is not None:
        ordered_labels = _as_labels(np.asarray(class_labels), "Список класів")
        if np.unique(ordered_labels).size != len(ordered_labels):
            raise ValueError("Список класів не має містити повторів.")

    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(
            f1_score(
                actual,
                predicted,
                labels=ordered_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "confusion_matrix": confusion_matrix(
            actual,
            predicted,
            labels=ordered_labels,
        ),
    }


def _label_axes(axis, title: str) -> None:
    axis.set_title(title)
    axis.set_xlabel("Довжина пелюстки, см")
    axis.set_ylabel("Ширина пелюстки, см")
    axis.grid(True, linewidth=0.4, alpha=0.5)


def draw_species(
    axis,
    features: np.ndarray,
    species_labels: np.ndarray,
    target_names: np.ndarray,
) -> None:
    """Малює спостереження, позначені справжніми видами."""
    for index, name in enumerate(target_names):
        mask = species_labels == index
        axis.scatter(
            features[mask, 0],
            features[mask, 1],
            color=SPECIES_COLORS[index % len(SPECIES_COLORS)],
            marker=SPECIES_MARKERS[index % len(SPECIES_MARKERS)],
            edgecolor="white",
            linewidth=0.5,
            s=42,
            label=str(name),
        )
    _label_axes(axis, "Справжні види Iris")
    axis.legend(title="Вид", loc="upper left")


def draw_clusters(
    axis,
    features: np.ndarray,
    cluster_ids: np.ndarray,
) -> None:
    """Малює кластери K-Means і підписує їх номерами, а не назвами видів."""
    for position, cluster in enumerate(np.unique(cluster_ids)):
        mask = cluster_ids == cluster
        color = CLUSTER_COLORS[position % len(CLUSTER_COLORS)]
        axis.scatter(
            features[mask, 0],
            features[mask, 1],
            color=color,
            edgecolor="white",
            linewidth=0.5,
            s=42,
            label=f"кластер {cluster}",
        )
        # Центр кластера у вихідних одиницях: середнє його точок.
        center = features[mask].mean(axis=0)
        axis.scatter(
            center[0],
            center[1],
            color=color,
            marker="X",
            edgecolor="black",
            linewidth=1.0,
            s=170,
        )
    _label_axes(axis, "Кластери K-Means (мітки видів не використано)")
    axis.legend(title="Номер кластера", loc="upper left")


def draw_decision_regions(
    axis,
    features: np.ndarray,
    species_labels: np.ndarray,
    target_names: np.ndarray,
    fitted_knn: Pipeline,
) -> None:
    """Малює області рішень навченого k-NN і точки справжніх видів."""
    margin = 0.4
    first_axis = np.linspace(
        features[:, 0].min() - margin,
        features[:, 0].max() + margin,
        GRID_STEPS,
    )
    second_axis = np.linspace(
        features[:, 1].min() - margin,
        features[:, 1].max() + margin,
        GRID_STEPS,
    )
    grid_first, grid_second = np.meshgrid(first_axis, second_axis)
    grid_points = np.column_stack([grid_first.ravel(), grid_second.ravel()])
    # Pipeline сам масштабує вузли сітки тим scaler, який навчено на train.
    predicted = fitted_knn.predict(grid_points).reshape(grid_first.shape)

    class_count = len(target_names)
    axis.contourf(
        grid_first,
        grid_second,
        predicted,
        levels=np.arange(class_count + 1) - 0.5,
        colors=[SPECIES_COLORS[index % len(SPECIES_COLORS)] for index in range(class_count)],
        alpha=0.22,
    )
    for index, name in enumerate(target_names):
        mask = species_labels == index
        axis.scatter(
            features[mask, 0],
            features[mask, 1],
            color=SPECIES_COLORS[index % len(SPECIES_COLORS)],
            marker=SPECIES_MARKERS[index % len(SPECIES_MARKERS)],
            edgecolor="white",
            linewidth=0.5,
            s=42,
            label=str(name),
        )
    classifier = fitted_knn.named_steps["knn"]
    _label_axes(
        axis,
        f"Області рішень k-NN (k={classifier.n_neighbors}, p={classifier.p})",
    )
    axis.legend(title="Вид", loc="upper left")


def plot_comparison(
    features: np.ndarray,
    species_labels: np.ndarray,
    target_names: np.ndarray,
    cluster_ids: np.ndarray,
    fitted_knn: Pipeline,
    save_path: str | Path | None = None,
    show: bool = False,
) -> None:
    """Малює види Iris, кластери K-Means і межі рішень k-NN."""
    values = _as_features(features)
    species = _as_labels(species_labels, "Мітки видів")
    clusters = _as_labels(cluster_ids, "Номери кластерів")
    names = np.asarray(target_names)
    if values.shape[1] != 2:
        raise ValueError("Для графіка потрібні рівно дві ознаки.")
    if len(values) != len(species) or len(values) != len(clusters):
        raise ValueError("Ознаки, мітки видів і кластери мають однакову довжину.")
    if names.ndim != 1 or names.size == 0:
        raise ValueError("target_names мають бути непорожнім одновимірним масивом.")
    if not np.isin(species, np.arange(len(names))).all():
        raise ValueError("Мітки видів мають відповідати індексам target_names.")

    import matplotlib.pyplot as plt

    figure, (species_axis, cluster_axis, boundary_axis) = plt.subplots(
        1,
        3,
        figsize=(18.0, 5.4),
        constrained_layout=True,
    )
    draw_species(species_axis, values, species, names)
    draw_clusters(cluster_axis, values, clusters)
    draw_decision_regions(boundary_axis, values, species, names, fitted_knn)

    if save_path is not None:
        figure.savefig(Path(save_path), dpi=PLOT_DPI)
    if show:
        plt.show()
    plt.close(figure)


def _scaler_label(scaler: str | MinMaxScaler | StandardScaler) -> str:
    if scaler == "passthrough":
        return "none"
    if isinstance(scaler, MinMaxScaler):
        return "minmax"
    if isinstance(scaler, StandardScaler):
        return "standard"
    raise TypeError("У Pipeline знайдено неочікуваний масштабувальник.")


def _scaling_name(fitted_knn: Pipeline) -> str:
    return _scaler_label(fitted_knn.named_steps["scaler"])


def cross_validation_scores(
    search: GridSearchCV,
) -> dict[tuple[str, int, int], float]:
    """Повертає середній CV macro-F1 для кожної трійки (масштабування, k, p)."""
    results = search.cv_results_
    return {
        (
            _scaler_label(parameters["scaler"]),
            int(parameters["knn__n_neighbors"]),
            int(parameters["knn__p"]),
        ): float(score)
        for parameters, score in zip(results["params"], results["mean_test_score"])
    }


def main(show_plot: bool = False, save_path: str | Path | None = None) -> None:
    """Виконує порівняння K-Means і k-NN на вбудованому наборі Iris."""
    iris = load_iris()
    features = np.asarray(iris.data[:, 2:4], dtype=np.float64)
    labels = iris.target

    print("Лабораторна робота № 2: K-Means та k-NN на Iris")
    print(f"Спостережень: {len(features)}; ознаки: довжина та ширина пелюстки")
    print("\nK-Means: мітки видів не використовуються під час навчання")
    print("Масштабування | K | Silhouette | ARI (лише зовнішнє порівняння)")

    plot_clusters: np.ndarray | None = None
    for scaling_method in SCALING_METHODS:
        for cluster_count in KMEANS_CLUSTER_COUNTS:
            scaled, cluster_ids = run_kmeans(
                features,
                cluster_count,
                scaling_method=scaling_method,
            )
            silhouette = silhouette_for_clusters(scaled, cluster_ids)
            ari = adjusted_rand_for_species(cluster_ids, labels)
            print(
                f"{scaling_method:13} | {cluster_count} | "
                f"{silhouette:10.4f} | {ari:.4f}"
            )
            if scaling_method == "minmax" and cluster_count == 3:
                plot_clusters = cluster_ids

    x_train, x_test, y_train, y_test = split_data(features, labels)
    search = search_knn_parameters(x_train, y_train)
    predictions = search.predict(x_test)
    class_labels = tuple(range(len(iris.target_names)))
    metrics = evaluate_classifier(y_test, predictions, class_labels=class_labels)

    print("\nk-NN: CV macro-F1 на навчальній вибірці (стовпці — порядок p)")
    print("Масштабування | k | p=1    | p=2    | p=3")
    cv_scores = cross_validation_scores(search)
    for scaling_method in SCALING_METHODS:
        for neighbors in KNN_NEIGHBORS:
            row = " | ".join(
                f"{cv_scores[(scaling_method, neighbors, order)]:.4f}"
                for order in MINKOWSKI_ORDERS
            )
            print(f"{scaling_method:13} | {neighbors} | {row}")

    print("\nk-NN: добір параметрів лише на навчальній вибірці")
    print(f"Масштабування: {_scaling_name(search.best_estimator_)}")
    print(f"Кількість сусідів: {search.best_params_['knn__n_neighbors']}")
    print(f"Порядок Мінковського p: {search.best_params_['knn__p']}")
    print(f"Найкращий CV macro-F1: {search.best_score_:.4f}")
    print(f"Тестова accuracy: {metrics['accuracy']:.4f}")
    print(f"Тестовий macro-F1: {metrics['macro_f1']:.4f}")
    print("Матриця помилок (рядки — справжні види, стовпці — передбачені):")
    print(metrics["confusion_matrix"])
    print("Метрики за видами:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=class_labels,
            target_names=iris.target_names,
            zero_division=0,
        )
    )
    print(
        "Пам'ятайте: номер кластера K-Means не є назвою виду; "
        "ARI наведено лише для зовнішнього порівняння."
    )

    if show_plot or save_path is not None:
        if plot_clusters is None:
            raise RuntimeError("Не вдалося отримати кластери K-Means для графіка.")
        plot_comparison(
            features,
            labels,
            iris.target_names,
            plot_clusters,
            search.best_estimator_,
            save_path=save_path,
            show=show_plot,
        )


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument(
        "--plot",
        action="store_true",
        help="показати графіки кластерів і меж рішень",
    )
    argument_parser.add_argument(
        "--save",
        metavar="PNG",
        default=None,
        help="зберегти графіки у файл замість показу на екрані",
    )
    arguments = argument_parser.parse_args()
    main(show_plot=arguments.plot, save_path=arguments.save)
