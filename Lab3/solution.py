"""Еталонне рішення лабораторної роботи № 3."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

CRITERIA = ("gini", "entropy")
TREE_DEPTHS = (1, 2, 3, 4, 6, None)
MIN_SAMPLES_LEAF_OPTIONS = (1, 2, 4)
CCP_ALPHA_OPTIONS = (0.0, 0.005, 0.02)
FOREST_N_ESTIMATORS = (50, 100)
FOREST_MAX_DEPTHS = (2, 4, None)
FOREST_MIN_SAMPLES_LEAF = (1, 2)
FOREST_MAX_FEATURES = ("sqrt", "log2")
RANDOM_STATE = 7

Criterion = Literal["gini", "entropy"]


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


def _validate_criterion(criterion: Criterion) -> None:
    if criterion not in CRITERIA:
        raise ValueError("Критерій має бути 'gini' або 'entropy'.")


def _validate_depth(max_depth: int | None) -> None:
    if max_depth is None:
        return
    if (
        isinstance(max_depth, (bool, np.bool_))
        or not isinstance(max_depth, (int, np.integer))
        or int(max_depth) < 1
    ):
        raise ValueError("max_depth має бути додатним цілим числом або None.")


def _validate_random_state(random_state: int | None) -> None:
    if random_state is not None and (
        isinstance(random_state, (bool, np.bool_))
        or not isinstance(random_state, (int, np.integer))
    ):
        raise ValueError("random_state має бути цілим числом або None.")


def class_impurity(labels: np.ndarray, criterion: Criterion) -> float:
    """Обчислює Gini або ентропію для набору міток одного вузла."""
    _validate_criterion(criterion)
    targets = _as_labels(labels)
    counts = np.unique(targets, return_counts=True)[1].astype(np.float64)
    probabilities = counts / len(targets)

    if criterion == "gini":
        return float(1.0 - np.sum(probabilities**2))
    return float(-np.sum(probabilities * np.log2(probabilities)))


def split_impurity_gain(
    parent_labels: np.ndarray,
    left_labels: np.ndarray,
    right_labels: np.ndarray,
    criterion: Criterion,
) -> float:
    """Повертає зменшення неоднорідності після поділу батьківського вузла."""
    parent = _as_labels(parent_labels, "Мітки батьківського вузла")
    left = _as_labels(left_labels, "Мітки лівої гілки")
    right = _as_labels(right_labels, "Мітки правої гілки")
    if len(parent) != len(left) + len(right):
        raise ValueError("Розміри дочірніх гілок мають сумуватися до розміру батька.")

    parent_impurity = class_impurity(parent, criterion)
    weighted_children = (
        len(left) * class_impurity(left, criterion)
        + len(right) * class_impurity(right, criterion)
    ) / len(parent)
    return float(parent_impurity - weighted_children)


def split_data(
    data: np.ndarray,
    labels: np.ndarray,
    test_size: float = 0.25,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Створює відтворюваний стратифікований поділ навчальної та тестової вибірок."""
    values = _as_features(data)
    targets = _as_labels(labels)
    if len(values) != len(targets):
        raise ValueError("Кількість ознак має збігатися з кількістю міток.")
    if (
        isinstance(test_size, (bool, np.bool_))
        or not isinstance(test_size, (int, float, np.integer, np.floating))
        or not np.isfinite(test_size)
        or not 0.0 < float(test_size) < 1.0
    ):
        raise ValueError("test_size має бути скінченним числом між 0 та 1.")
    _validate_random_state(random_state)
    return train_test_split(
        values,
        targets,
        test_size=float(test_size),
        random_state=random_state,
        stratify=targets,
    )


def build_decision_tree(
    criterion: Criterion = "gini",
    max_depth: int | None = None,
    min_samples_leaf: int = 1,
    ccp_alpha: float = 0.0,
    random_state: int = RANDOM_STATE,
) -> DecisionTreeClassifier:
    """Створює класифікатор дерева рішень із перевіреними параметрами."""
    _validate_criterion(criterion)
    _validate_depth(max_depth)
    if (
        isinstance(min_samples_leaf, (bool, np.bool_))
        or not isinstance(min_samples_leaf, (int, np.integer))
        or int(min_samples_leaf) < 1
    ):
        raise ValueError("min_samples_leaf має бути додатним цілим числом.")
    if (
        isinstance(ccp_alpha, (bool, np.bool_))
        or not isinstance(ccp_alpha, (int, float, np.integer, np.floating))
        or not np.isfinite(ccp_alpha)
        or float(ccp_alpha) < 0.0
    ):
        raise ValueError("ccp_alpha має бути скінченним невід'ємним числом.")
    _validate_random_state(random_state)
    return DecisionTreeClassifier(
        criterion=criterion,
        max_depth=None if max_depth is None else int(max_depth),
        min_samples_leaf=int(min_samples_leaf),
        ccp_alpha=float(ccp_alpha),
        random_state=None if random_state is None else int(random_state),
    )


def build_random_forest(
    criterion: Criterion = "gini",
    n_estimators: int = 100,
    max_depth: int | None = None,
    min_samples_leaf: int = 1,
    max_features: str | None = "sqrt",
    bootstrap: bool = True,
    oob_score: bool = False,
    random_state: int | None = RANDOM_STATE,
    n_jobs: int = 1,
) -> RandomForestClassifier:
    """Створює RandomForestClassifier із перевіреним набором параметрів."""
    _validate_criterion(criterion)
    _validate_depth(max_depth)
    if (
        isinstance(n_estimators, (bool, np.bool_))
        or not isinstance(n_estimators, (int, np.integer))
        or int(n_estimators) < 1
    ):
        raise ValueError("n_estimators має бути додатним цілим числом.")
    if (
        isinstance(min_samples_leaf, (bool, np.bool_))
        or not isinstance(min_samples_leaf, (int, np.integer))
        or int(min_samples_leaf) < 1
    ):
        raise ValueError("min_samples_leaf має бути додатним цілим числом.")
    if max_features not in ("sqrt", "log2", None):
        raise ValueError("max_features має бути 'sqrt', 'log2' або None.")
    if not isinstance(bootstrap, (bool, np.bool_)):
        raise ValueError("bootstrap має бути булевим значенням.")
    if not isinstance(oob_score, (bool, np.bool_)):
        raise ValueError("oob_score має бути булевим значенням.")
    if oob_score and not bool(bootstrap):
        raise ValueError("OOB score потребує bootstrap=True.")
    _validate_random_state(random_state)
    if (
        isinstance(n_jobs, (bool, np.bool_))
        or not isinstance(n_jobs, (int, np.integer))
        or int(n_jobs) == 0
    ):
        raise ValueError("n_jobs має бути цілим числом, окрім нуля.")

    return RandomForestClassifier(
        criterion=criterion,
        n_estimators=int(n_estimators),
        max_depth=None if max_depth is None else int(max_depth),
        min_samples_leaf=int(min_samples_leaf),
        max_features=max_features,
        bootstrap=bool(bootstrap),
        oob_score=bool(oob_score),
        random_state=None if random_state is None else int(random_state),
        n_jobs=int(n_jobs),
    )


def compare_tree_depths(
    training_features: np.ndarray,
    training_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    depths: Sequence[int | None] = TREE_DEPTHS,
) -> list[dict[str, int | None | float]]:
    """Порівнює train/test accuracy для набору максимальної глибини."""
    x_train = _as_features(training_features, "Навчальні ознаки")
    y_train = _as_labels(training_labels, "Навчальні мітки")
    x_test = _as_features(test_features, "Тестові ознаки")
    y_test = _as_labels(test_labels, "Тестові мітки")
    if len(x_train) != len(y_train) or len(x_test) != len(y_test):
        raise ValueError("Кількість ознак має збігатися з кількістю міток.")
    if x_train.shape[1] != x_test.shape[1]:
        raise ValueError("Навчальні й тестові дані мають однакову кількість ознак.")
    if isinstance(depths, (str, bytes)):
        raise ValueError("depths має бути непорожньою послідовністю глибин.")
    try:
        depth_values = tuple(depths)
    except TypeError as error:
        raise ValueError("depths має бути непорожньою послідовністю глибин.") from error
    if not depth_values or len(set(depth_values)) != len(depth_values):
        raise ValueError("depths має містити унікальні значення.")

    results: list[dict[str, int | None | float]] = []
    for depth in depth_values:
        _validate_depth(depth)
        classifier = build_decision_tree(max_depth=depth)
        classifier.fit(x_train, y_train)
        training_accuracy = float(accuracy_score(y_train, classifier.predict(x_train)))
        test_accuracy = float(accuracy_score(y_test, classifier.predict(x_test)))
        results.append(
            {
                "max_depth": depth,
                "train_accuracy": training_accuracy,
                "test_accuracy": test_accuracy,
                "accuracy_gap": training_accuracy - test_accuracy,
            }
        )
    return results


def search_tree_parameters(
    training_features: np.ndarray,
    training_labels: np.ndarray,
    cv_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> GridSearchCV:
    """Добирає параметри дерева на train за стратифікованою CV macro-F1."""
    values = _as_features(training_features, "Навчальні ознаки")
    targets = _as_labels(training_labels, "Навчальні мітки")
    if len(values) != len(targets):
        raise ValueError("Кількість навчальних ознак має збігатися з мітками.")
    if (
        isinstance(cv_splits, (bool, np.bool_))
        or not isinstance(cv_splits, (int, np.integer))
        or int(cv_splits) < 2
    ):
        raise ValueError("cv_splits має бути цілим числом не меншим за 2.")
    class_counts = np.unique(targets, return_counts=True)[1]
    if class_counts.min() < int(cv_splits):
        raise ValueError("Кожен клас має містити щонайменше cv_splits спостережень.")
    _validate_random_state(random_state)

    parameter_grid = {
        "criterion": CRITERIA,
        "max_depth": TREE_DEPTHS,
        "min_samples_leaf": MIN_SAMPLES_LEAF_OPTIONS,
        "ccp_alpha": CCP_ALPHA_OPTIONS,
    }
    search = GridSearchCV(
        estimator=build_decision_tree(random_state=random_state),
        param_grid=parameter_grid,
        scoring="f1_macro",
        cv=StratifiedKFold(
            n_splits=int(cv_splits),
            shuffle=True,
            random_state=random_state,
        ),
        n_jobs=1,
        refit=True,
        error_score="raise",
    )
    search.fit(values, targets)
    return search


def compare_forest_sizes(
    training_features: np.ndarray,
    training_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    n_estimators: Sequence[int] = (25, 50, 100),
) -> list[dict[str, int | float]]:
    """Порівнює train/test/OOB accuracy для кількох розмірів Random Forest."""
    x_train = _as_features(training_features, "Навчальні ознаки")
    y_train = _as_labels(training_labels, "Навчальні мітки")
    x_test = _as_features(test_features, "Тестові ознаки")
    y_test = _as_labels(test_labels, "Тестові мітки")
    if len(x_train) != len(y_train) or len(x_test) != len(y_test):
        raise ValueError("Кількість ознак має збігатися з кількістю міток.")
    if x_train.shape[1] != x_test.shape[1]:
        raise ValueError("Навчальні й тестові дані мають однакову кількість ознак.")
    if isinstance(n_estimators, (str, bytes)):
        raise ValueError("n_estimators має бути непорожньою послідовністю.")
    try:
        estimator_counts = tuple(n_estimators)
    except TypeError as error:
        raise ValueError("n_estimators має бути непорожньою послідовністю.") from error
    if not estimator_counts or len(set(estimator_counts)) != len(estimator_counts):
        raise ValueError("n_estimators має містити унікальні значення.")
    for count in estimator_counts:
        if (
            isinstance(count, (bool, np.bool_))
            or not isinstance(count, (int, np.integer))
            or int(count) < 1
        ):
            raise ValueError("Кожне n_estimators має бути додатним цілим числом.")

    results: list[dict[str, int | float]] = []
    for count in estimator_counts:
        classifier = build_random_forest(
            n_estimators=int(count),
            oob_score=True,
        )
        classifier.fit(x_train, y_train)
        train_predictions = classifier.predict(x_train)
        test_predictions = classifier.predict(x_test)
        train_accuracy = float(accuracy_score(y_train, train_predictions))
        test_accuracy = float(accuracy_score(y_test, test_predictions))
        test_macro_f1 = float(
            f1_score(y_test, test_predictions, average="macro", zero_division=0)
        )
        results.append(
            {
                "n_estimators": int(count),
                "train_accuracy": train_accuracy,
                "test_accuracy": test_accuracy,
                "test_macro_f1": test_macro_f1,
                "oob_score": float(classifier.oob_score_),
                "accuracy_gap": train_accuracy - test_accuracy,
            }
        )
    return results


def compare_tree_and_forest(
    training_features: np.ndarray,
    training_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    forest_params: dict[str, object] | None = None,
) -> dict[str, object]:
    """Порівнює один Decision Tree із Random Forest на тих самих train/test даних."""
    x_train = _as_features(training_features, "Навчальні ознаки")
    y_train = _as_labels(training_labels, "Навчальні мітки")
    x_test = _as_features(test_features, "Тестові ознаки")
    y_test = _as_labels(test_labels, "Тестові мітки")
    if len(x_train) != len(y_train) or len(x_test) != len(y_test):
        raise ValueError("Кількість ознак має збігатися з кількістю міток.")
    if x_train.shape[1] != x_test.shape[1]:
        raise ValueError("Навчальні й тестові дані мають однакову кількість ознак.")

    params = {} if forest_params is None else dict(forest_params)
    tree = build_decision_tree(max_depth=4, min_samples_leaf=2)
    forest = build_random_forest(**params)
    tree.fit(x_train, y_train)
    forest.fit(x_train, y_train)

    tree_predictions = tree.predict(x_test)
    forest_predictions = forest.predict(x_test)
    tree_train_accuracy = float(accuracy_score(y_train, tree.predict(x_train)))
    forest_train_accuracy = float(accuracy_score(y_train, forest.predict(x_train)))
    tree_test_accuracy = float(accuracy_score(y_test, tree_predictions))
    forest_test_accuracy = float(accuracy_score(y_test, forest_predictions))
    tree_test_macro_f1 = float(
        f1_score(y_test, tree_predictions, average="macro", zero_division=0)
    )
    forest_test_macro_f1 = float(
        f1_score(y_test, forest_predictions, average="macro", zero_division=0)
    )

    tree_metrics = {
        "train_accuracy": tree_train_accuracy,
        "test_accuracy": tree_test_accuracy,
        "test_macro_f1": tree_test_macro_f1,
    }
    forest_metrics = {
        "train_accuracy": forest_train_accuracy,
        "test_accuracy": forest_test_accuracy,
        "test_macro_f1": forest_test_macro_f1,
    }
    return {
        "tree": tree_metrics,
        "forest": forest_metrics,
        "test_accuracy_improvement": forest_test_accuracy - tree_test_accuracy,
        "test_macro_f1_improvement": forest_test_macro_f1 - tree_test_macro_f1,
    }


def search_forest_parameters(
    training_features: np.ndarray,
    training_labels: np.ndarray,
    cv_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> GridSearchCV:
    """Добирає параметри Random Forest на train за Stratified CV macro-F1."""
    values = _as_features(training_features, "Навчальні ознаки")
    targets = _as_labels(training_labels, "Навчальні мітки")
    if len(values) != len(targets):
        raise ValueError("Кількість навчальних ознак має збігатися з мітками.")
    if (
        isinstance(cv_splits, (bool, np.bool_))
        or not isinstance(cv_splits, (int, np.integer))
        or int(cv_splits) < 2
    ):
        raise ValueError("cv_splits має бути цілим числом не меншим за 2.")
    class_counts = np.unique(targets, return_counts=True)[1]
    if class_counts.min() < int(cv_splits):
        raise ValueError("Кожен клас має містити щонайменше cv_splits спостережень.")
    _validate_random_state(random_state)

    parameter_grid = {
        "criterion": CRITERIA,
        "n_estimators": FOREST_N_ESTIMATORS,
        "max_depth": FOREST_MAX_DEPTHS,
        "min_samples_leaf": FOREST_MIN_SAMPLES_LEAF,
        "max_features": FOREST_MAX_FEATURES,
    }
    search = GridSearchCV(
        estimator=build_random_forest(
            n_estimators=50,
            oob_score=True,
            random_state=random_state,
        ),
        param_grid=parameter_grid,
        scoring="f1_macro",
        cv=StratifiedKFold(
            n_splits=int(cv_splits),
            shuffle=True,
            random_state=random_state,
        ),
        n_jobs=1,
        refit=True,
        error_score="raise",
    )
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
        if not np.isin(actual, ordered_labels).all() or not np.isin(
            predicted,
            ordered_labels,
        ).all():
            raise ValueError("Усі мітки мають бути присутні у class_labels.")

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


def top_feature_importances(
    classifier: DecisionTreeClassifier,
    feature_names: Sequence[str],
    top_n: int = 5,
) -> list[tuple[str, float]]:
    """Повертає top_n назв ознак і їхні impurity-based важливості."""
    try:
        importances = np.asarray(classifier.feature_importances_, dtype=np.float64)
    except AttributeError as error:
        raise ValueError("Дерево має бути навченим перед читанням важливостей.") from error
    names = np.asarray(feature_names, dtype=object)
    if importances.ndim != 1 or names.ndim != 1 or names.size != importances.size:
        raise ValueError("кількість назв ознак має збігатися з важливостями дерева.")
    if not np.isfinite(importances).all() or np.any(importances < 0.0):
        raise ValueError("Важливості мають бути скінченними невід'ємними числами.")
    if (
        isinstance(top_n, (bool, np.bool_))
        or not isinstance(top_n, (int, np.integer))
        or not 1 <= int(top_n) <= len(names)
    ):
        raise ValueError("top_n має бути додатним цілим числом не більшим за ознак.")

    ranked_indices = np.argsort(-importances, kind="stable")[: int(top_n)]
    return [
        (str(names[index]), float(importances[index]))
        for index in ranked_indices
    ]


def forest_oob_score(classifier: RandomForestClassifier) -> float:
    """Повертає OOB accuracy навченого Random Forest із увімкненим oob_score."""
    if not isinstance(classifier, RandomForestClassifier):
        raise ValueError("Очікується RandomForestClassifier.")
    if not bool(getattr(classifier, "oob_score", False)):
        raise ValueError("Для обчислення OOB score потрібно oob_score=True.")
    try:
        score = float(classifier.oob_score_)
    except AttributeError as error:
        raise ValueError("Random Forest має бути навченим перед читанням OOB score.") from error
    if not np.isfinite(score):
        raise ValueError("OOB score має бути скінченним числом.")
    return score


def top_forest_feature_importances(
    classifier: RandomForestClassifier,
    feature_names: Sequence[str],
    top_n: int = 5,
) -> list[tuple[str, float]]:
    """Повертає top_n ознак за mean impurity decrease у Random Forest."""
    if not isinstance(classifier, RandomForestClassifier):
        raise ValueError("Очікується RandomForestClassifier.")
    try:
        importances = np.asarray(classifier.feature_importances_, dtype=np.float64)
    except AttributeError as error:
        raise ValueError("Random Forest має бути навченим перед читанням важливостей.") from error
    names = np.asarray(feature_names, dtype=object)
    if importances.ndim != 1 or names.ndim != 1 or names.size != importances.size:
        raise ValueError("Кількість назв ознак має збігатися з важливостями forest.")
    if not np.isfinite(importances).all() or np.any(importances < 0.0):
        raise ValueError("Важливості мають бути скінченними невід'ємними числами.")
    if (
        isinstance(top_n, (bool, np.bool_))
        or not isinstance(top_n, (int, np.integer))
        or not 1 <= int(top_n) <= len(names)
    ):
        raise ValueError("top_n має бути додатним цілим числом не більшим за ознак.")

    ranked_indices = np.argsort(-importances, kind="stable")[: int(top_n)]
    return [
        (str(names[index]), float(importances[index]))
        for index in ranked_indices
    ]


def plot_tree_and_confusion(
    classifier: DecisionTreeClassifier,
    features: np.ndarray,
    labels: np.ndarray,
    feature_names: Sequence[str],
    class_names: Sequence[str],
    save_path: str | Path | None = None,
    show: bool = False,
) -> None:
    """Малює перші рівні навченого дерева та матрицю помилок для заданих даних."""
    values = _as_features(features)
    actual = _as_labels(labels, "Мітки")
    names = np.asarray(feature_names, dtype=object)
    target_names = np.asarray(class_names, dtype=object)
    if len(values) != len(actual):
        raise ValueError("Кількість ознак має збігатися з кількістю міток.")
    if names.ndim != 1 or names.size != values.shape[1]:
        raise ValueError("Кількість назв ознак має збігатися з кількістю стовпців.")
    if target_names.ndim != 1 or target_names.size == 0:
        raise ValueError("class_names мають бути непорожньою одновимірною послідовністю.")
    try:
        classes = np.asarray(classifier.classes_)
        fitted_features = int(classifier.n_features_in_)
    except AttributeError as error:
        raise ValueError("Дерево має бути навченим перед побудовою графіка.") from error
    if fitted_features != values.shape[1]:
        raise ValueError("Кількість ознак не збігається з тією, на якій навчали дерево.")
    if target_names.size != classes.size or not np.isin(actual, classes).all():
        raise ValueError("Назви класів і мітки мають відповідати навченому дереву.")

    predictions = classifier.predict(values)
    matrix = confusion_matrix(actual, predictions, labels=classes)

    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(16, 7))
    plot_tree(
        classifier,
        feature_names=[str(name) for name in names],
        class_names=[str(name) for name in target_names],
        filled=True,
        rounded=True,
        max_depth=3,
        ax=axes[0],
    )
    axes[0].set_title("Перші рівні дерева рішень")

    image = axes[1].imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axes[1])
    axes[1].set(
        title="Матриця помилок",
        xlabel="Передбачений клас",
        ylabel="Справжній клас",
    )
    class_labels = [str(value) for value in classes]
    positions = np.arange(len(class_labels))
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(class_labels)
    axes[1].set_yticks(positions)
    axes[1].set_yticklabels(class_labels)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axes[1].text(column, row, str(matrix[row, column]), ha="center", va="center")

    figure.tight_layout()
    if save_path is not None:
        figure.savefig(Path(save_path), dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(figure)


def plot_forest_comparison(
    classifier: RandomForestClassifier,
    features: np.ndarray,
    labels: np.ndarray,
    feature_names: Sequence[str],
    class_names: Sequence[str],
    save_path: str | Path | None = None,
    show: bool = False,
) -> None:
    """Малює одне дерево ensemble та confusion matrix Random Forest."""
    if not isinstance(classifier, RandomForestClassifier):
        raise ValueError("Очікується RandomForestClassifier.")
    values = _as_features(features)
    actual = _as_labels(labels, "Мітки")
    names = np.asarray(feature_names, dtype=object)
    target_names = np.asarray(class_names, dtype=object)
    if len(values) != len(actual):
        raise ValueError("Кількість ознак має збігатися з кількістю міток.")
    if names.ndim != 1 or names.size != values.shape[1]:
        raise ValueError("Кількість назв ознак має збігатися з кількістю стовпців.")
    if target_names.ndim != 1 or target_names.size == 0:
        raise ValueError("class_names мають бути непорожньою одновимірною послідовністю.")
    try:
        classes = np.asarray(classifier.classes_)
        fitted_features = int(classifier.n_features_in_)
        sample_tree = classifier.estimators_[0]
    except AttributeError as error:
        raise ValueError("Random Forest має бути навченим перед побудовою графіка.") from error
    if fitted_features != values.shape[1]:
        raise ValueError("Кількість ознак не збігається з тією, на якій навчили forest.")
    if target_names.size != classes.size or not np.isin(actual, classes).all():
        raise ValueError("Назви класів і мітки мають відповідати навченому forest.")

    predictions = classifier.predict(values)
    matrix = confusion_matrix(actual, predictions, labels=classes)

    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(16, 7))
    plot_tree(
        sample_tree,
        feature_names=[str(name) for name in names],
        class_names=[str(name) for name in target_names],
        filled=True,
        rounded=True,
        max_depth=3,
        ax=axes[0],
    )
    axes[0].set_title("Перше дерево Random Forest")

    image = axes[1].imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axes[1])
    axes[1].set(
        title="Матриця помилок Random Forest",
        xlabel="Передбачений клас",
        ylabel="Справжній клас",
    )
    positions = np.arange(len(classes))
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels([str(value) for value in classes])
    axes[1].set_yticks(positions)
    axes[1].set_yticklabels([str(value) for value in classes])
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axes[1].text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
            )

    figure.tight_layout()
    if save_path is not None:
        figure.savefig(Path(save_path), dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(figure)


def main(show_plot: bool = False) -> None:
    """Виконує експеримент із одиночними деревами та Random Forest на Wine."""
    wine = load_wine()
    features = np.asarray(wine.data, dtype=np.float64)
    labels = np.asarray(wine.target)

    print("Лабораторна робота № 3: дерева рішень і Random Forest на Wine")
    print(f"Спостережень: {len(features)}; ознак: {features.shape[1]}")
    print("Gini та ентропія для контрольного поділу [A, A, B, B]:")
    example_parent = np.asarray(["A", "A", "B", "B"])
    example_left = np.asarray(["A", "A"])
    example_right = np.asarray(["B", "B"])
    for criterion in CRITERIA:
        print(
            f"  {criterion}: impurity={class_impurity(example_parent, criterion):.4f}, "
            f"gain={split_impurity_gain(example_parent, example_left, example_right, criterion):.4f}"
        )

    x_train, x_test, y_train, y_test = split_data(features, labels)
    print("\nВплив максимальної глибини:")
    print("Глибина | Train accuracy | Test accuracy | Різниця")
    for result in compare_tree_depths(x_train, y_train, x_test, y_test):
        depth = "без ліміту" if result["max_depth"] is None else str(result["max_depth"])
        print(
            f"{depth:10} | {result['train_accuracy']:14.4f} | "
            f"{result['test_accuracy']:13.4f} | {result['accuracy_gap']:.4f}"
        )

    search = search_tree_parameters(x_train, y_train)
    predictions = search.predict(x_test)
    class_labels = tuple(range(len(wine.target_names)))
    metrics = evaluate_classifier(y_test, predictions, class_labels=class_labels)

    print("\nПідбір параметрів лише на навчальній вибірці")
    print(f"Найкращі параметри: {search.best_params_}")
    print(f"Найкращий CV macro-F1: {search.best_score_:.4f}")
    print(f"Тестова accuracy: {metrics['accuracy']:.4f}")
    print(f"Тестовий macro-F1: {metrics['macro_f1']:.4f}")
    print("Матриця помилок (рядки — справжні класи, стовпці — передбачені):")
    print(metrics["confusion_matrix"])
    print("Метрики за класами:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=class_labels,
            target_names=wine.target_names,
            zero_division=0,
        )
    )
    print("П'ять найбільших impurity-based важливостей:")
    for name, importance in top_feature_importances(
        search.best_estimator_,
        wine.feature_names,
    ):
        print(f"  {name}: {importance:.4f}")

    print("\nRandom Forest: порівняння розміру ансамблю")
    print("Кількість дерев | Train accuracy | Test accuracy | OOB accuracy")
    for result in compare_forest_sizes(
        x_train,
        y_train,
        x_test,
        y_test,
        n_estimators=(25, 50, 100),
    ):
        print(
            f"{result['n_estimators']:15} | "
            f"{result['train_accuracy']:14.4f} | "
            f"{result['test_accuracy']:13.4f} | "
            f"{result['oob_score']:.4f}"
        )

    forest_search = search_forest_parameters(x_train, y_train)
    forest_predictions = forest_search.predict(x_test)
    forest_metrics = evaluate_classifier(
        y_test,
        forest_predictions,
        class_labels=class_labels,
    )
    print("\nПідбір параметрів Random Forest лише на навчальній вибірці")
    print(f"Найкращі параметри forest: {forest_search.best_params_}")
    print(f"Найкращий forest CV macro-F1: {forest_search.best_score_:.4f}")
    print(f"Forest тестова accuracy: {forest_metrics['accuracy']:.4f}")
    print(f"Forest тестовий macro-F1: {forest_metrics['macro_f1']:.4f}")
    print("Forest OOB accuracy:")
    print(f"{forest_oob_score(forest_search.best_estimator_):.4f}")
    print("П'ять найбільших impurity-based важливостей forest:")
    for name, importance in top_forest_feature_importances(
        forest_search.best_estimator_,
        wine.feature_names,
    ):
        print(f"  {name}: {importance:.4f}")

    if show_plot:
        plot_forest_comparison(
            forest_search.best_estimator_,
            x_test,
            y_test,
            wine.feature_names,
            wine.target_names,
            show=True,
        )


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument(
        "--plot",
        action="store_true",
        help="показати Random Forest і матрицю помилок",
    )
    main(show_plot=argument_parser.parse_args().plot)
