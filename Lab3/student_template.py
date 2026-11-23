"""Шаблон для самостійного виконання лабораторної роботи № 3."""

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

    # TODO 1: знайдіть частки класів і реалізуйте Gini або ентропію.
    raise NotImplementedError("Виконайте TODO 1: неоднорідність вузла.")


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

    # TODO 2: обчисліть зважену неоднорідність дітей і відніміть її від батьківської.
    raise NotImplementedError("Виконайте TODO 2: приріст від поділу.")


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

    # TODO 3: викличте train_test_split зі stratify, test_size та random_state.
    raise NotImplementedError("Виконайте TODO 3: стратифікований поділ.")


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

    # TODO 4: поверніть DecisionTreeClassifier з аргументами цієї функції.
    raise NotImplementedError("Виконайте TODO 4: створення дерева.")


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

    # TODO 5: навчіть окреме дерево для кожної глибини та поверніть train/test accuracy і їх різницю.
    raise NotImplementedError("Виконайте TODO 5: експеримент із глибиною.")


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

    # TODO 6: створіть GridSearchCV зі StratifiedKFold, macro-F1 та сіткою параметрів дерева.
    raise NotImplementedError("Виконайте TODO 6: крос-валідаційний добір.")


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

    # TODO 7: поверніть accuracy, macro-F1 та confusion matrix.
    raise NotImplementedError("Виконайте TODO 7: метрики класифікації.")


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

    # TODO 8: відсортуйте feature_importances_ за спаданням і поверніть top_n пар.
    raise NotImplementedError("Виконайте TODO 8: важливість ознак.")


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

    # TODO 9: намалюйте перші рівні дерева й confusion matrix; збережіть/покажіть за параметрами.
    raise NotImplementedError("Виконайте TODO 9: візуалізація дерева.")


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
    """Створює перевірений RandomForestClassifier."""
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

    # TODO 10: поверніть RandomForestClassifier із перевіреними параметрами.
    raise NotImplementedError("Виконайте TODO 10: створення Random Forest.")


def compare_forest_sizes(
    training_features: np.ndarray,
    training_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    n_estimators: Sequence[int] = (25, 50, 100),
) -> list[dict[str, int | float]]:
    """Порівнює train/test/OOB accuracy для кількох розмірів ансамблю."""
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

    # TODO 11: навчіть окремий forest для кожного n_estimators із oob_score=True.
    raise NotImplementedError("Виконайте TODO 11: порівняння розміру ансамблю.")


def compare_tree_and_forest(
    training_features: np.ndarray,
    training_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    forest_params: dict[str, object] | None = None,
) -> dict[str, object]:
    """Порівнює одиночне дерево з Random Forest."""
    x_train = _as_features(training_features, "Навчальні ознаки")
    y_train = _as_labels(training_labels, "Навчальні мітки")
    x_test = _as_features(test_features, "Тестові ознаки")
    y_test = _as_labels(test_labels, "Тестові мітки")
    if len(x_train) != len(y_train) or len(x_test) != len(y_test):
        raise ValueError("Кількість ознак має збігатися з кількістю міток.")
    if x_train.shape[1] != x_test.shape[1]:
        raise ValueError("Навчальні й тестові дані мають однакову кількість ознак.")

    # TODO 12: навчіть Decision Tree й Random Forest і поверніть train/test/test-macro-F1 метрики.
    raise NotImplementedError("Виконайте TODO 12: порівняння дерева та ансамблю.")


def search_forest_parameters(
    training_features: np.ndarray,
    training_labels: np.ndarray,
    cv_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> GridSearchCV:
    """Добирає параметри Random Forest через Stratified CV macro-F1."""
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

    # TODO 13: створіть GridSearchCV із 48 комбінаціями й macro-F1.
    raise NotImplementedError("Виконайте TODO 13: добір параметрів Random Forest.")


def forest_oob_score(classifier: RandomForestClassifier) -> float:
    """Повертає OOB accuracy навченого Random Forest."""
    if not isinstance(classifier, RandomForestClassifier):
        raise ValueError("Очікується RandomForestClassifier.")
    if not bool(getattr(classifier, "oob_score", False)):
        raise ValueError("Для обчислення OOB score потрібно oob_score=True.")

    # TODO 14: прочитайте оb_score_ у навченого forest і перевірте скінченність.
    raise NotImplementedError("Виконайте TODO 14: OOB score.")


def top_forest_feature_importances(
    classifier: RandomForestClassifier,
    feature_names: Sequence[str],
    top_n: int = 5,
) -> list[tuple[str, float]]:
    """Повертає top_n ознак за mean impurity decrease."""
    if not isinstance(classifier, RandomForestClassifier):
        raise ValueError("Очікується RandomForestClassifier.")

    # TODO 15: перевірте fitted feature_importances_ й names, потім ранжуйте за спаданням.
    raise NotImplementedError("Виконайте TODO 15: важливості ознак forest.")


def plot_forest_comparison(
    classifier: RandomForestClassifier,
    features: np.ndarray,
    labels: np.ndarray,
    feature_names: Sequence[str],
    class_names: Sequence[str],
    save_path: str | Path | None = None,
    show: bool = False,
) -> None:
    """Малює перше дерево ensemble та confusion matrix Random Forest."""
    if not isinstance(classifier, RandomForestClassifier):
        raise ValueError("Очікується RandomForestClassifier.")

    # TODO 16: перевірте fitted дані, намалюйте перше дерево й матрицю помилок.
    raise NotImplementedError("Виконайте TODO 16: візуалізація Random Forest.")


def main(show_plot: bool = False) -> None:
    """Виконує експеримент із деревами рішень і Random Forest на Wine."""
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
    print(f"Forest OOB accuracy: {forest_oob_score(forest_search.best_estimator_):.4f}")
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
