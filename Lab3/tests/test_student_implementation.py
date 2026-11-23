"""Заготовки тестів, які студент має доповнити."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest


def load_student_implementation() -> Any:
    """Завантажує реалізацію студента або пропускає тест до її створення."""
    return pytest.importorskip(
        "student_implementation",
        reason="Створіть student_implementation.py на основі student_template.py.",
    )


def test_class_impurity(
    impurity_labels: np.ndarray,
    criterion: str,
    reference_impurity,
) -> None:
    """TODO: перевірте Gini та ентропію незалежним обчисленням."""
    load_student_implementation()
    pytest.fail("TODO: додайте assertions для class_impurity.")


def test_split_impurity_gain(
    criterion: str,
    reference_impurity,
) -> None:
    """TODO: перевірте зважування дочірніх вузлів і приріст неоднорідності."""
    load_student_implementation()
    pytest.fail("TODO: додайте assertions для split_impurity_gain.")


def test_split_data(
    wine_features: np.ndarray,
    wine_dataset,
) -> None:
    """TODO: перевірте розмір, відтворюваність і стратифікацію."""
    load_student_implementation()
    pytest.fail("TODO: додайте assertions для split_data.")


def test_build_decision_tree() -> None:
    """TODO: перевірте параметри дерева та відхилення некоректних значень."""
    load_student_implementation()
    pytest.fail("TODO: додайте assertions для build_decision_tree.")


def test_compare_tree_depths(
    wine_features: np.ndarray,
    wine_dataset,
) -> None:
    """TODO: перевірте оцінки train/test для кількох значень глибини."""
    load_student_implementation()
    pytest.fail("TODO: додайте assertions для compare_tree_depths.")


def test_search_tree_parameters(
    wine_features: np.ndarray,
    wine_dataset,
) -> None:
    """TODO: перевірте StratifiedKFold, макро-F1 і параметри найкращого дерева."""
    load_student_implementation()
    pytest.fail("TODO: додайте assertions для search_tree_parameters.")


def test_evaluate_classifier(reference_classification_metrics) -> None:
    """TODO: перевірте accuracy, macro-F1 і confusion matrix."""
    load_student_implementation()
    pytest.fail("TODO: додайте assertions для evaluate_classifier.")


def test_top_feature_importances(
    wine_features: np.ndarray,
    wine_dataset,
) -> None:
    """TODO: перевірте довжину, порядок і значення важливостей ознак."""
    load_student_implementation()
    pytest.fail("TODO: додайте assertions для top_feature_importances.")


def test_plot_tree_and_confusion(
    wine_features: np.ndarray,
    wine_dataset,
    tmp_path,
) -> None:
    """TODO: перевірте, що графік дерева й матриці помилок зберігається."""
    load_student_implementation()
    pytest.fail("TODO: додайте assertions для plot_tree_and_confusion.")


def test_build_random_forest() -> None:
    """TODO: перевірте параметри RandomForestClassifier і валідацію."""
    load_student_implementation()
    pytest.fail("TODO: додайте assertions для build_random_forest.")


def test_compare_forest_sizes(
    wine_features: np.ndarray,
    wine_dataset,
) -> None:
    """TODO: перевірте train/test/OOB метрики для кількох ансамблів."""
    load_student_implementation()
    pytest.fail("TODO: додайте assertions для compare_forest_sizes.")


def test_compare_tree_and_forest(
    wine_features: np.ndarray,
    wine_dataset,
) -> None:
    """TODO: порівняйте одиночне дерево з Random Forest."""
    load_student_implementation()
    pytest.fail("TODO: додайте assertions для compare_tree_and_forest.")


def test_search_forest_parameters(
    wine_features: np.ndarray,
    wine_dataset,
) -> None:
    """TODO: перевірте forest GridSearchCV, Stratified CV і macro-F1."""
    load_student_implementation()
    pytest.fail("TODO: додайте assertions для search_forest_parameters.")


def test_forest_oob_and_importances(
    wine_features: np.ndarray,
    wine_dataset,
) -> None:
    """TODO: перевірте OOB score і top forest feature importances."""
    load_student_implementation()
    pytest.fail("TODO: додайте assertions для OOB і forest importances.")


def test_plot_forest_comparison(
    wine_features: np.ndarray,
    wine_dataset,
    tmp_path,
) -> None:
    """TODO: перевірте збереження forest plot."""
    load_student_implementation()
    pytest.fail("TODO: додайте assertions для plot_forest_comparison.")
