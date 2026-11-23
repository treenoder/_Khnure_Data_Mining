"""Спільні навчальні дані та незалежні еталонні обчислення."""

from __future__ import annotations

from collections import Counter
from math import fsum, log2
from typing import Any, Callable, Iterable

import numpy as np
import pytest
from sklearn.datasets import load_wine


@pytest.fixture(params=("gini", "entropy"))
def criterion(request: pytest.FixtureRequest) -> str:
    """Повертає підтримувані критерії неоднорідності."""
    return request.param


@pytest.fixture
def invalid_criterion() -> str:
    """Повертає непідтримуваний критерій."""
    return "gain"


@pytest.fixture
def impurity_labels() -> np.ndarray:
    """Повертає мітки з нерівномірним розподілом трьох класів."""
    return np.asarray([0, 0, 1, 1, 1, 2], dtype=np.int64)


@pytest.fixture
def wine_dataset() -> Any:
    """Повертає вбудований набір Wine."""
    return load_wine()


@pytest.fixture
def wine_features(wine_dataset: Any) -> np.ndarray:
    """Повертає всі числові ознаки Wine."""
    return np.asarray(wine_dataset.data, dtype=np.float64)


@pytest.fixture
def reference_impurity() -> Callable[[Iterable[Any], str], float]:
    """Обчислює Gini або ентропію незалежно від реалізації у рішенні."""

    def calculate(labels: Iterable[Any], criterion_name: str) -> float:
        counts = Counter(np.asarray(list(labels)).tolist())
        probabilities = [count / sum(counts.values()) for count in counts.values()]
        if criterion_name == "gini":
            return 1.0 - fsum(probability * probability for probability in probabilities)
        return -fsum(
            probability * log2(probability)
            for probability in probabilities
            if probability > 0.0
        )

    return calculate


@pytest.fixture
def reference_classification_metrics() -> Callable[
    [np.ndarray, np.ndarray, Iterable[Any]], dict[str, float | np.ndarray]
]:
    """Обчислює accuracy, macro-F1 і confusion matrix незалежними циклами."""

    def calculate(
        true_labels: np.ndarray,
        predicted_labels: np.ndarray,
        class_labels: Iterable[Any],
    ) -> dict[str, float | np.ndarray]:
        actual = np.asarray(true_labels)
        predicted = np.asarray(predicted_labels)
        classes = tuple(class_labels)
        matrix = np.zeros((len(classes), len(classes)), dtype=np.int64)
        class_f1: list[float] = []

        for true_value, predicted_value in zip(actual, predicted):
            matrix[classes.index(true_value), classes.index(predicted_value)] += 1

        for class_value in classes:
            true_positive = int(np.sum((actual == class_value) & (predicted == class_value)))
            false_positive = int(np.sum((actual != class_value) & (predicted == class_value)))
            false_negative = int(np.sum((actual == class_value) & (predicted != class_value)))
            denominator = 2 * true_positive + false_positive + false_negative
            class_f1.append(2 * true_positive / denominator if denominator else 0.0)

        return {
            "accuracy": float(np.mean(actual == predicted)),
            "macro_f1": fsum(class_f1) / len(class_f1),
            "confusion_matrix": matrix,
        }

    return calculate
