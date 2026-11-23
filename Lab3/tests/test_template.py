"""Навчальні тести першого TODO у шаблоні студента."""

from importlib import import_module
from importlib.util import find_spec
from typing import Any

import pytest

implementation: Any = (
    import_module("student_implementation")
    if find_spec("student_implementation") is not None
    else None
)


@pytest.fixture(autouse=True)
def require_student_implementation() -> None:
    """Пропускає тести, доки студент не створив власний модуль."""
    if implementation is None:
        pytest.skip("Створіть student_implementation.py на основі student_template.py.")


def test_class_impurity_matches_reference(
    impurity_labels,
    criterion: str,
    reference_impurity,
) -> None:
    actual = implementation.class_impurity(impurity_labels, criterion)
    expected = reference_impurity(impurity_labels, criterion)

    assert actual == pytest.approx(expected)


def test_class_impurity_rejects_invalid_criterion(
    impurity_labels,
    invalid_criterion: str,
) -> None:
    with pytest.raises(ValueError, match="Критерій"):
        implementation.class_impurity(impurity_labels, invalid_criterion)
