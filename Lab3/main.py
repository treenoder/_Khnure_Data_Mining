"""Короткий приклад дерева рішень для класифікації Wine."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 7


def main() -> None:
    """Навчає обмежене дерево та показує метрики на відкладеній вибірці."""
    wine = load_wine()
    features = np.asarray(wine.data, dtype=np.float64)
    labels = np.asarray(wine.target)
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    classifier = DecisionTreeClassifier(
        criterion="gini",
        max_depth=3,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
    )
    classifier.fit(x_train, y_train)
    predictions = classifier.predict(x_test)

    print("Лабораторна робота № 3: дерево рішень і Random Forest на Wine")
    print(f"Спостережень: {len(features)}; ознак: {features.shape[1]}")
    print(f"Train accuracy: {accuracy_score(y_train, classifier.predict(x_train)):.4f}")
    print(f"Test accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(f"Test macro-F1: {f1_score(y_test, predictions, average='macro'):.4f}")
    print("Матриця помилок (рядки — справжні класи, стовпці — передбачені):")
    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=np.arange(len(wine.target_names)),
        )
    )

    forest = RandomForestClassifier(
        n_estimators=100,
        criterion="gini",
        max_depth=4,
        min_samples_leaf=2,
        max_features="sqrt",
        bootstrap=True,
        oob_score=True,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    forest.fit(x_train, y_train)
    forest_predictions = forest.predict(x_test)
    print("\nRandom Forest: baseline ensemble")
    print(f"Train accuracy: {accuracy_score(y_train, forest.predict(x_train)):.4f}")
    print(f"Test accuracy: {accuracy_score(y_test, forest_predictions):.4f}")
    print(f"Test macro-F1: {f1_score(y_test, forest_predictions, average='macro'):.4f}")
    print(f"OOB accuracy: {forest.oob_score_:.4f}")


if __name__ == "__main__":
    main()
