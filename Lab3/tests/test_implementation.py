"""Автоматизовані перевірки еталонного рішення."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

import solution as implementation


def test_class_impurity_matches_independent_reference(
    impurity_labels: np.ndarray,
    criterion: str,
    reference_impurity,
) -> None:
    actual = implementation.class_impurity(impurity_labels, criterion)
    expected = reference_impurity(impurity_labels, criterion)

    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_class_impurity_for_pure_node_is_zero(criterion: str) -> None:
    labels = np.asarray(["same", "same", "same"])

    assert implementation.class_impurity(labels, criterion) == pytest.approx(0.0)


def test_class_impurity_rejects_invalid_arguments(
    impurity_labels: np.ndarray,
    invalid_criterion: str,
) -> None:
    with pytest.raises(ValueError, match="Критерій"):
        implementation.class_impurity(impurity_labels, invalid_criterion)
    with pytest.raises(ValueError, match="непорожнім"):
        implementation.class_impurity(np.asarray([], dtype=np.int64), "gini")


def test_split_impurity_gain_matches_weighted_reference(
    criterion: str,
    reference_impurity,
) -> None:
    parent = np.asarray(["A", "A", "B", "B"])
    left = np.asarray(["A", "A"])
    right = np.asarray(["B", "B"])
    expected = reference_impurity(parent, criterion) - (
        len(left) / len(parent) * reference_impurity(left, criterion)
        + len(right) / len(parent) * reference_impurity(right, criterion)
    )

    assert implementation.split_impurity_gain(parent, left, right, criterion) == pytest.approx(
        expected,
    )


def test_split_impurity_gain_rejects_inconsistent_sizes() -> None:
    with pytest.raises(ValueError, match="сумуватися"):
        implementation.split_impurity_gain(
            np.asarray([0, 0, 1]),
            np.asarray([0]),
            np.asarray([1]),
            "gini",
        )


def test_split_data_is_stratified_and_reproducible(
    wine_features: np.ndarray,
    wine_dataset,
) -> None:
    first_split = implementation.split_data(wine_features, wine_dataset.target)
    repeated_split = implementation.split_data(wine_features, wine_dataset.target)
    x_train, x_test, y_train, y_test = first_split

    assert x_train.shape == (133, 13)
    assert x_test.shape == (45, 13)
    for first, repeated in zip(first_split, repeated_split):
        np.testing.assert_array_equal(first, repeated)
    np.testing.assert_array_equal(np.bincount(y_train), np.asarray([44, 53, 36]))
    np.testing.assert_array_equal(np.bincount(y_test), np.asarray([15, 18, 12]))


def test_split_data_rejects_mismatched_labels(wine_features: np.ndarray) -> None:
    with pytest.raises(ValueError, match="збігатися"):
        implementation.split_data(wine_features, np.asarray([0, 1]))


@pytest.mark.parametrize("test_size", (0.0, 1.0, -0.1, True, float("nan")))
def test_split_data_rejects_invalid_test_size(
    wine_features: np.ndarray,
    wine_dataset,
    test_size: float,
) -> None:
    with pytest.raises(ValueError, match="test_size"):
        implementation.split_data(
            wine_features,
            wine_dataset.target,
            test_size=test_size,
        )


def test_build_decision_tree_uses_requested_parameters(criterion: str) -> None:
    classifier = implementation.build_decision_tree(
        criterion=criterion,
        max_depth=3,
        min_samples_leaf=2,
        ccp_alpha=0.005,
        random_state=11,
    )

    assert isinstance(classifier, DecisionTreeClassifier)
    assert classifier.criterion == criterion
    assert classifier.max_depth == 3
    assert classifier.min_samples_leaf == 2
    assert classifier.ccp_alpha == pytest.approx(0.005)
    assert classifier.random_state == 11


def test_build_decision_tree_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="Критерій"):
        implementation.build_decision_tree(criterion="gain")
    with pytest.raises(ValueError, match="max_depth"):
        implementation.build_decision_tree(max_depth=0)
    with pytest.raises(ValueError, match="min_samples_leaf"):
        implementation.build_decision_tree(min_samples_leaf=True)
    with pytest.raises(ValueError, match="ccp_alpha"):
        implementation.build_decision_tree(ccp_alpha=-0.1)


def test_compare_tree_depths_reports_train_test_scores(
    wine_features: np.ndarray,
    wine_dataset,
) -> None:
    x_train, x_test, y_train, y_test = implementation.split_data(
        wine_features,
        wine_dataset.target,
    )
    results = implementation.compare_tree_depths(
        x_train,
        y_train,
        x_test,
        y_test,
        depths=(1, 3, None),
    )

    assert [result["max_depth"] for result in results] == [1, 3, None]
    for result in results:
        assert 0.0 <= result["train_accuracy"] <= 1.0
        assert 0.0 <= result["test_accuracy"] <= 1.0
        assert result["accuracy_gap"] == pytest.approx(
            result["train_accuracy"] - result["test_accuracy"],
        )


def test_compare_tree_depths_rejects_invalid_depth(
    wine_features: np.ndarray,
    wine_dataset,
) -> None:
    x_train, x_test, y_train, y_test = implementation.split_data(
        wine_features,
        wine_dataset.target,
    )
    with pytest.raises(ValueError, match="max_depth"):
        implementation.compare_tree_depths(
            x_train,
            y_train,
            x_test,
            y_test,
            depths=(1, 0),
        )


def test_search_tree_parameters_uses_stratified_macro_f1(
    wine_features: np.ndarray,
    wine_dataset,
) -> None:
    x_train, _, y_train, _ = implementation.split_data(
        wine_features,
        wine_dataset.target,
    )
    search = implementation.search_tree_parameters(
        x_train,
        y_train,
        cv_splits=3,
    )

    assert isinstance(search.cv, StratifiedKFold)
    assert search.n_splits_ == 3
    assert search.scoring == "f1_macro"
    assert len(search.cv_results_["params"]) == 108
    assert 0.0 <= search.best_score_ <= 1.0
    assert set(search.best_params_) == {
        "criterion",
        "max_depth",
        "min_samples_leaf",
        "ccp_alpha",
    }
    assert isinstance(search.best_estimator_, DecisionTreeClassifier)


def test_search_tree_parameters_rejects_too_few_samples_per_class() -> None:
    features = np.arange(12, dtype=np.float64).reshape(6, 2)
    labels = np.asarray([0, 0, 1, 1, 2, 2])

    with pytest.raises(ValueError, match="щонайменше"):
        implementation.search_tree_parameters(features, labels, cv_splits=3)


def test_evaluate_classifier_matches_independent_reference(
    reference_classification_metrics,
) -> None:
    true_labels = np.asarray([0, 0, 1, 1, 2, 2])
    predicted_labels = np.asarray([0, 1, 1, 1, 2, 0])
    classes = (0, 1, 2)

    actual = implementation.evaluate_classifier(
        true_labels,
        predicted_labels,
        class_labels=classes,
    )
    expected = reference_classification_metrics(true_labels, predicted_labels, classes)

    assert actual["accuracy"] == pytest.approx(expected["accuracy"])
    assert actual["macro_f1"] == pytest.approx(expected["macro_f1"])
    np.testing.assert_array_equal(
        actual["confusion_matrix"],
        expected["confusion_matrix"],
    )


def test_evaluate_classifier_rejects_mismatched_labels() -> None:
    with pytest.raises(ValueError, match="однакову довжину"):
        implementation.evaluate_classifier(
            np.asarray([0, 1, 2]),
            np.asarray([0, 1]),
        )


def test_top_feature_importances_is_sorted_and_named(
    wine_features: np.ndarray,
    wine_dataset,
) -> None:
    classifier = implementation.build_decision_tree(max_depth=3)
    classifier.fit(wine_features, wine_dataset.target)

    ranked = implementation.top_feature_importances(
        classifier,
        wine_dataset.feature_names,
        top_n=5,
    )

    assert len(ranked) == 5
    assert all(name in wine_dataset.feature_names for name, _ in ranked)
    assert all(value >= 0.0 for _, value in ranked)
    assert [value for _, value in ranked] == sorted(
        (value for _, value in ranked),
        reverse=True,
    )


def test_top_feature_importances_rejects_invalid_arguments(
    wine_features: np.ndarray,
    wine_dataset,
) -> None:
    classifier = implementation.build_decision_tree(max_depth=3)
    classifier.fit(wine_features, wine_dataset.target)

    with pytest.raises(ValueError, match="кількість назв"):
        implementation.top_feature_importances(classifier, ("only-one",))
    with pytest.raises(ValueError, match="top_n"):
        implementation.top_feature_importances(
            classifier,
            wine_dataset.feature_names,
            top_n=0,
        )


def test_plot_tree_and_confusion_saves_image(
    wine_features: np.ndarray,
    wine_dataset,
    tmp_path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    classifier = implementation.build_decision_tree(max_depth=3)
    classifier.fit(wine_features, wine_dataset.target)
    output_path = tmp_path / "tree-and-confusion.png"

    implementation.plot_tree_and_confusion(
        classifier,
        wine_features,
        wine_dataset.target,
        wine_dataset.feature_names,
        wine_dataset.target_names,
        save_path=output_path,
    )

    assert output_path.is_file()
    assert output_path.stat().st_size > 0


def test_build_random_forest_uses_requested_parameters() -> None:
    classifier = implementation.build_random_forest(
        criterion="entropy",
        n_estimators=25,
        max_depth=4,
        min_samples_leaf=2,
        max_features="log2",
        bootstrap=True,
        oob_score=True,
        random_state=11,
        n_jobs=1,
    )

    assert isinstance(classifier, RandomForestClassifier)
    assert classifier.criterion == "entropy"
    assert classifier.n_estimators == 25
    assert classifier.max_depth == 4
    assert classifier.min_samples_leaf == 2
    assert classifier.max_features == "log2"
    assert classifier.bootstrap is True
    assert classifier.oob_score is True
    assert classifier.random_state == 11


@pytest.mark.parametrize(
    "kwargs",
    (
        {"n_estimators": 0},
        {"n_estimators": True},
        {"max_depth": 0},
        {"min_samples_leaf": 0},
        {"max_features": "all"},
        {"bootstrap": False, "oob_score": True},
    ),
)
def test_build_random_forest_rejects_invalid_parameters(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        implementation.build_random_forest(**kwargs)


def test_compare_forest_sizes_reports_train_test_and_oob(
    wine_features: np.ndarray,
    wine_dataset,
) -> None:
    x_train, x_test, y_train, y_test = implementation.split_data(
        wine_features,
        wine_dataset.target,
    )
    results = implementation.compare_forest_sizes(
        x_train,
        y_train,
        x_test,
        y_test,
        n_estimators=(25, 50),
    )

    assert [result["n_estimators"] for result in results] == [25, 50]
    for result in results:
        assert 0.0 <= result["train_accuracy"] <= 1.0
        assert 0.0 <= result["test_accuracy"] <= 1.0
        assert 0.0 <= result["test_macro_f1"] <= 1.0
        assert 0.0 <= result["oob_score"] <= 1.0


def test_compare_forest_sizes_rejects_duplicate_counts(
    wine_features: np.ndarray,
    wine_dataset,
) -> None:
    x_train, x_test, y_train, y_test = implementation.split_data(
        wine_features,
        wine_dataset.target,
    )
    with pytest.raises(ValueError, match="n_estimators"):
        implementation.compare_forest_sizes(
            x_train,
            y_train,
            x_test,
            y_test,
            n_estimators=(25, 25),
        )


def test_compare_tree_and_forest_returns_both_metrics(
    wine_features: np.ndarray,
    wine_dataset,
) -> None:
    x_train, x_test, y_train, y_test = implementation.split_data(
        wine_features,
        wine_dataset.target,
    )
    comparison = implementation.compare_tree_and_forest(
        x_train,
        y_train,
        x_test,
        y_test,
        forest_params={"n_estimators": 25, "oob_score": False},
    )

    assert set(comparison) == {
        "tree",
        "forest",
        "test_accuracy_improvement",
        "test_macro_f1_improvement",
    }
    assert "train_accuracy" in comparison["tree"]
    assert "test_accuracy" in comparison["forest"]


def test_search_forest_parameters_uses_stratified_macro_f1(
    wine_features: np.ndarray,
    wine_dataset,
) -> None:
    x_train, _, y_train, _ = implementation.split_data(
        wine_features,
        wine_dataset.target,
    )
    search = implementation.search_forest_parameters(
        x_train,
        y_train,
        cv_splits=3,
    )

    assert isinstance(search.cv, StratifiedKFold)
    assert search.n_splits_ == 3
    assert search.scoring == "f1_macro"
    assert len(search.cv_results_["params"]) == 48
    assert 0.0 <= search.best_score_ <= 1.0
    assert set(search.best_params_) == {
        "criterion",
        "n_estimators",
        "max_depth",
        "min_samples_leaf",
        "max_features",
    }
    assert isinstance(search.best_estimator_, RandomForestClassifier)


def test_forest_oob_score_and_top_importances(
    wine_features: np.ndarray,
    wine_dataset,
) -> None:
    classifier = implementation.build_random_forest(
        n_estimators=25,
        oob_score=True,
        random_state=11,
    )
    classifier.fit(wine_features, wine_dataset.target)

    assert 0.0 <= implementation.forest_oob_score(classifier) <= 1.0
    ranked = implementation.top_forest_feature_importances(
        classifier,
        wine_dataset.feature_names,
        top_n=5,
    )
    assert len(ranked) == 5
    assert all(name in wine_dataset.feature_names for name, _ in ranked)
    assert [value for _, value in ranked] == sorted(
        (value for _, value in ranked),
        reverse=True,
    )


def test_forest_oob_score_rejects_disabled_oob() -> None:
    classifier = implementation.build_random_forest(oob_score=False)
    with pytest.raises(ValueError, match="oob_score"):
        implementation.forest_oob_score(classifier)


def test_plot_forest_comparison_saves_image(
    wine_features: np.ndarray,
    wine_dataset,
    tmp_path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    classifier = implementation.build_random_forest(n_estimators=25)
    classifier.fit(wine_features, wine_dataset.target)
    output_path = tmp_path / "forest-comparison.png"

    implementation.plot_forest_comparison(
        classifier,
        wine_features,
        wine_dataset.target,
        wine_dataset.feature_names,
        wine_dataset.target_names,
        save_path=output_path,
    )

    assert output_path.is_file()
    assert output_path.stat().st_size > 0


def test_main_reports_depth_search_and_test_metrics(
    capsys: pytest.CaptureFixture[str],
) -> None:
    implementation.main()
    output = capsys.readouterr().out

    assert "дерева рішень і Random Forest на Wine" in output
    assert "Вплив максимальної глибини" in output
    assert "Найкращий CV macro-F1" in output
    assert "Тестова accuracy" in output
    assert "Матриця помилок" in output
    assert "Random Forest" in output
    assert "Forest OOB accuracy" in output
