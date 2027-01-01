import numpy as np
import pytest

from evaluate import explain, multiclass_values
from features import project
from model import (
    build_pipeline, cross_validate, folds_for, matrices, recipes, scores, select_recipe,
    summarize,
)


def test_metrics_with_unpredicted_class():
    actual, predicted = [0, 0, 1, 1, 2], [0, 2, 0, 2, 2]
    with pytest.warns(UserWarning, match="Undefined"):
        result = scores(actual, predicted)
    assert result["accuracy"] == 2 / 5
    assert result["balanced_accuracy"] == 0.5
    assert result["macro_f1"] == pytest.approx(1 / 3)
    assert result["weighted_f1"] == pytest.approx(0.3)
    assert result["dropout_precision"] == result["dropout_recall"] == 0.5
    assert result["enrolled_precision"] == 0
    assert result["graduate_precision"] == pytest.approx(1 / 3)
    matrix = matrices(actual, predicted)
    assert matrix["counts"] == [[1, 0, 1], [1, 0, 1], [0, 0, 1]]
    assert matrix["support"] == [2, 2, 1]
    np.testing.assert_allclose(np.sum(matrix["normalized"], axis=1), 1)
    assert summarize([{"a": 1}, {"a": 3}])["a"] == {"mean": 2, "sd": 1}


def test_repeatable_folds_and_selection(students):
    X, y = students
    frame = project(X, "early")
    pipeline = build_pipeline("early", "dt", recipes("early")["H"])
    first = cross_validate(pipeline, frame, y, folds_for(frame, y))
    assert first == cross_validate(pipeline, frame, y, folds_for(frame, y))
    assert not hasattr(pipeline[-1], "classes_")
    assert first["pooled"]["support"] == [20, 20, 20]
    assert select_recipe({"H": first, "I": first}) == "I"
    better = {"summary": {"macro_f1": {"mean": 1.0}, "dropout_recall": {"mean": 1.0}}}
    lower = {"summary": {"macro_f1": {"mean": 0.7}, "dropout_recall": {"mean": 1.0}}}
    assert select_recipe({"H": better, "I": lower, "G": better}) == "H"


@pytest.mark.parametrize("family", ["lr", "dt"])
def test_shap_reconstruction_and_layout(students, family):
    X, y = students
    pipeline = build_pipeline("full", family, recipes("full")["H"]).fit(X.iloc[:45], y.iloc[:45])
    summary = explain(pipeline, X.iloc[:45], X.iloc[45:])
    assert np.shape(summary["mean_absolute_shap"]) == (len(summary["features"]), 3)
    arrays = [np.full((2, 7), i) for i in range(3)]
    assert multiclass_values(arrays, (2, 7))[1, 4].tolist() == [0, 1, 2]
    with pytest.raises(ValueError, match="dimensions"):
        multiclass_values(np.zeros((2, 3, 7)), (2, 7))
