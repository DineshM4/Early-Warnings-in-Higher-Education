import joblib
import numpy as np
import pytest

from features import CurricularFeatures, project, unit
from model import FAMILIES, build_pipeline, folds_for, recipes


def test_derivations_and_invalid_counts(students):
    X, _ = students
    X = X.iloc[:4].copy()
    X[unit("1st", "enrolled")] = [0, 6, 0, np.nan]
    X[unit("1st", "approved")] = [0, 3, np.nan, 1]
    X[unit("2nd", "approved")] = 4
    X[unit("1st", "grade")] = [12, 15, 18, np.nan]
    X[unit("2nd", "grade")] = 14
    transform = CurricularFeatures("full", delta=True)
    result = transform.fit_transform(X)
    np.testing.assert_allclose(result["1st sem approval ratio"], [0, .5, np.nan, np.nan])
    np.testing.assert_allclose(result["2nd sem approval ratio"], 4 / 6)
    np.testing.assert_allclose(result["grade delta"], [2, -1, -4, np.nan])
    for bad in (-1, 7, 2.5):
        X.loc[1, unit("1st", "approved")] = bad
        with pytest.raises(ValueError, match="counts"):
            transform.transform(X)


def test_early_contract_rejects_indirect_leakage(students):
    X, y = students
    early = project(X, "early")
    pipe = build_pipeline("early", "lr", recipes("early")["H"]).fit(early, y)
    assert early.shape[1] == 30
    assert not any("2nd" in c or "delta" in c for c in pipe[:-1].get_feature_names_out())
    X.loc[:, X.columns.difference(early.columns)] = 999
    X["future trend"] = y
    X["grade delta"] = 99
    np.testing.assert_array_equal(pipe.predict(early), pipe.predict(project(X, "early")))
    with pytest.raises(ValueError, match="Unexpected"):
        pipe.predict(X)
    with pytest.raises(ValueError, match="Missing"):
        pipe.predict(early.drop(columns="Course"))


def test_fold_statistics_and_unknowns(students):
    X, y = students
    for train, valid in folds_for(X, y):
        frame = project(X, "early")
        frame.loc[valid, ["Course", "Admission grade"]] = [888, 1e8]
        frame.loc[train[0], ["Course", "Age at enrollment"]] = np.nan
        fit = frame.iloc[train]
        pipe = build_pipeline("early", "lr", recipes("early")["H"]).fit(fit, y.iloc[train])
        pre = pipe["preprocess"]
        numeric = pre.transformers_[0]
        idx = numeric[2].index("Age at enrollment")
        assert numeric[1].statistics_[idx] == fit["Age at enrollment"].median()
        assert "Course_888.0" not in pre.get_feature_names_out()
        np.testing.assert_allclose(pipe["scale"].mean_, pipe[:2].transform(fit).mean(axis=0))
        assert pipe["scale"].mean_[numeric[2].index("Admission grade")] == 0
        sample = frame.iloc[valid].copy()
        sample.loc[valid[0], ["Course", "Age at enrollment"]] = np.nan
        assert np.isfinite(pipe[:-1].transform(sample)).all()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("mode", ["early", "full"])
def test_round_trip_and_inference_parity(students, family, mode, tmp_path):
    X, y = students
    frame = project(X, mode)
    pipe = build_pipeline(mode, family, recipes(mode)["H"]).fit(frame, y)
    assert ("scale" in pipe.named_steps) == (family == "lr")
    joblib.dump(pipe, tmp_path / "model.joblib")
    restored = joblib.load(tmp_path / "model.joblib")
    prob = restored.predict_proba(frame.iloc[[0], ::-1])
    np.testing.assert_allclose(prob[0], pipe.predict_proba(frame)[0], atol=1e-10)
    assert np.isfinite(prob).all() and (prob >= 0).all() and np.isclose(prob.sum(), 1)
    assert restored.classes_.tolist() == [0, 1, 2]
    assert restored.predict(frame.iloc[[0]])[0] == prob.argmax()
