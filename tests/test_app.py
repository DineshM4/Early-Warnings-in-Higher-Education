from pathlib import Path

import joblib
from streamlit.testing.v1 import AppTest

from data_quality import CLASS_NAMES, load_clean_data
from features import project, unit
from model import FAMILIES, build_pipeline, digest, provenance, recipes, write_json


def test_sample_edits_modes_and_missing_artifacts(tmp_path, monkeypatch, students):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").symlink_to(root / "data", target_is_directory=True)
    output = tmp_path / "artifacts"
    output.mkdir()
    X, y = students
    manifest = {"provenance": provenance(), "models": {}}
    for mode in ("early", "full"):
        for family in FAMILIES:
            key = f"{mode}_{family}"
            pipeline = build_pipeline(mode, family, recipes(mode)["H"]).fit(project(X, mode), y)
            path = output / f"{key}.joblib"
            joblib.dump(pipeline, path)
            manifest["models"][key] = {
                "recipe": "H", "settings": recipes(mode)["H"]._asdict(),
                "estimator": pipeline[-1].get_params(),
                "sha256": digest(path), "features": list(pipeline[:-1].get_feature_names_out())
            }
    write_json(output / "manifest.json", manifest)
    app = AppTest.from_file(str(root / "app.py"), default_timeout=30).run()
    app.sidebar.selectbox[0].select("Risk Predictor").run()
    assert app.radio[0].value == "early"
    app.number_input[2].set_value(20.0).run()
    app.button[0].click().run()
    assert "grade" in app.error[0].value and not app.metric
    app.number_input[0].set_value(689).run()
    assert app.number_input[1].value > 60
    app.number_input[0].set_value(1).run()
    frame, _ = load_clean_data()
    for mode, count in [("full", 8), ("early", 5)]:
        app.radio[0].set_value(mode).run()
        assert len(app.number_input) == count
        app.number_input[2].set_value(16.0).run()
        sample = project(frame.iloc[[1]], mode)
        sample[unit("1st", "grade")] = 16.0
        for family in FAMILIES:
            app.selectbox[0].set_value(family).run()
            app.button[0].click().run()
            assert not app.exception and not app.error
            expected = joblib.load(output / f"{mode}_{family}.joblib").predict_proba(sample)[0]
            assert [m.label for m in app.metric] == CLASS_NAMES
            assert [m.value for m in app.metric] == [f"{p:.2%}" for p in expected]
    app.number_input[4].set_value(100).run()
    app.button[0].click().run()
    assert app.error and not app.metric
    (output / "early_dt.joblib").write_bytes(b"wrong run")
    app.run()
    assert "damaged" in app.error[0].value and not app.button
    (output / "early_dt.joblib").unlink()
    app.run()
    assert "python model.py" in app.error[0].value
