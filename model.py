"""Training-only experiment selection and serialization. Run evaluate.py afterwards."""

import argparse
import hashlib
import json
import platform
import warnings
from importlib.metadata import version
from pathlib import Path
from typing import NamedTuple

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from data_quality import CLASS_NAMES, DATA_PATH, TARGET_COLUMN, load_clean_data
from features import TERMS, CurricularFeatures, preprocessing, project

SEED = 42
FAMILIES = {"lr": "Logistic Regression", "dt": "Decision Tree"}
LABELS = list(range(len(CLASS_NAMES)))
ARTIFACTS = Path("artifacts")
CANDIDATES = ("H", "I")


class Recipe(NamedTuple):
    weight: str | None
    ratios: bool
    delta: bool
    encoding: str


def recipes(mode):
    full = mode == "full"
    options = {
        "A": Recipe(None, False, False, "codes"),
        "B": Recipe("balanced", False, False, "codes"),
        "C": Recipe("balanced", True, False, "codes"),
        "F": Recipe("balanced", False, False, "two"),
        "G": Recipe("balanced", True, full, "two"),
        "H": Recipe("balanced", True, full, "all"),
        "I": Recipe(None, True, full, "all"),
    }
    if full:
        options["D"] = Recipe("balanced", False, True, "codes")
        options["E"] = Recipe("balanced", True, True, "codes")
    return options


def build_pipeline(mode, family, recipe):
    weight, ratios, delta, encoding = recipe
    steps = [
        ("features", CurricularFeatures(mode, ratios, delta)),
        ("preprocess", preprocessing(mode, ratios, delta, encoding)),
    ]
    if family == "lr":
        steps.append(("scale", StandardScaler()))
        estimator = LogisticRegression(
            alpha=1.0, solver="lbfgs", max_iter=1000, class_weight=weight, random_state=SEED
        )
    elif family == "dt":
        estimator = DecisionTreeClassifier(
            criterion="gini", max_depth=5, class_weight=weight, random_state=SEED
        )
    else:
        raise ValueError(f"Unknown model: {family}")
    return Pipeline(steps + [("model", estimator)])


def load(path=DATA_PATH):
    frame, _ = load_clean_data(path, map_target=True)
    y = frame.pop(TARGET_COLUMN)
    return train_test_split(frame, y, test_size=0.2, random_state=SEED, stratify=y)


def folds_for(X, y):
    return list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))


def scores(y, predicted):
    """Keep class order explicit even if a model never predicts one outcome."""
    cm = confusion_matrix(y, predicted, labels=LABELS)
    if cm.sum() != len(y):
        raise ValueError("Unknown class")
    if not cm.sum(axis=0).all() or not cm.sum(axis=1).all():
        warnings.warn("Missing class in truth or predictions. Undefined metrics set to zero.")
    report = classification_report(
        y, predicted, labels=LABELS, target_names=CLASS_NAMES, output_dict=True,
        zero_division=0,
    )
    result = {
        "accuracy": float(cm.trace() / cm.sum()),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
    }
    for name in CLASS_NAMES:
        for key in ("precision", "recall", "f1-score"):
            result[f"{name.lower()}_{key.split('-')[0]}"] = report[name][key]
    return result


def matrices(y, predicted):
    raw = confusion_matrix(y, predicted, labels=LABELS)
    normalized = confusion_matrix(y, predicted, labels=LABELS, normalize="true")
    return {"counts": raw.tolist(), "normalized": normalized.tolist(),
            "support": raw.sum(axis=1).tolist()}


def summarize(folds):
    summary = {}
    for name in folds[0]:
        values = [fold[name] for fold in folds]
        summary[name] = {"mean": float(np.mean(values)), "sd": float(np.std(values))}
    return summary


def cross_validate(pipeline, X, y, folds):
    """Fit every transformation on training rows only. Pool each validation row once."""
    oof = np.full(len(X), -1, dtype=int)
    records = []
    for number, (train, valid) in enumerate(folds, 1):
        fitted = clone(pipeline).fit(X.iloc[train], y.iloc[train])
        predicted = fitted.predict(X.iloc[valid])
        oof[valid] = predicted
        records.append({
            "fold": number,
            "width": fitted[-1].n_features_in_,
            "scores": scores(y.iloc[valid], predicted),
            "train_macro_f1": scores(y.iloc[train], fitted.predict(X.iloc[train]))["macro_f1"],
            **matrices(y.iloc[valid], predicted),
        })
    return {
        "folds": records,
        "summary": summarize([r["scores"] for r in records]),
        "pooled": matrices(y, oof),
    }


def paired_differences(runs, mode):
    pairs = ["BA", "CB", "FB", "HG", "HI"]
    pairs += ["DB", "EC", "GE"] if mode == "full" else ["GC"]
    differences = {}
    for left, right in pairs:
        deltas = []
        for a, b in zip(runs[left]["folds"], runs[right]["folds"], strict=True):
            deltas.append({k: v - b["scores"][k] for k, v in a["scores"].items()})
        differences[f"{left}-{right}"] = {"folds": deltas, "summary": summarize(deltas)}
    return differences


def select_recipe(early_runs):
    def key(candidate):
        summary = early_runs[candidate]["summary"]
        return (summary["macro_f1"]["mean"], summary["dropout_recall"]["mean"],
                candidate == "I")

    return max(CANDIDATES, key=key)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def positions_digest(index):
    return hashlib.sha256(np.asarray(index, dtype="<i8").tobytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def provenance():
    packages = ("scikit-learn", "pandas", "numpy", "scipy", "joblib", "threadpoolctl",
                "matplotlib", "seaborn", "shap", "streamlit")
    return {
        "data_sha256": digest(DATA_PATH),
        "source": {name: digest(Path(__file__).with_name(name))
                   for name in ("features.py", "data_quality.py", "model.py")},
        "versions": {pkg: version(pkg) for pkg in packages},
        "python": platform.python_version(),
        "classes": CLASS_NAMES,
        "seed": SEED,
    }


def read_manifest(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["provenance"] != provenance():
        raise ValueError("Training environment, code or data changed")
    return manifest


def checked_file(directory, name, expected):
    path = directory / name
    if digest(path) != expected:
        raise ValueError(f"Stale or damaged artifact: {name}")
    return path


def step_types(pipeline):
    return [(name, type(step)) for name, step in pipeline.steps]


def load_pipeline(directory, key, manifest):
    # Only load artifacts produced locally. Checksums detect accidental mixing.
    info = manifest["models"][key]
    pipeline = joblib.load(checked_file(directory, f"{key}.joblib", info["sha256"]))
    mode, family = key.split("_")
    if info["recipe"] not in CANDIDATES:
        raise ValueError("Invalid selected recipe in manifest")
    recipe = recipes(mode)[info["recipe"]]
    expected = build_pipeline(mode, family, recipe)
    if (
        info["settings"] != recipe._asdict()
        or not isinstance(pipeline, Pipeline)
        or step_types(pipeline) != step_types(expected)
        or pipeline[-1].get_params() != info["estimator"]
        or info["estimator"] != expected[-1].get_params()
        or pipeline[0].get_params() != expected[0].get_params()
        or [(name, cols) for name, _, cols in pipeline["preprocess"].transformers_]
        != [(name, cols) for name, _, cols in expected["preprocess"].transformers]
        or pipeline.classes_.tolist() != LABELS
        or list(pipeline[:-1].get_feature_names_out()) != info["features"]
    ):
        raise ValueError("Pipeline and manifest disagree")
    return pipeline


def train(directory=ARTIFACTS):
    directory.mkdir(parents=True, exist_ok=True)
    X, test, y, _ = load()
    folds = folds_for(X, y)
    split = {
        "train": positions_digest(X.index),
        "test": positions_digest(test.index),
        "validation": [positions_digest(X.index[valid]) for _, valid in folds],
    }
    manifest = {"provenance": provenance(), "split": split, "models": {}}
    cv = {"seed": SEED, "split": split, "classes": CLASS_NAMES, "experiments": {}}
    for mode in TERMS:
        inputs = project(X, mode)
        for family in FAMILIES:
            key = f"{mode}_{family}"
            runs = {}
            for name, recipe in sorted(recipes(mode).items()):
                pipeline = build_pipeline(mode, family, recipe)
                result = cross_validate(pipeline, inputs, y, folds)
                runs[name] = {"recipe": recipe._asdict(), **result}
                primary = result["summary"]["macro_f1"]
                print(f"{key} {name} macro-F1 {primary['mean']:.4f} ± {primary['sd']:.4f}",
                      flush=True)
            cv["experiments"][key] = {
                "runs": runs, "contrasts": paired_differences(runs, mode)
            }

    # Freeze the family's early choice for both horizons before scoring any test data.
    for family in FAMILIES:
        choice = select_recipe(cv["experiments"][f"early_{family}"]["runs"])
        for mode in TERMS:
            key = f"{mode}_{family}"
            recipe = recipes(mode)[choice]
            pipeline = build_pipeline(mode, family, recipe).fit(project(X, mode), y)
            path = directory / f"{key}.joblib"
            joblib.dump(pipeline, path)
            manifest["models"][key] = {
                "recipe": choice, "settings": recipe._asdict(),
                "estimator": pipeline[-1].get_params(),
                "features": list(pipeline[:-1].get_feature_names_out()),
                "sha256": digest(path),
            }
            print(f"Saved {key} with recipe {choice}")
    write_json(directory / "cv.json", cv)
    manifest["cv_sha256"] = digest(directory / "cv.json")
    write_json(directory / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=ARTIFACTS, type=Path)
    with threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        train(parser.parse_args().output)
