"""Score frozen pipelines on the historical holdout and render matching charts."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.metrics import ConfusionMatrixDisplay
from threadpoolctl import threadpool_limits

from data_quality import CLASS_NAMES
from features import TERMS, project
from model import (
    ARTIFACTS, FAMILIES, SEED, checked_file, digest, load, load_pipeline,
    matrices, positions_digest, read_manifest, scores, write_json,
)


def save_confusion_heatmap(cm, title, out_file, normalized=False):
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    disp = ConfusionMatrixDisplay(np.asarray(cm), display_labels=CLASS_NAMES)
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format=".1%" if normalized else "d",
              im_kw={"vmin": 0, "vmax": 1} if normalized else {})
    ax.set_title(title + ("\nShare of each actual class" if normalized else "\nStudent counts"))
    fig.savefig(out_file, dpi=140, bbox_inches="tight")
    plt.close(fig)


def multiclass_values(values, shape):
    if isinstance(values, list):
        values = np.stack(values, axis=-1)
    if values.shape != (*shape, len(CLASS_NAMES)):
        raise ValueError(f"Unexpected SHAP dimensions: {values.shape}")
    return values


def explain(pipeline, train, test):
    """Use estimator-space values and check reconstruction before reporting ranks."""
    transform, model = pipeline[:-1], pipeline[-1]
    names = transform.get_feature_names_out()
    X = transform.transform(test)
    if "scale" in pipeline.named_steps:
        background = train.sample(n=min(100, len(train)), random_state=SEED)
        explainer = shap.LinearExplainer(model, transform.transform(background))
        outputs = model.decision_function(X)
        units = "class decision score"
    else:
        explainer = shap.TreeExplainer(model)
        outputs = model.predict_proba(X)
        units = "class probability"
    values = multiclass_values(explainer.shap_values(X), X.shape)
    np.testing.assert_allclose(
        values.sum(axis=1) + explainer.expected_value, outputs, atol=1e-6, rtol=1e-5
    )
    importance = np.abs(values).mean(axis=0)
    order = np.argsort(-importance.mean(axis=1), kind="stable")[:12]
    return {
        "units": units,
        "features": [names[i].removesuffix(".0") for i in order],
        "mean_absolute_shap": importance[order].tolist(),
    }


def save_importance(summary, title, path):
    names = [name.replace("Curricular units ", "") for name in summary["features"]]
    values = np.array(summary["mean_absolute_shap"])
    fig, ax = plt.subplots(figsize=(8, 5.5), layout="constrained")
    offsets = np.zeros(len(names))
    colors = ("#B04932", "#4879AB", "#167B6F")
    for label, data, color in zip(CLASS_NAMES, values.T, colors, strict=True):
        ax.barh(names, data, left=offsets, label=label, color=color, height=0.7)
        offsets += data
    ax.invert_yaxis()
    ax.set_title(title + "\nTop features by mean absolute SHAP value", pad=12)
    ax.set_xlabel(f"Sum across classes ({summary['units']} units)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def evaluate(directory=ARTIFACTS):
    manifest = read_manifest(directory)
    cv = json.loads(checked_file(directory, "cv.json", manifest["cv_sha256"]).read_text())
    train, test, _, y = load()
    split = manifest["split"]
    if (split != cv["split"] or positions_digest(train.index) != split["train"]
            or positions_digest(test.index) != split["test"]):
        raise ValueError("Training and evaluation partitions differ")
    plots = directory / "plots"
    plots.mkdir(exist_ok=True)
    results = {"classes": CLASS_NAMES, "test_size": len(y), "models": {}}
    plot_hashes = {}
    for mode in TERMS:
        inputs = project(test, mode)
        for family, label in FAMILIES.items():
            key = f"{mode}_{family}"
            info = manifest["models"][key]
            pipeline = load_pipeline(directory, key, manifest)
            predictions = pipeline.predict(inputs)
            run = cv["experiments"][key]["runs"][info["recipe"]]
            report = {
                "recipe": info["recipe"],
                "cv": run["summary"],
                "scores": scores(y, predictions),
                **matrices(y, predictions),
                "importance": explain(pipeline, project(train, mode), inputs),
            }
            results["models"][key] = report
            title = f"{mode.title()} · {label}"
            for kind in ("counts", "normalized", "importance"):
                path = plots / f"{key}_{kind}.png"
                if kind == "importance":
                    save_importance(report[kind], title, path)
                else:
                    save_confusion_heatmap(report[kind], title, path, kind == "normalized")
                plot_hashes[path.name] = digest(path)
            print(title, {k: round(v, 4) for k, v in report["scores"].items()})
            print(np.array(report["counts"]))
    write_json(directory / "metrics.json", results)
    manifest["evaluation"] = {
        "metrics_sha256": digest(directory / "metrics.json"),
        "source": digest(__file__),
        "plots": plot_hashes,
    }
    write_json(directory / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=ARTIFACTS, type=Path)
    with threadpool_limits(limits=1):
        evaluate(parser.parse_args().output)
