import json
from pathlib import Path

import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from data_quality import CLASS_NAMES, DATA_PATH, load_clean_data
from features import TERMS, project, unit
from model import ARTIFACTS, FAMILIES, checked_file, digest, load_pipeline, read_manifest

MODES = {"early": "Early warning · End of semester 1", "full": "Full information · End of semester 2"}
REBUILD = "From the project root run `python model.py` and then `python evaluate.py`."


st.set_page_config(page_title="Student outcomes", layout="wide")
st.title("Student outcomes in higher education")
st.caption("Educational demonstration only. Never use these predictions for consequential student decisions.")


@st.cache_data
def get_data(source_hash):
    return load_clean_data()


df, audit_details = get_data(digest(DATA_PATH))
page = st.sidebar.selectbox("Navigate", ["Data Overview", "Data Audit", "Risk Predictor", "Model Evaluation"])

if page == "Data Overview":
    st.header("Exploratory Data Analysis (EDA)")
    st.write("Let's analyze the relationships between student demographics, grades, and dropout rates.")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Students Tracked", df.shape[0])
    col2.metric("Average Age at Enrollment", f"{df['Age at enrollment'].mean():.1f} years")
    scholarship_pct = (df['Scholarship holder'].sum() / len(df)) * 100
    col3.metric("Scholarship Holders", f"{scholarship_pct:.1f}%")

    st.markdown("---")

    st.subheader("Academic Performance & Student Success")
    st.write("How do 1st-semester grades (0-20 scale) correlate with whether a student graduates or drops out?")

    fig, ax = plt.subplots(figsize=(10, 5))
    groups = [df.loc[df["Target"] == label, unit("1st", "grade")].dropna()
              for label in CLASS_NAMES]
    boxes = ax.boxplot(groups, tick_labels=CLASS_NAMES, patch_artist=True)
    for box, color in zip(boxes["boxes"], sns.color_palette("Set2", 3)):
        box.set_facecolor(color)
    ax.set_title("1st Semester Grades Distribution by Student Outcome")
    ax.set_xlabel("Student Outcome")
    ax.set_ylabel("1st Sem Grade (0-20)")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Financial Demographics")
    st.write("Compare student outcome counts by debtor status.")

    fig2, ax2 = plt.subplots(figsize=(8, 4))
    sns.countplot(data=df, x='Debtor', hue='Target', ax=ax2, palette='Set1')
    ax2.set_title("Outcome counts by debtor status")
    ax2.set_xlabel("Is the Student a Debtor?")
    ax2.set_xticks([0, 1], ["Not a debtor", "Debtor"])
    st.pyplot(fig2)
    plt.close(fig2)

elif page == "Data Audit":
    st.header("Data Auditing, Cleaning, and Class Balance")

    raw_audit = audit_details["raw_audit"]
    cleaned_audit = audit_details["cleaned_audit"]
    balance = cleaned_audit["class_balance"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", cleaned_audit["rows"])
    col2.metric("Columns", cleaned_audit["columns"])
    col3.metric("Duplicate Rows", cleaned_audit["duplicate_rows"])
    col4.metric("Missing Cells", cleaned_audit["missing_cells"])

    st.subheader("Cleaning Actions")
    for action in audit_details["cleaning_actions"]:
        st.write(f"- {action}")

    st.subheader("Audit Checks")
    checks = pd.DataFrame(
        [
            {
                "Check": "Dirty column names in raw file",
                "Result": len(raw_audit["dirty_column_names"]),
                "Details": ", ".join(raw_audit["dirty_column_names"]) or "None",
            },
            {
                "Check": "Non-numeric feature columns after cleaning",
                "Result": len(cleaned_audit["non_numeric_features"]),
                "Details": ", ".join(cleaned_audit["non_numeric_features"]) or "None",
            },
            {
                "Check": "Constant feature columns",
                "Result": len(cleaned_audit["constant_features"]),
                "Details": ", ".join(cleaned_audit["constant_features"]) or "None",
            },
            {
                "Check": "Unexpected target labels",
                "Result": len(cleaned_audit["unexpected_targets"]),
                "Details": ", ".join(cleaned_audit["unexpected_targets"]) or "None",
            },
        ]
    )
    st.dataframe(checks, width="stretch", hide_index=True)

    st.subheader("Class Imbalance")
    balance_df = pd.DataFrame(
        {
            "Class": CLASS_NAMES,
            "Count": [int(balance["counts"][class_name]) for class_name in CLASS_NAMES],
            "Percent": [float(balance["percentages"][class_name]) for class_name in CLASS_NAMES],
        }
    )
    st.dataframe(balance_df, width="stretch", hide_index=True)

    fig3, ax3 = plt.subplots(figsize=(8, 4))
    sns.barplot(data=balance_df, x="Class", y="Count", ax=ax3, hue="Class", legend=False, palette="Set2")
    ax3.set_title("Target Class Distribution")
    ax3.set_xlabel("Student Outcome")
    ax3.set_ylabel("Number of Students")
    st.pyplot(fig3)
    plt.close(fig3)

    st.write(f"Majority class: **{balance['majority_class']}**")
    st.write(f"Minority class: **{balance['minority_class']}**")
    st.write(f"Majority/minority ratio: **{balance['majority_minority_ratio']}:1**")
    if balance["is_imbalanced"]:
        st.warning("Class imbalance detected: the minority class is under 20% or the ratio is at least 2:1.")
    else:
        st.success("No class imbalance warning triggered.")

else:
    try:
        manifest = read_manifest(ARTIFACTS)
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Training artifacts unavailable. {exc}. {REBUILD}")
        st.stop()

    if page == "Risk Predictor":
        st.header("Explore a sample prediction")
        mode = st.radio("Information available", list(MODES), format_func=MODES.get, horizontal=True)
        family = st.selectbox("Model", list(FAMILIES), format_func=FAMILIES.get)
        key = f"{mode}_{family}"
        try:
            pipeline = load_pipeline(ARTIFACTS, key, manifest)
        except (OSError, ValueError, KeyError) as exc:
            st.error(f"Cannot load this model. {exc}. {REBUILD}")
            st.stop()

        if mode == "early":
            st.info("Uses enrollment information and first-semester results only.")
        else:
            st.info("This retrospective prediction includes second-semester results.")
        st.caption("Examples may be training rows. Edits illustrate model behavior, not intervention effects.")
        index = st.number_input("Sample row position", 0, len(df) - 1, 0)
        sample = project(df.iloc[[index]], mode)
        prefix = f"{mode}_{index}"
        age = "Age at enrollment"
        years = sample[age].iloc[0]
        sample[age] = st.number_input(
            age, 17, 70, None if pd.isna(years) else int(years), key=prefix + age,
        )

        for term in TERMS[mode]:
            st.subheader(f"{term} semester")
            grade, enrolled, approved = st.columns(3)
            field = unit(term, "grade")
            value = sample[field].iloc[0]
            sample[field] = grade.number_input(
                "Grade (0–20)", 0.0, 20.0, None if pd.isna(value) else float(value),
                step=0.1, format="%.3f", key=prefix + field,
            )
            for name, column in [("enrolled", enrolled), ("approved", approved)]:
                field = unit(term, name)
                value = sample[field].iloc[0]
                sample[field] = column.number_input(
                    f"Units {name}", min_value=0, value=None if pd.isna(value) else int(value),
                    key=prefix + field,
                )
        st.caption("Approval ratios and any grade change are calculated from the edited values.")
        if st.button("Calculate probability profile", type="primary"):
            try:
                probabilities = pipeline.predict_proba(sample)[0]
            except ValueError as exc:
                st.error(f"Check the inputs. {exc}. Approvals cannot exceed enrollments.")
            else:
                outcome = CLASS_NAMES[probabilities.argmax()]
                st.subheader(f"Predicted outcome · {outcome}")
                for col, label, value in zip(st.columns(3), CLASS_NAMES, probabilities, strict=True):
                    col.metric(label, f"{value:.2%}")
                st.caption("Scores are uncalibrated. Class weighting can shift estimated probabilities.")
    else:
        st.header("Model evaluation")
        st.caption("Five-fold validation used only training rows. The historical test split was seen "
                   "during earlier development. Scores may be optimistic.")
        try:
            evaluation = manifest["evaluation"]
            if evaluation["source"] != digest(Path(__file__).with_name("evaluate.py")):
                raise ValueError("Evaluation code changed")
            path = checked_file(ARTIFACTS, "metrics.json", evaluation["metrics_sha256"])
            results = json.loads(path.read_text())
            reports = results["models"]
        except (KeyError, OSError, ValueError) as exc:
            st.error(f"Results unavailable. {exc}. {REBUILD}")
            st.stop()

        rows = []
        for mode in MODES:
            for family, label in FAMILIES.items():
                report = reports[f"{mode}_{family}"]
                cv = report["cv"]["macro_f1"]
                scores = report["scores"]
                rows.append({
                    "Scenario": mode.title(), "Model": label,
                    "CV macro-F1": f"{cv['mean']:.3f} ± {cv['sd']:.3f}",
                    "Test macro-F1": f"{scores['macro_f1']:.3f}",
                    "Accuracy": f"{scores['accuracy']:.1%}",
                    "Balanced accuracy": f"{scores['balanced_accuracy']:.1%}",
                    "Dropout precision": f"{scores['dropout_precision']:.1%}",
                    "Dropout recall": f"{scores['dropout_recall']:.1%}",
                    "Enrolled recall": f"{scores['enrolled_recall']:.1%}",
                })
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption(f"CV shows mean ± standard deviation. Other columns use the same "
                   f"{results['test_size']} test rows.")
        family = st.selectbox("Inspect model", list(FAMILIES), format_func=FAMILIES.get)
        kind = "normalized" if st.toggle("Show percentages within each actual class", True) else "counts"
        st.write("Rows show actual outcomes and columns show predictions. SHAP ranks predictive "
                 "associations. It cannot establish causes or compare magnitudes across model families.")
        for column, mode in zip(st.columns(2), MODES):
            column.subheader(MODES[mode])
            for chart in (kind, "importance"):
                filename = f"{mode}_{family}_{chart}.png"
                try:
                    path = checked_file(ARTIFACTS / "plots", filename, evaluation["plots"][filename])
                    column.image(str(path), width="stretch")
                except (KeyError, OSError, ValueError):
                    column.warning("Missing or outdated plot. Run `python evaluate.py`.")
