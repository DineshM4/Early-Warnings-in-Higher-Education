import numpy as np
import pandas as pd


DATA_PATH = "data/data.csv"
TARGET_COLUMN = "Target"
TARGET_MAP = {"Dropout": 0, "Enrolled": 1, "Graduate": 2}
CLASS_NAMES = list(TARGET_MAP.keys())


def normalized_headers(columns):
    headers = [str(c).strip() for c in columns]
    if len(set(headers)) != len(headers):
        raise ValueError("Duplicate columns after stripping whitespace")
    return headers


def load_raw_data(path=DATA_PATH):
    # Read the header as data before pandas can rename duplicates to e.g. Course.1.
    options = {"sep": ";", "encoding": "utf-8-sig"}
    start = path.tell() if hasattr(path, "tell") else None
    header = pd.read_csv(
        path, **options, header=None, nrows=1, dtype=str, na_filter=False
    )
    if start is not None:
        path.seek(start)
    normalized_headers(header.iloc[0])
    return pd.read_csv(path, **options)


def clean_data(df):
    """Only row-local normalization and duplicate removal. Leave nulls for fitting."""
    cleaned = df.copy()
    actions = []
    headers = normalized_headers(cleaned.columns)
    if list(cleaned.columns) != headers:
        actions.append("Removed whitespace from column names.")
    cleaned.columns = headers
    if TARGET_COLUMN not in cleaned:
        raise ValueError(f"Missing required target column: {TARGET_COLUMN}")
    target = cleaned[TARGET_COLUMN].astype("string").str.strip()
    if target.isna().any() or target.eq("").any():
        raise ValueError("Missing target label")
    invalid = set(target) - set(TARGET_MAP)
    if invalid:
        raise ValueError(f"Unexpected target labels: {sorted(invalid)}")
    cleaned[TARGET_COLUMN] = target
    actions.append("Trimmed and validated target labels.")

    for col in cleaned.columns.drop(TARGET_COLUMN):
        values = pd.to_numeric(cleaned[col], errors="coerce")
        malformed = (cleaned[col].notna() & values.isna()) | np.isinf(values)
        if malformed.any():
            raise ValueError(f"{col}: {malformed.sum()} malformed numeric values")
        cleaned[col] = values
    duplicates = cleaned.duplicated().sum()
    if duplicates:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        actions.append(f"Removed {duplicates} duplicate row(s).")
    if cleaned.isna().any().any():
        actions.append("Preserved missing features for training-fold imputation.")
    return cleaned, actions


def class_imbalance_report(df):
    counts = df[TARGET_COLUMN].value_counts().reindex(CLASS_NAMES, fill_value=0)
    percentages = (counts / max(1, counts.sum()) * 100).round(2)
    minority_count = int(counts.min())
    majority_count = int(counts.max())
    majority_minority_ratio = (
        round(majority_count / minority_count, 2) if minority_count else float("inf")
    )
    minority_percentage = float(percentages.min())
    is_imbalanced = minority_percentage < 20 or majority_minority_ratio >= 2

    return {
        "counts": counts,
        "percentages": percentages,
        "minority_class": counts.idxmin(),
        "majority_class": counts.idxmax(),
        "minority_percentage": minority_percentage,
        "majority_minority_ratio": majority_minority_ratio,
        "is_imbalanced": is_imbalanced,
    }


def audit_data(df):
    feature_columns = [column for column in df.columns if column != TARGET_COLUMN]
    missing_by_column = df.isna().sum()
    missing_by_column = missing_by_column[missing_by_column > 0].sort_values(ascending=False)

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_cells": int(df.isna().sum().sum()),
        "missing_by_column": missing_by_column,
        "non_numeric_features": df[feature_columns].select_dtypes(exclude="number").columns.tolist(),
        "constant_features": [
            column for column in feature_columns if df[column].nunique(dropna=False) <= 1
        ],
        "dirty_column_names": [
            column for column in df.columns if str(column).strip() != str(column)
        ],
        "unexpected_targets": (
            sorted(set(df[TARGET_COLUMN].dropna()) - set(TARGET_MAP))
            if TARGET_COLUMN in df.columns
            else []
        ),
        "class_balance": (
            class_imbalance_report(df) if TARGET_COLUMN in df.columns else None
        ),
    }


def load_clean_data(path=DATA_PATH, map_target=False):
    raw = load_raw_data(path)
    raw_audit = audit_data(raw)
    cleaned, cleaning_actions = clean_data(raw)
    cleaned_audit = audit_data(cleaned)

    if map_target:
        cleaned = cleaned.copy()
        cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].map(TARGET_MAP)

    return cleaned, {
        "raw_audit": raw_audit,
        "cleaned_audit": cleaned_audit,
        "cleaning_actions": cleaning_actions,
    }


def print_audit_report(audit_details):
    raw = audit_details["raw_audit"]
    cleaned = audit_details["cleaned_audit"]
    balance = cleaned["class_balance"]

    print("\n########## DATA AUDIT, CLEANING, AND CLASS BALANCE ##########")
    print(f"Raw dataset: {raw['rows']} rows x {raw['columns']} columns")
    print(f"Cleaned dataset: {cleaned['rows']} rows x {cleaned['columns']} columns")
    print(f"Duplicate rows before cleaning: {raw['duplicate_rows']}")
    print(f"Missing cells before cleaning: {raw['missing_cells']}")
    print(f"Missing cells after cleaning: {cleaned['missing_cells']}")

    print("\nCleaning actions:")
    for action in audit_details["cleaning_actions"]:
        print(f"- {action}")

    print("\nRemaining audit flags after cleaning:")
    print(f"- Dirty column names: {cleaned['dirty_column_names'] or 'None'}")
    print(f"- Non-numeric feature columns: {cleaned['non_numeric_features'] or 'None'}")
    print(f"- Constant feature columns: {cleaned['constant_features'] or 'None'}")
    print(f"- Unexpected target labels: {cleaned['unexpected_targets'] or 'None'}")

    print("\nClass balance:")
    for class_name in CLASS_NAMES:
        print(
            f"- {class_name}: {balance['counts'][class_name]} "
            f"({balance['percentages'][class_name]:.2f}%)"
        )
    print(f"Majority class: {balance['majority_class']}")
    print(f"Minority class: {balance['minority_class']}")
    print(f"Majority/minority ratio: {balance['majority_minority_ratio']}:1")
    if balance["is_imbalanced"]:
        print("Imbalance warning: minority class is under 20% or ratio is at least 2:1.")
    else:
        print("No class imbalance warning triggered.")
