"""Raw input contracts and row-local feature engineering for both cutoffs."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

ENROLLMENT = [
    "Marital status", "Application mode", "Application order", "Course",
    "Daytime/evening attendance", "Previous qualification",
    "Previous qualification (grade)", "Nacionality", "Mother's qualification",
    "Father's qualification", "Mother's occupation", "Father's occupation",
    "Admission grade", "Displaced", "Educational special needs", "Debtor",
    "Tuition fees up to date", "Gender", "Scholarship holder", "Age at enrollment",
    "International", "Unemployment rate", "Inflation rate", "GDP",
]
COUNTS = ("credited", "enrolled", "evaluations", "approved", "without evaluations")
TERMS = {"early": ("1st",), "full": ("1st", "2nd")}
FLAGS = [
    "Daytime/evening attendance", "Displaced", "Educational special needs",
    "Debtor", "Tuition fees up to date", "Gender", "Scholarship holder", "International",
]
NOMINAL = [
    "Marital status", "Course", "Application mode", "Previous qualification",
    "Nacionality", "Mother's qualification", "Father's qualification",
    "Mother's occupation", "Father's occupation",
]
ENCODINGS = {"codes": [], "two": NOMINAL[:2], "all": NOMINAL}


def unit(term, field):
    return f"Curricular units {term} sem ({field})"


def raw_columns(mode):
    return ENROLLMENT + [
        unit(term, field) for term in TERMS[mode] for field in (*COUNTS, "grade")
    ]


def project(frame, mode):
    """Select a cutoff from a source table before training or UI editing."""
    names = raw_columns(mode)
    if frame.columns.has_duplicates:
        raise ValueError("Duplicate feature names")
    missing = set(names) - set(frame)
    if missing:
        raise ValueError(f"Missing {mode} inputs: {sorted(missing)}")
    return frame.loc[:, names].copy()


def derived_columns(mode, ratios, delta):
    if delta and mode != "full":
        raise ValueError("Grade delta requires the full scenario")
    names = [f"{term} sem approval ratio" for term in TERMS[mode]] if ratios else []
    return names + (["grade delta"] if delta else [])


class CurricularFeatures(TransformerMixin, BaseEstimator):
    """Require named raw inputs. Never reuse caller-provided derived values."""

    def __init__(self, mode, ratios=True, delta=False):
        self.mode = mode
        self.ratios = ratios
        self.delta = delta

    def fit(self, X, y=None):
        self.feature_names_in_ = np.array(raw_columns(self.mode), dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        return self

    def get_feature_names_out(self, input_features=None):
        return np.array(raw_columns(self.mode) + derived_columns(
            self.mode, self.ratios, self.delta
        ), dtype=object)

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise ValueError("Use a named DataFrame of raw inputs")
        extra = set(X) - set(raw_columns(self.mode))
        if extra:
            raise ValueError(f"Unexpected {self.mode} inputs: {sorted(extra)}")
        frame = project(X, self.mode).astype(float)
        if np.isinf(frame.to_numpy()).any():
            raise ValueError("Infinite input")
        if not frame[FLAGS].isin([0, 1, np.nan]).all().all():
            raise ValueError("Binary flags must be 0 or 1")
        if (frame["Age at enrollment"] <= 0).any():
            raise ValueError("Age must be positive")
        for term in TERMS[self.mode]:
            counts = frame[[unit(term, field) for field in COUNTS]]
            approved = frame[unit(term, "approved")]
            enrolled = frame[unit(term, "enrolled")]
            if ((counts < 0) | (counts % 1 > 0)).any().any():
                raise ValueError(f"Invalid {term} semester counts. Use nonnegative whole numbers")
            if (approved > enrolled).any():
                raise ValueError(f"Invalid {term} semester counts. Approvals cannot exceed enrollments")
            grades = frame[unit(term, "grade")]
            if not grades.dropna().between(0, 20).all():
                raise ValueError("Grades must be between 0 and 20")
            # In this dataset a zero grade denotes no approved units. Preserve
            # unknown operands for imputation instead of treating them as zero.
            if (grades.gt(0) & (enrolled.eq(0) | approved.eq(0))).any():
                raise ValueError(f"A positive {term} semester grade requires enrolled and approved units")
            if (grades.eq(0) & approved.gt(0)).any():
                raise ValueError(f"Approved {term} semester units require a positive grade")
            if self.ratios:
                # 0/0 means no enrolled units. Missing operands remain missing.
                ratio = approved / enrolled.replace(0, np.nan)
                frame[f"{term} sem approval ratio"] = ratio.mask(
                    enrolled.eq(0) & approved.eq(0), 0.0
                )
        if self.delta:
            if self.mode != "full":
                raise ValueError("Grade delta requires the full scenario")
            frame["grade delta"] = frame[unit("2nd", "grade")] - frame[unit("1st", "grade")]
        return frame


def preprocessing(mode, ratios, delta, encoding):
    names = raw_columns(mode) + derived_columns(mode, ratios, delta)
    encoded = ENCODINGS[encoding]
    codes = [c for c in FLAGS + NOMINAL if c not in encoded]
    numeric = [c for c in names if c not in codes + encoded]
    categories = make_pipeline(
        SimpleImputer(strategy="most_frequent", keep_empty_features=True),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    return ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", keep_empty_features=True), numeric),
        ("codes", SimpleImputer(strategy="most_frequent", keep_empty_features=True), codes),
        ("categories", categories, encoded),
    ], remainder="drop", verbose_feature_names_out=False)
