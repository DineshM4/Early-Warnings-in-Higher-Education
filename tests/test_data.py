import numpy as np
import pandas as pd
import pytest

from data_quality import DATA_PATH, clean_data, load_clean_data, load_raw_data
from features import raw_columns
from model import digest, folds_for, load, positions_digest


def test_repository_data_and_historical_split():
    assert digest(DATA_PATH) == "3ef126de5cefff26eb11fbb4237f1a1401cb64b488e2f1d598c23cedeb4c45ae"
    frame, audit = load_clean_data()
    assert frame.shape == (4424, 37)
    assert set(frame) == {*raw_columns("full"), "Target"}
    assert audit["raw_audit"]["dirty_column_names"] == ["Daytime/evening attendance\t"]
    assert audit["raw_audit"]["missing_cells"] == audit["raw_audit"]["duplicate_rows"] == 0
    assert frame.Target.value_counts().to_dict() == {"Dropout": 1421, "Enrolled": 794, "Graduate": 2209}
    X, test, y, labels = load()
    assert positions_digest(test.index) == "ed2415f01f99ae5e09c7bb596b94edbb943cabd06d12c56ac0acb074ff2ed6bb"
    assert labels.value_counts().sort_index().tolist() == [284, 159, 442]
    assert X.index.intersection(test.index).empty
    assert X.index.union(test.index).equals(frame.index)
    folds = folds_for(X, y)
    assert len(folds) == 5
    assert sorted(np.concatenate([valid for _, valid in folds])) == list(range(len(X)))
    for train, valid in folds:
        assert not set(train) & set(valid)
        assert set(y.iloc[valid]) == {0, 1, 2}


def test_csv_header_is_checked_before_pandas_renames_duplicates(tmp_path):
    path = tmp_path / "sample.csv"
    for header in ('Course;Course', 'Course;" Course\t"'):
        path.write_text(f"{header};Target\n12345;171;Graduate\n", encoding="utf-8-sig")
        with pytest.raises(ValueError, match="Duplicate"):
            load_raw_data(path)
    path.write_text('"Course;code";Course;Target\n1;171;Graduate\n')
    assert load_raw_data(path).columns.tolist() == ["Course;code", "Course", "Target"]


def test_cleanup_is_row_local():
    raw = pd.DataFrame({" x ": ["2", "2", None], "Target": [" Enrolled ", "Enrolled", "Graduate"]})
    frame, _ = clean_data(raw)
    assert len(frame) == 2 and frame.x.isna().sum() == 1
    assert frame.Target.tolist() == ["Enrolled", "Graduate"]
    for label in (None, " ", "unknown"):
        with pytest.raises(ValueError, match="target"):
            clean_data(raw.assign(Target=label))
    with pytest.raises(ValueError, match="malformed"):
        clean_data(raw.assign(x2="bad code"))
