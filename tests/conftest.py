import numpy as np
import pandas as pd
import pytest

from features import raw_columns, unit


@pytest.fixture
def students():
    """Enough rows for all three classes in every training and validation fold."""
    n = 60
    rng = np.random.default_rng(42)
    X = pd.DataFrame(0.0, index=range(n), columns=raw_columns("full"))
    y = pd.Series(np.arange(n) % 3)
    X["Age at enrollment"] = rng.integers(17, 45, size=n).astype(float)
    X["Course"] = rng.choice([33.0, 171.0], size=n)
    for term in ("1st", "2nd"):
        X[unit(term, "grade")] = y * 5.0 + rng.uniform(1, 6, size=n)
        X[unit(term, "enrolled")] = 6.0
        X[unit(term, "approved")] = y * 2.0 + rng.integers(0, 3, size=n)
    return X, y
