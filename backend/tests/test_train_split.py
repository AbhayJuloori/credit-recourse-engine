"""Preprocessing is fit after the split, on train + val rows only."""

import numpy as np
import pandas as pd

from backend.scripts.train import split_and_fit


def _frame(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "AMT_INCOME": rng.normal(100, 10, n),
        "CODE": rng.choice(list("ABCD"), n),
    })
    y = pd.Series(rng.integers(0, 2, n))
    return X, y


def test_splits_are_disjoint_and_cover_every_row():
    X, y = _frame()
    parts = split_and_fit(X, y)
    idx = [set(parts[k][0].index) for k in ("train", "val", "cal", "test")]
    assert sum(map(len, idx)) == len(X)
    assert all(not (a & b) for i, a in enumerate(idx) for b in idx[i + 1:])
    assert abs(len(idx[3]) / len(X) - 0.15) < 0.01 and abs(len(idx[2]) / len(X) - 0.15) < 0.01


def test_stats_and_encoders_never_see_calibration_or_test_rows():
    X, y = _frame()
    parts = split_and_fit(X, y)
    fit_idx = parts["train"][0].index.union(parts["val"][0].index)
    held_idx = parts["cal"][0].index.union(parts["test"][0].index)
    # a category that exists only in held-out rows must not reach the encoder
    X.loc[held_idx[:5], "CODE"] = "ONLY_HELD_OUT"
    X.loc[held_idx[:5], "AMT_INCOME"] = 1e9
    parts = split_and_fit(X, y)
    assert "ONLY_HELD_OUT" not in parts["encoders"]["CODE"].classes_
    assert parts["feature_stats"]["max"]["AMT_INCOME"] < 1e9
    assert np.isclose(parts["feature_stats"]["mean"]["AMT_INCOME"], X.loc[fit_idx, "AMT_INCOME"].mean())
    # unseen categories become missing rather than raising
    held = pd.concat([parts["cal"][0], parts["test"][0]])
    assert held.loc[held_idx[:5], "CODE"].isna().all()
