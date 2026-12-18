import numpy as np
import pandas as pd
import pytest
from src import config as C
from src.feature_engineering import (FEATURE_COLUMNS, build_features, chronological_split, make_dataset, make_target)


def _frame(vals):
    idx = pd.date_range("2024-01-01", periods=len(vals), freq="min")
    d = pd.DataFrame({"Global_active_power": vals}, index=idx)
    for c in ["Voltage", "Global_intensity", "Global_reactive_power", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]:
        d[c] = 1.0
    return d


def test_target_formula_and_alignment():
    d = _frame([1, 2, 3, 4, 5, 6, 7, 8, 9, 10.0])
    y = make_target(d)
    # t=0 -> readings at t+1..t+5 = 2+3+4+5+6 = 20 kW-min -> 20*1000/60 Wh
    assert y.iloc[0] == pytest.approx(20 * 1000 / 60)
    assert y.iloc[4] == pytest.approx((6 + 7 + 8 + 9 + 10) * 1000 / 60)
    assert y.iloc[5:].isna().all()          # incomplete future window removed


def test_target_nan_if_any_future_reading_missing():
    d = _frame([1.0] * 12); d.iloc[4, 0] = np.nan
    y = make_target(d)
    assert y.iloc[0:4].isna().all()          # windows t+1..t+5 that contain the missing minute (rows 0-3)
    assert y.iloc[4] == pytest.approx(5 * 1000 / 60)   # window 5..9 is complete again


def test_irregular_index_rejected():
    d = _frame(list(range(10)))
    d = d.drop(d.index[3])
    with pytest.raises(ValueError):
        make_target(d)


def test_features_use_no_future_data(synth):
    """Changing every reading AFTER time t must not change the features at t."""
    t = synth.index[10000]
    a = build_features(synth).loc[t]
    s2 = synth.copy(); s2.loc[s2.index > t] = 999.0
    b = build_features(s2).loc[t]
    pd.testing.assert_series_equal(a, b)


def test_feature_order_and_no_target_in_features(synth):
    X, y, info = make_dataset(synth)
    assert list(X.columns) == FEATURE_COLUMNS
    assert not X.isna().any().any() and not y.isna().any()
    assert not any("target" in c for c in X.columns)
    assert info["dropped_incomplete_feature_or_target_window"] > 0     # the missing block was removed, not imputed


def test_chronological_split_no_overlap(synth):
    X, y, _ = make_dataset(synth)
    sp = chronological_split(X.index)
    tr, va, te = X.index[sp["train"]], X.index[sp["val"]], X.index[sp["test"]]
    assert tr.max() + pd.Timedelta(minutes=C.HORIZON_MIN) < va.min()      # train targets end before val starts
    assert va.max() + pd.Timedelta(minutes=C.HORIZON_MIN) < te.min()
    assert not (set(tr) & set(va)) and not (set(va) & set(te))


def test_split_requires_sorted():
    idx = pd.DatetimeIndex(["2024-01-02", "2024-01-01"])
    with pytest.raises(ValueError):
        chronological_split(idx)
