"""Target construction, leakage-safe features and chronological splitting.

Prediction time t = the minute whose reading has just been completed.
  * Features use readings at times <= t only.
  * Target = energy used in minutes t+1 ... t+5 (current reading NOT included):
        target_Wh = sum(Global_active_power[t+1..t+5], kW) * 1000 / 60
    because each reading is a 1-minute average power in kW:  kW * (1/60 h) * 1000 = Wh.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

P = C.POWER_COL
LAGS = (1, 2, 3, 5, 10, 15, 30, 60)
WINDOWS = (5, 15, 60)
EXTRA_NUMERIC = ["Voltage", "Global_intensity", "Global_reactive_power",
                 "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]


def _check_regular(df: pd.DataFrame) -> None:
    if not isinstance(df.index, pd.DatetimeIndex) or len(df) < 2:
        raise ValueError("Expected a DatetimeIndex frame.")
    steps = np.unique(np.diff(df.index.values).astype("timedelta64[s]").astype(int))
    if len(steps) != 1 or steps[0] != C.SAMPLE_SECONDS:
        raise ValueError("Index must be an exact 1-minute grid (use data_preprocessing.clean).")
    for c in [P] + EXTRA_NUMERIC:
        if c not in df.columns:
            raise ValueError(f"Missing column: {c}")


def make_target(df: pd.DataFrame, horizon: int = C.HORIZON_MIN) -> pd.Series:
    """Energy (Wh) over the next `horizon` minutes; NaN unless all readings are valid."""
    _check_regular(df)
    s = df[P].astype("float64")
    # rolling(h).sum() at row i covers rows i-h+1..i ; shifting by -h moves the
    # window to t+1..t+h. min_periods=h => any NaN inside makes the target NaN.
    out = s.rolling(horizon, min_periods=horizon).sum().shift(-horizon) * 1000.0 / 60.0
    out.name = "target_wh_next5"
    return out


def feature_names() -> list[str]:
    names = [f"gap_lag{k}" for k in LAGS]
    names.append("gap_now")
    for w in WINDOWS:
        names += [f"gap_roll{w}_{s}" for s in ("mean", "median", "std", "min", "max")]
    names += ["trend_mean5_minus_mean15", "trend_mean15_minus_mean60", "diff_1min", "cv_roll15"]
    names += ["minute_of_day_sin", "minute_of_day_cos", "day_of_week", "is_weekend"]
    names += EXTRA_NUMERIC + [f"{c}_roll5_mean" for c in ("Sub_metering_1", "Sub_metering_2", "Sub_metering_3")]
    return names


FEATURE_COLUMNS = feature_names()


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """All features at every minute. A row is NaN-free only if its whole history window is valid."""
    _check_regular(df)
    g = df[P].astype("float64")
    f: dict[str, pd.Series] = {}
    for k in LAGS:
        f[f"gap_lag{k}"] = g.shift(k)
    f["gap_now"] = g
    for w in WINDOWS:
        r = g.rolling(w, min_periods=w)          # window ends at t (inclusive): past + present only
        f[f"gap_roll{w}_mean"] = r.mean()
        f[f"gap_roll{w}_median"] = r.median()
        f[f"gap_roll{w}_std"] = r.std()
        f[f"gap_roll{w}_min"] = r.min()
        f[f"gap_roll{w}_max"] = r.max()
    f["trend_mean5_minus_mean15"] = f["gap_roll5_mean"] - f["gap_roll15_mean"]
    f["trend_mean15_minus_mean60"] = f["gap_roll15_mean"] - f["gap_roll60_mean"]
    f["diff_1min"] = g - g.shift(1)
    f["cv_roll15"] = f["gap_roll15_std"] / f["gap_roll15_mean"].clip(lower=0.05)
    mod = df.index.hour * 60 + df.index.minute
    f["minute_of_day_sin"] = pd.Series(np.sin(2 * np.pi * mod / 1440), index=df.index)
    f["minute_of_day_cos"] = pd.Series(np.cos(2 * np.pi * mod / 1440), index=df.index)
    f["day_of_week"] = pd.Series(df.index.dayofweek, index=df.index, dtype="float64")
    f["is_weekend"] = (f["day_of_week"] >= 5).astype("float64")
    for c in EXTRA_NUMERIC:
        f[c] = df[c].astype("float64")
    for c in ("Sub_metering_1", "Sub_metering_2", "Sub_metering_3"):
        f[f"{c}_roll5_mean"] = df[c].astype("float64").rolling(5, min_periods=5).mean()
    X = pd.DataFrame(f, index=df.index)[FEATURE_COLUMNS]
    return X.astype("float32")


def make_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Rows with complete features AND a complete target window."""
    X = build_features(df)
    y = make_target(df)
    ok = X.notna().all(axis=1) & y.notna()
    info = {"grid_rows": int(len(df)), "usable_rows": int(ok.sum()),
            "dropped_incomplete_feature_or_target_window": int((~ok).sum())}
    return X[ok], y[ok].astype("float32"), info


def chronological_split(index: pd.DatetimeIndex, fractions=C.SPLIT_FRACTIONS,
                        purge_minutes: int = C.HORIZON_MIN) -> dict[str, np.ndarray]:
    """Boolean masks for train/val/test by time, with a purge gap.

    A training row at time t has a target that looks up to t+5. Rows within
    `purge_minutes` before a boundary are removed so that no training target
    window overlaps the next period. Test rows are only used for the final report.
    """
    if abs(sum(fractions) - 1) > 1e-9:
        raise ValueError("Split fractions must sum to 1.")
    if not index.is_monotonic_increasing:
        raise ValueError("Index must be sorted chronologically.")
    n = len(index)
    t1 = index[int(n * fractions[0])]
    t2 = index[int(n * (fractions[0] + fractions[1]))]
    gap = pd.Timedelta(minutes=purge_minutes)
    return {
        "train": np.asarray(index < t1 - gap),
        "val": np.asarray((index >= t1) & (index < t2 - gap)),
        "test": np.asarray(index >= t2),
        "boundaries": (t1, t2),
    }
