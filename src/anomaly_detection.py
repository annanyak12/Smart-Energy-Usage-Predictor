"""Personalised, explainable detection of unusual energy usage.

Independent of the forecasting model. Idea in plain words:
  1. Learn what is NORMAL for this household for each (weekday/weekend, hour) slot:
     the median power and the MAD (median absolute deviation, a robust spread).
  2. Compare the recent 5-minute median power with that slot's normal.
        robust_z = (observed - expected) / (1.4826 * MAD)
  3. Raise an alert only if robust_z stays above a threshold for several minutes in a row.
Labels are "unusual usage" / "sustained high usage" - NOT "confirmed wastage":
a legitimate appliance can cause the same pattern.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

SENSITIVITY_Z = {"low": 5.0, "medium": 3.5, "high": 2.5}   # lower threshold = more alerts


@dataclass
class AnomalyConfig:
    z_threshold: float = 3.5        # robust z above which a minute is "elevated"
    min_duration: int = 3           # consecutive elevated minutes -> "unusual usage"
    sustained_duration: int = 15    # consecutive elevated minutes -> "sustained high usage"
    smooth_window: int = 5          # trailing median window (minutes); uses past data only
    min_slot_obs: int = 100         # minimum history per (daytype, hour) slot to trust it
    mad_floor_kw: float = 0.05      # stops tiny MAD (very stable hours) from causing false alarms
    min_excess_kw: float = 0.3      # ignore deviations smaller than this even if z is large

    def validate(self) -> "AnomalyConfig":
        if not (np.isfinite(self.z_threshold) and 0.5 <= self.z_threshold <= 20):
            raise ValueError("z_threshold must be between 0.5 and 20.")
        if not (1 <= self.min_duration <= self.sustained_duration <= 1440):
            raise ValueError("Need 1 <= min_duration <= sustained_duration <= 1440 minutes.")
        if self.smooth_window < 1 or self.min_slot_obs < 10 or self.mad_floor_kw <= 0 or self.min_excess_kw < 0:
            raise ValueError("Invalid anomaly settings.")
        return self

    @classmethod
    def from_sensitivity(cls, level: str, **kw) -> "AnomalyConfig":
        if level not in SENSITIVITY_Z:
            raise ValueError(f"sensitivity must be one of {list(SENSITIVITY_Z)}")
        return cls(z_threshold=SENSITIVITY_Z[level], **kw).validate()


def _slot(index: pd.DatetimeIndex) -> list:
    """Grouping keys: (is_weekend 0/1, hour)."""
    return [pd.Index((index.dayofweek >= 5).astype(int), name="weekend"), pd.Index(index.hour, name="hour")]


def _slot_multi(index: pd.DatetimeIndex) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays(_slot(index))


def smooth(power: pd.Series, cfg: AnomalyConfig) -> pd.Series:
    """Trailing median: a single-minute spike (kettle) cannot trigger on its own."""
    return power.rolling(cfg.smooth_window, min_periods=cfg.smooth_window).median()


def _stats(sm: pd.Series, keep: pd.Series | None) -> pd.DataFrame:
    s = sm if keep is None else sm[keep]
    s = s.dropna()
    g = s.groupby(_slot(s.index))
    med = g.median()
    mad = (s - med.reindex(_slot_multi(s.index)).values).abs().groupby(_slot(s.index)).median()
    return pd.DataFrame({"median_kw": med, "mad_kw": mad, "n": g.size()})


def fit_baseline(power: pd.Series, cfg: AnomalyConfig | None = None) -> pd.DataFrame:
    """Learn normal behaviour from HISTORY ONLY (pass training-period data).

    Two passes: first estimate, flag elevated minutes, then re-estimate WITHOUT them so
    abnormal periods do not pull the 'normal' upward.
    """
    cfg = (cfg or AnomalyConfig()).validate()
    sm = smooth(power, cfg)
    b1 = _stats(sm, None)
    b1 = b1[b1["n"] >= cfg.min_slot_obs]
    z1 = _robust_z(sm, b1, cfg)["z"]
    b2 = _stats(sm, ~(z1 > cfg.z_threshold).fillna(False))
    b2 = b2[b2["n"] >= cfg.min_slot_obs]
    if b2.empty:
        raise ValueError("Not enough history to learn a baseline (need >= min_slot_obs minutes per hour slot).")
    return b2


def _robust_z(sm: pd.Series, base: pd.DataFrame, cfg: AnomalyConfig) -> pd.DataFrame:
    idx = _slot_multi(sm.index)
    med = base["median_kw"].reindex(idx).values
    mad = base["mad_kw"].reindex(idx).values
    scale = np.maximum(1.4826 * mad, cfg.mad_floor_kw)
    scale = np.where(np.isnan(med), np.nan, scale)
    z = (sm.values - med) / scale
    return pd.DataFrame({"observed_kw": sm.values, "expected_kw": med, "scale_kw": scale, "z": z}, index=sm.index)


def score(power: pd.Series, baseline: pd.DataFrame, cfg: AnomalyConfig | None = None) -> pd.DataFrame:
    """Per-minute status. Missing data or unknown slots -> 'insufficient_data' and break runs."""
    cfg = (cfg or AnomalyConfig()).validate()
    out = _robust_z(smooth(power, cfg), baseline, cfg)
    valid = out["z"].notna()
    out["excess_kw"] = (out["observed_kw"] - out["expected_kw"]).clip(lower=0)
    flag = valid & (out["z"] > cfg.z_threshold) & (out["excess_kw"] >= cfg.min_excess_kw)
    run_id = (flag != flag.shift(fill_value=False)).cumsum()
    out["run_minutes"] = flag.groupby(run_id).cumsum().where(flag, 0).astype(int)
    # a missing/unknown minute ends any run (conservative: no alert is carried across a data gap)
    out["status"] = np.select(
        [~valid, out["run_minutes"] >= cfg.sustained_duration, out["run_minutes"] >= cfg.min_duration],
        ["insufficient_data", "sustained_high_usage", "unusual_usage"], default="normal")
    out["elevated"] = flag
    return out


def severity_from_z(peak_z: float) -> str:
    """Severity = how far above the household's usual level (NOT a probability of wastage)."""
    return "High" if peak_z >= 8 else "Medium" if peak_z >= 5 else "Low"


SEVERITY_MEANING = {
    "Low": "Peak robust-z below 5: moderately above this household's usual level for this hour.",
    "Medium": "Peak robust-z 5-8: clearly above the usual level for this hour.",
    "High": "Peak robust-z 8 or more: far above the usual level for this hour.",
}


def extract_events(scored: pd.DataFrame, cfg: AnomalyConfig | None = None,
                   df: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per alert episode (consecutive elevated minutes lasting >= min_duration)."""
    cfg = (cfg or AnomalyConfig()).validate()
    flag = scored["elevated"]
    run_id = (flag != flag.shift(fill_value=False)).cumsum()
    rows = []
    for _, seg in scored[flag].groupby(run_id[flag]):
        if len(seg) < cfg.min_duration:
            continue
        # contiguous minutes by construction (the grid is regular), so dt = 1 min each
        excess_kwh = float(seg["excess_kw"].sum() / 60.0)
        ev = {
            "start": seg.index[0], "end": seg.index[-1], "duration_min": int(len(seg)),
            "type": "sustained_high_usage" if len(seg) >= cfg.sustained_duration else "unusual_usage",
            "mean_observed_kw": float(seg["observed_kw"].mean()),
            "mean_expected_kw": float(seg["expected_kw"].mean()),
            "mean_excess_kw": float(seg["excess_kw"].mean()),
            "deviation_pct": float((seg["observed_kw"].sum() / seg["expected_kw"].sum() - 1) * 100),
            "peak_z": float(seg["z"].max()),
            "excess_kwh": excess_kwh,
        }
        ev["severity"] = severity_from_z(ev["peak_z"])
        if df is not None:   # sub-meter evidence (Wh over the episode)
            part = df.loc[seg.index[0]:seg.index[-1]]
            tot = float(part["Global_active_power"].sum() * 1000 / 60)
            sm = {f"sub{i}_wh": float(part[f"Sub_metering_{i}"].sum()) for i in (1, 2, 3)}
            ev.update(sm)
            ev["total_active_wh"] = tot
            ev["unmetered_wh"] = max(tot - sum(sm.values()), 0.0)
        rows.append(ev)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- DC prototype
def calibrate_prototype(power_w: pd.Series, n_calibration: int = 300) -> dict:
    """Prototype mode: learn the fan's own normal from its first n readings (no household data)."""
    p = power_w.dropna()
    if len(p) < n_calibration:
        raise ValueError(f"Need at least {n_calibration} valid prototype readings to calibrate (have {len(p)}).")
    c = p.iloc[:n_calibration]
    med = float(c.median())
    mad = float((c - med).abs().median())
    return {"median_w": med, "scale_w": max(1.4826 * mad, 0.02), "n": n_calibration}


def score_prototype(power_w: pd.Series, calib: dict, z_threshold: float = 4.0, min_consecutive: int = 5) -> pd.DataFrame:
    z = (power_w - calib["median_w"]) / calib["scale_w"]
    flag = z.abs() > z_threshold
    run_id = (flag != flag.shift(fill_value=False)).cumsum()
    run = flag.groupby(run_id).cumsum().where(flag, 0)
    return pd.DataFrame({"power_w": power_w, "z": z, "run": run.astype(int),
                         "status": np.where(run >= min_consecutive, "unusual_prototype_power", "normal")}, index=power_w.index)


def config_dict(cfg: AnomalyConfig) -> dict:
    return asdict(cfg)
