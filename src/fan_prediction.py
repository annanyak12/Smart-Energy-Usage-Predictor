"""Experimental live-fan adapter for the EXISTING household HistGradientBoosting model.

No estimator is trained or saved here.  The original household artifact is loaded via
src.inference.load_artifacts(False), and its exact feature order is enforced.

The model's 41 inputs describe a whole household.  INA219 cannot measure most of them.
We therefore:
  * derive the household active-power history features from measured fan W -> kW;
  * use a transparent training-only, hour/weekend median reference profile for the
    nine unavailable household electrical/sub-meter features;
  * never pretend the reference values are live sensor measurements.

This creates a hybrid, out-of-domain input. A resulting five-minute Wh value is
experimental and is NOT a validated fan forecast.
"""
from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config as C
from .feature_engineering import build_features
from .inference import load_artifacts, predict_features

logger = logging.getLogger(__name__)

HISTORY_MINUTES = 61
MIN_SAMPLES_PER_MINUTE = 30
MAX_SAMPLE_GAP_SECONDS = 5.0
STALE_AFTER_SECONDS = 10.0
REFERENCE_COLUMNS = [
    "Voltage", "Global_intensity", "Global_reactive_power",
    "Sub_metering_1", "Sub_metering_2", "Sub_metering_3",
    "Sub_metering_1_roll5_mean", "Sub_metering_2_roll5_mean",
    "Sub_metering_3_roll5_mean",
]
SUB_METER_COLUMNS = ("Sub_metering_1", "Sub_metering_2", "Sub_metering_3")


class FanPredictionError(RuntimeError):
    """A safe refusal to predict when the live input cannot be justified."""


def integrate_measured_energy(readings: pd.DataFrame,
                              max_gap_seconds: float = MAX_SAMPLE_GAP_SECONDS) -> float:
    """Integrate measured power over valid adjacent sample intervals, returning Wh.

    Long gaps are excluded rather than silently assuming the last power persisted.
    Trapezoidal integration handles changing power between samples.
    """
    if readings is None or readings.empty or "power_W" not in readings:
        return 0.0
    d = readings[["power_W"]].copy()
    d.index = pd.to_datetime(d.index)
    d["power_W"] = pd.to_numeric(d["power_W"], errors="coerce")
    d = d[~d.index.isna()].dropna().sort_index()
    d = d[np.isfinite(d["power_W"]) & (d["power_W"] >= 0)]
    if len(d) < 2:
        return 0.0
    # Work in epoch seconds; only integrate adjacent points with a plausible cadence.
    seconds = d.index.asi8.astype("float64") / 1e9
    power = d["power_W"].to_numpy(dtype="float64")
    dt = np.diff(seconds)
    valid = (dt > 0) & (dt <= max_gap_seconds)
    segment_wh = ((power[:-1] + power[1:]) * 0.5) * dt / 3600.0
    return float(segment_wh[valid].sum())


@lru_cache(maxsize=2)
def _load_reference_profile(clean_path: str, metadata_path: str) -> pd.DataFrame:
    """Build training-only medians for household-only inputs, grouped by hour/weekend."""
    clean = Path(clean_path)
    metadata = Path(metadata_path)
    if not clean.exists():
        raise FanPredictionError(
            f"Household reference data is missing: {clean}. Cannot construct defensible "
            "values for household-only features; refusing to predict."
        )
    if not metadata.exists():
        raise FanPredictionError(f"Household model metadata is missing: {metadata}.")
    meta = json.loads(metadata.read_text(encoding="utf-8"))
    validation_boundary = pd.Timestamp(meta["split_boundaries"][0])
    boundary = validation_boundary - pd.Timedelta(minutes=C.HORIZON_MIN)
    df = pd.read_parquet(clean)
    if not isinstance(df.index, pd.DatetimeIndex):
        raise FanPredictionError("Processed household data must have a DatetimeIndex.")
    df = df.loc[df.index < boundary].copy()  # exact training mask; excludes the purge gap too
    needed = ["Voltage", "Global_intensity", "Global_reactive_power", *SUB_METER_COLUMNS]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise FanPredictionError(f"Household training data lacks reference columns: {missing}")
    df = df[needed].apply(pd.to_numeric, errors="coerce")
    for c in SUB_METER_COLUMNS:
        df[f"{c}_roll5_mean"] = df[c].rolling(5, min_periods=5).mean()
    df["hour"] = df.index.hour
    df["is_weekend"] = (df.index.dayofweek >= 5).astype("int8")
    cols = REFERENCE_COLUMNS
    profile = df.groupby(["hour", "is_weekend"], observed=True)[cols].median()
    profile = profile.replace([np.inf, -np.inf], np.nan)
    if profile.dropna(how="all").empty:
        raise FanPredictionError("No usable household training reference profile could be built.")
    logger.info("Built fan adaptation reference profile from household training rows before %s", boundary)
    return profile


def household_reference_features(ts: pd.Timestamp, clean_path: Path = C.CLEAN_FILE,
                                 metadata_path: Path | None = None) -> dict[str, float]:
    """Return the matching hour/weekend median profile; never use live fan values as household proxies."""
    metadata_path = metadata_path or (C.MODELS_DIR / "model_metadata.json")
    profile = _load_reference_profile(str(clean_path), str(metadata_path))
    key = (int(ts.hour), int(ts.dayofweek >= 5))
    if key in profile.index:
        row = profile.loc[key]
    else:
        # Defensible fallback: same weekend class, then all training rows.
        subset = profile.xs(key[1], level="is_weekend") if key[1] in profile.index.get_level_values("is_weekend") else profile
        row = subset.median(numeric_only=True)
    row = row.fillna(profile.median(numeric_only=True))
    missing = [c for c in REFERENCE_COLUMNS if c not in row.index or not np.isfinite(float(row[c]))]
    if missing:
        raise FanPredictionError(f"Cannot fill household reference features defensibly: {missing}")
    return {c: float(row[c]) for c in REFERENCE_COLUMNS}


def minute_power_history(readings: pd.DataFrame) -> pd.Series:
    """Create completed one-minute mean-power readings from approximately 1 Hz samples."""
    if readings is None or readings.empty:
        raise FanPredictionError("No live fan readings have arrived.")
    d = readings.copy()
    d.index = pd.to_datetime(d.index)
    d["power_W"] = pd.to_numeric(d["power_W"], errors="coerce")
    d = d[~d.index.isna()].dropna(subset=["power_W"]).sort_index()
    d = d[np.isfinite(d["power_W"]) & (d["power_W"] >= 0)]
    if d.empty:
        raise FanPredictionError("No finite, non-negative fan power readings are available.")
    # The currently-open minute is incomplete. Predict at the end of the last completed minute.
    current_minute = d.index[-1].floor("min")
    minute = d["power_W"].resample("1min").agg(["mean", "count"])
    minute = minute.loc[minute.index < current_minute]
    if len(minute) < HISTORY_MINUTES:
        raise FanPredictionError(
            f"Model warm-up: need {HISTORY_MINUTES} completed minutes; currently have {len(minute)}."
        )
    hist = minute.tail(HISTORY_MINUTES)
    expected = pd.date_range(end=hist.index[-1], periods=HISTORY_MINUTES, freq="1min")
    if not hist.index.equals(expected) or (hist["count"] < MIN_SAMPLES_PER_MINUTE).any():
        raise FanPredictionError(
            f"The 61-minute fan history has gaps or incomplete minutes; each minute needs "
            f"at least {MIN_SAMPLES_PER_MINUTE} samples."
        )
    return hist["mean"].astype("float64")


class FanPredictionEngine:
    """Calls the saved household HistGradientBoostingRegressor for each valid live forecast."""

    def __init__(self, clean_path: Path = C.CLEAN_FILE, stale_after_seconds: float = STALE_AFTER_SECONDS):
        self.clean_path = Path(clean_path)
        self.stale_after_seconds = float(stale_after_seconds)
        if not np.isfinite(self.stale_after_seconds) or self.stale_after_seconds <= 0:
            raise ValueError("stale_after_seconds must be a positive finite number")
        self.model, self.meta = load_artifacts(demo=False)  # always models/model.joblib
        if self.meta.get("is_demo_sample_model") is not False:
            raise FanPredictionError("Fan inference requires the full household model, not the demo artifact.")
        if self.meta.get("selected_model") != "hist_gradient_boosting":
            raise FanPredictionError("The saved full household artifact is not the expected HistGradientBoosting model.")
        if self.meta.get("model_file") != "model.joblib":
            raise FanPredictionError("Unexpected model artifact path; refusing to load a different estimator.")
        if self.model.__class__.__name__ != "HistGradientBoostingRegressor":
            raise FanPredictionError(
                f"Artifact class is {self.model.__class__.__name__}, not HistGradientBoostingRegressor."
            )
        self.model_path = C.MODELS_DIR / "model.joblib"
        logger.info("Loaded existing household model artifact: %s", self.model_path)

    def predict(self, readings: pd.DataFrame, now: pd.Timestamp | None = None) -> dict[str, Any]:
        """Adapt recent Wi-Fi/serial readings and call the existing model exactly once."""
        if "source" in readings.columns and (readings["source"].astype(str) == "demo").any():
            raise FanPredictionError("SIMULATED demo readings are excluded from fan-model inference.")
        age = reading_age_seconds(readings, now=now)
        if age is not None and age > self.stale_after_seconds:
            raise FanPredictionError(
                f"Sensor data is stale ({age:.1f} s old; limit {self.stale_after_seconds:.0f} s). "
                "Prediction is paused until fresh readings arrive."
            )
        history = minute_power_history(readings)
        ts = pd.Timestamp(history.index[-1])
        latest = readings.iloc[-1]
        live_voltage_v = float(latest["bus_V"])
        live_current_a = float(latest["current_mA"]) / 1000.0
        live_power_w = float(latest["power_W"])
        live_power_kw = live_power_w / 1000.0
        logger.info(
            "Normalized latest fan sensor values: voltage=%.4f V, current=%.6f A, power=%.6f W (%.9f kW)",
            live_voltage_v, live_current_a, live_power_w, live_power_kw
        )
        ref = household_reference_features(ts, self.clean_path)
        # build_features is the same existing feature engineering used during training.
        frame = pd.DataFrame(index=history.index)
        frame[C.POWER_COL] = history.to_numpy(dtype="float64") / 1000.0  # W -> kW
        for col in REFERENCE_COLUMNS:
            # These are historical household reference values, NOT live fan sensor readings.
            if col.endswith("_roll5_mean"):
                continue
            frame[col] = ref[col]
        # build_features computes the three sub-meter 5-minute rolling means itself.
        X_all = build_features(frame)
        X = X_all.iloc[[-1]].copy()
        # The household sub-meter rolling means are also unavailable from INA219;
        # use their own training-profile medians rather than silently recomputing
        # or zero-filling them from a single fan circuit.
        for col in ("Sub_metering_1_roll5_mean", "Sub_metering_2_roll5_mean",
                    "Sub_metering_3_roll5_mean"):
            X.loc[:, col] = np.float32(ref[col])
        expected = list(self.meta["feature_columns"])
        if X.columns.tolist() != expected:
            raise FanPredictionError("Adapted feature names/order do not exactly match model metadata.")
        if X.isna().any().any() or not np.isfinite(X.to_numpy(dtype="float64")).all():
            raise FanPredictionError("Adapted model input contains missing or non-finite values.")
        if X.dtypes.astype(str).unique().tolist() != ["float32"]:
            X = X.astype("float32")
        logger.info("Adapted live fan model input at %s: %s", ts.isoformat(), X.iloc[0].to_dict())
        logger.info("Calling existing model artifact %s (target=%s)", self.model_path, self.meta["target"])
        prediction = float(predict_features(self.model, self.meta, X)[0])
        predicted_at = pd.Timestamp.now(tz=ts.tz) if ts.tz is not None else pd.Timestamp.now()
        logger.info("Existing household model prediction: %.6f Wh; prediction timestamp=%s",
                    prediction, predicted_at.isoformat())
        return {
            "predicted_energy_wh": prediction,
            "feature_timestamp": ts,
            "prediction_timestamp": predicted_at,
            "model_path": str(self.model_path),
            "feature_row": X.iloc[0].to_dict(),
            "reference_strategy": "training-only median by hour and weekend for household-only features",
            "horizon_minutes": int(self.meta.get("horizon_minutes", 5)),
            "target": self.meta.get("target"),
            "live_measurements": {
                "voltage_V": live_voltage_v,
                "current_A": live_current_a,
                "power_W": live_power_w,
                "power_kW": live_power_kw,
            },
        }


def reading_age_seconds(readings: pd.DataFrame, now: pd.Timestamp | None = None) -> float | None:
    if readings is None or readings.empty:
        return None
    ts = pd.Timestamp(readings.index[-1])
    current = pd.Timestamp.now(tz=ts.tz) if now is None and ts.tz is not None else (
        pd.Timestamp.now() if now is None else pd.Timestamp(now)
    )
    if ts.tz is not None and current.tz is None:
        current = current.tz_localize(ts.tz)
    if ts.tz is None and current.tz is not None:
        current = current.tz_localize(None)
    return max(0.0, float((current - ts).total_seconds()))
