from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import fan_prediction as fp
from src.feature_engineering import FEATURE_COLUMNS


def test_measured_energy_uses_trapezoidal_integration_and_skips_long_gaps():
    idx = pd.to_datetime([
        "2026-01-01 00:00:00",
        "2026-01-01 00:00:01",
        "2026-01-01 00:00:20",  # gap > 5 s: do not integrate
        "2026-01-01 00:00:21",
    ])
    d = pd.DataFrame({"power_W": [10.0, 20.0, 100.0, 100.0]}, index=idx)
    expected = (15.0 + 100.0) / 3600.0
    assert fp.integrate_measured_energy(d) == pytest.approx(expected)


def _realistic_minute_readings(power_w: float) -> pd.DataFrame:
    # 62 minutes of 1 Hz samples -> 61 completed minute bins plus one open minute.
    idx = pd.date_range("2026-01-05 12:00:00", periods=62 * 60, freq="s")
    return pd.DataFrame({
        "power_W": np.full(len(idx), power_w, dtype=float),
        "bus_V": 12.0,
        "current_mA": power_w / 12.0 * 1000.0,
        "source": "wifi",
    }, index=idx)


def test_adapter_calls_existing_household_artifact_and_live_power_changes_input(monkeypatch):
    calls = []

    class HistGradientBoostingRegressor:
        def predict(self, X):
            calls.append(X.copy())
            # Test double only: returns a value dependent on the model input.
            return X["gap_now"].to_numpy() * 1000.0

    metadata = {
        "is_demo_sample_model": False,
        "selected_model": "hist_gradient_boosting",
        "model_file": "model.joblib",
        "feature_columns": FEATURE_COLUMNS,
        "horizon_minutes": 5,
        "target": "Energy (Wh) in the 5 minutes AFTER the prediction minute",
    }
    monkeypatch.setattr(fp, "load_artifacts",
                        lambda demo=False: (HistGradientBoostingRegressor(), metadata))
    monkeypatch.setattr(fp, "household_reference_features", lambda ts, clean_path:
        {c: (230.0 if c == "Voltage" else 4.0) for c in fp.REFERENCE_COLUMNS})

    engine = fp.FanPredictionEngine()
    first = _realistic_minute_readings(3.0)
    second = _realistic_minute_readings(6.0)
    now = first.index[-1] + pd.Timedelta(seconds=1)

    result_a = engine.predict(first, now=now)
    result_b = engine.predict(second, now=now)

    assert len(calls) == 2
    assert list(calls[0].columns) == FEATURE_COLUMNS
    assert calls[0].dtypes.astype(str).eq("float32").all()
    assert result_a["feature_row"]["gap_now"] == pytest.approx(0.003)
    assert result_b["feature_row"]["gap_now"] == pytest.approx(0.006)
    assert result_a["predicted_energy_wh"] != result_b["predicted_energy_wh"]
    assert result_a["model_path"].endswith("model.joblib")


def test_minute_history_refuses_incomplete_or_gapped_history():
    short = _realistic_minute_readings(3.0).iloc[:30 * 60]
    with pytest.raises(fp.FanPredictionError, match="warm-up"):
        fp.minute_power_history(short)

    full = _realistic_minute_readings(3.0)
    # Remove all samples from one completed minute.
    gap = full.drop(full.index[(10 * 60):(11 * 60)])
    with pytest.raises(fp.FanPredictionError, match="gaps"):
        fp.minute_power_history(gap)


def test_saved_household_hist_gradient_boosting_artifact_is_invoked(monkeypatch):
    """Integration check: exercise the real saved model, not the test double above."""
    from src import config as C

    if not (C.MODELS_DIR / "model.joblib").exists():
        pytest.skip("Full household model artifact is not present in this checkout.")

    monkeypatch.setattr(
        fp,
        "household_reference_features",
        lambda ts, clean_path: {
            c: (230.0 if c == "Voltage" else 4.0) for c in fp.REFERENCE_COLUMNS
        },
    )
    engine = fp.FanPredictionEngine()
    readings = _realistic_minute_readings(3.0)
    result = engine.predict(readings, now=readings.index[-1] + pd.Timedelta(seconds=1))

    assert engine.model.__class__.__name__ == "HistGradientBoostingRegressor"
    assert result["model_path"].endswith("model.joblib")
    assert len(result["feature_row"]) == len(FEATURE_COLUMNS) == 41
    assert result["feature_row"]["gap_now"] == pytest.approx(0.003)
    assert np.isfinite(result["predicted_energy_wh"])
    assert result["horizon_minutes"] == 5
