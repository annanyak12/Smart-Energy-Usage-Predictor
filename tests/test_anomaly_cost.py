import numpy as np
import pandas as pd
import pytest
from src import energy_cost as EC
from src.anomaly_detection import AnomalyConfig, extract_events, fit_baseline, score, calibrate_prototype, score_prototype
from src.explainability import explain_event


def test_cost_units():
    assert EC.projected_excess(500, 2, 10)["excess_kwh"] == pytest.approx(1.0)       # 500 W * 2 h = 1 kWh
    assert EC.projected_excess(500, 2, 10)["estimated_cost_rs"] == pytest.approx(10.0)
    assert EC.kw_series_to_kwh([1.2] * 60, 1) == pytest.approx(1.2)                   # 1.2 kW for 60 min
    assert EC.excess_kwh([2, 0.5], [1, 1], 60) == pytest.approx(1.0)                  # negative diff counts as 0
    assert EC.wh_to_kwh(1500) == 1.5
    assert EC.forecast_vs_baseline(120, 0.6)["baseline_wh"] == pytest.approx(50.0)


@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf"), 5000])
def test_invalid_tariff(bad):
    with pytest.raises(ValueError):
        EC.validate_tariff(bad)


def test_invalid_cost_inputs():
    with pytest.raises(ValueError):
        EC.projected_excess(-5, 1, 8)
    with pytest.raises(ValueError):
        EC.projected_excess(5, 0, 8)
    with pytest.raises(ValueError):
        EC.kw_series_to_kwh([1, np.nan], 1)


@pytest.mark.parametrize("kw", [dict(z_threshold=0), dict(min_duration=10, sustained_duration=5), dict(mad_floor_kw=0)])
def test_invalid_anomaly_settings(kw):
    with pytest.raises(ValueError):
        AnomalyConfig(**kw).validate()


def test_detects_injected_episode_and_not_normal_evening(synth):
    cfg = AnomalyConfig()
    train, test = synth.iloc[:14 * 1440], synth.iloc[14 * 1440:]
    base = fit_baseline(train["Global_active_power"], cfg)
    sc = score(test["Global_active_power"], base, cfg)
    ev = extract_events(sc, cfg, test)
    assert len(ev) == 1                                       # evening peaks are learned as normal
    e = ev.iloc[0]
    assert e["start"].hour == 14 and e["type"] == "sustained_high_usage"
    assert 55 <= e["duration_min"] <= 60
    assert e["excess_kwh"] == pytest.approx(1.9, abs=0.25)    # ~2 kW above normal for ~1 h
    txt = explain_event(e)
    assert txt["severity"] in ("Low", "Medium", "High") and txt["reasons"] and txt["recommendations"]


def test_short_spike_does_not_alert(synth):
    cfg = AnomalyConfig()
    base = fit_baseline(synth["Global_active_power"].iloc[:14 * 1440], cfg)
    t = synth["Global_active_power"].iloc[14 * 1440:].copy(); t.iloc[:] = 0.4
    t.iloc[300:302] = 5.0                                     # 2-minute spike, below the 5-min median window
    sc = score(t, base, cfg)
    assert (sc.status == "normal").sum() > 0 and not sc.status.isin(["unusual_usage", "sustained_high_usage"]).any()


def test_missing_data_breaks_runs_and_is_flagged(synth):
    cfg = AnomalyConfig()
    base = fit_baseline(synth["Global_active_power"].iloc[:14 * 1440], cfg)
    t = synth["Global_active_power"].iloc[14 * 1440:].copy()
    t.iloc[100:110] = np.nan
    sc = score(t, base, cfg)
    assert (sc.status.iloc[104] == "insufficient_data")


def test_baseline_needs_enough_history():
    s = pd.Series(1.0, index=pd.date_range("2024-01-01", periods=60, freq="min"))
    with pytest.raises(ValueError):
        fit_baseline(s)


def test_prototype_calibration():
    s = pd.Series(np.r_[np.full(300, 2.0) + np.random.default_rng(0).normal(0, .01, 300), np.full(20, 3.0)])
    calib = calibrate_prototype(s, 300)
    sc = score_prototype(s, calib)
    assert sc.status.iloc[-1] == "unusual_prototype_power" and sc.status.iloc[10] == "normal"
    with pytest.raises(ValueError):
        calibrate_prototype(s.iloc[:50], 300)
