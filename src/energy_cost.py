"""Energy and cost arithmetic. Units are explicit in every function name.

  kWh  = kW  x hours            Wh = kWh x 1000
  cost = kWh x tariff (Rs/kWh)
Costs here are ESTIMATES from the measured/predicted energy, never an electricity bill.
"""
from __future__ import annotations

import math

import numpy as np


def validate_tariff(tariff_rs_per_kwh: float) -> float:
    t = float(tariff_rs_per_kwh)
    if not math.isfinite(t) or t < 0 or t > 1000:
        raise ValueError("Tariff must be a finite number between 0 and 1000 Rs/kWh.")
    return t


def wh_to_kwh(wh: float) -> float:
    return float(wh) / 1000.0


def kw_series_to_kwh(power_kw, interval_minutes) -> float:
    """Time-aware integration: sum(power_i x dt_i). dt can be scalar or per-sample array."""
    p = np.asarray(power_kw, dtype="float64")
    dt = np.broadcast_to(np.asarray(interval_minutes, dtype="float64"), p.shape) / 60.0
    if np.isnan(p).any():
        raise ValueError("Power series contains NaN; refusing to integrate.")
    if (dt <= 0).any():
        raise ValueError("Intervals must be positive.")
    return float((p * dt).sum())


def excess_kwh(observed_kw, expected_kw, interval_minutes=1.0) -> float:
    """Energy above the learned baseline only (negative differences count as zero)."""
    ex = np.clip(np.asarray(observed_kw, dtype="float64") - np.asarray(expected_kw, dtype="float64"), 0, None)
    return kw_series_to_kwh(ex, interval_minutes)


def cost_rs(kwh: float, tariff_rs_per_kwh: float) -> float:
    if kwh < 0:
        raise ValueError("Energy cannot be negative.")
    return float(kwh) * validate_tariff(tariff_rs_per_kwh)


def projected_excess(excess_power_w: float, hours: float, tariff_rs_per_kwh: float) -> dict:
    """HYPOTHETICAL: excess power (W) continues unchanged for `hours`.
    kWh = W x h / 1000 ; cost = kWh x tariff."""
    if excess_power_w < 0 or not math.isfinite(excess_power_w):
        raise ValueError("Excess power must be >= 0 W.")
    if not (0 < hours <= 24 * 31):
        raise ValueError("Duration must be between 0 and 744 hours.")
    kwh = excess_power_w * hours / 1000.0
    return {"kind": "hypothetical projection", "excess_power_w": excess_power_w, "hours": hours,
            "excess_kwh": kwh, "estimated_cost_rs": cost_rs(kwh, tariff_rs_per_kwh)}


def forecast_vs_baseline(predicted_wh_next5: float, expected_kw: float, horizon_min: int = 5) -> dict:
    """Model-predicted 5-minute energy minus the baseline's expectation for the same window."""
    expected_wh = expected_kw * 1000.0 * horizon_min / 60.0
    return {"predicted_wh": predicted_wh_next5, "baseline_wh": expected_wh,
            "excess_wh": max(predicted_wh_next5 - expected_wh, 0.0)}
