"""Transparent, rule-based explanations. Every sentence is built from computed numbers."""
from __future__ import annotations

import pandas as pd

from .anomaly_detection import SEVERITY_MEANING

# Meter areas as documented for the UCI household dataset. Verify for your own data.
SUBMETER_AREA = {1: "kitchen circuit (dishwasher, oven, microwave)",
                 2: "laundry circuit (washing machine, dryer, fridge, light)",
                 3: "water heater / air-conditioner circuit"}


def explain_event(ev: pd.Series) -> dict:
    kind = ("Sustained high usage" if ev["type"] == "sustained_high_usage" else "Unusual usage")
    reason = [
        f"Average power was {ev['mean_observed_kw']:.2f} kW against a learned normal of "
        f"{ev['mean_expected_kw']:.2f} kW for this time of day "
        f"(+{ev['mean_excess_kw'] * 1000:.0f} W, {ev['deviation_pct']:+.0f}%).",
        f"The elevated level lasted {ev['duration_min']} consecutive minutes "
        f"({ev['start']:%d %b %H:%M} to {ev['end']:%H:%M}).",
        f"Energy above normal during this episode: {ev['excess_kwh']:.3f} kWh.",
    ]
    advice = []
    if "sub1_wh" in ev and ev.get("total_active_wh", 0) > 0:
        tot = ev["total_active_wh"]
        shares = {i: ev[f"sub{i}_wh"] / tot for i in (1, 2, 3)}
        top = max(shares, key=shares.get)
        unmet = ev["unmetered_wh"] / tot
        if shares[top] >= 0.4:
            reason.append(f"Sub-meter {top} ({SUBMETER_AREA[top]}) accounts for {shares[top]:.0%} of the energy in this episode.")
            advice.append(f"Check whether equipment on the {SUBMETER_AREA[top]} was meant to be running, "
                          "and whether it can be switched off or scheduled for a cheaper time.")
        elif unmet >= 0.5:
            reason.append(f"{unmet:.0%} of the energy is on circuits not covered by the three sub-meters.")
            advice.append("The data cannot show which device caused this; most of the load is not sub-metered.")
        else:
            advice.append("The load is spread over several circuits; the data cannot single out one cause.")
    else:
        advice.append("The data has no appliance-level detail, so the cause cannot be identified from it.")
    if ev["type"] == "sustained_high_usage":
        advice.append("If nobody intentionally used this much power, check for devices left on (heating, cooling, water heating).")
    advice.append("This may be legitimate use; the system only reports a deviation from past behaviour.")
    return {"title": kind, "severity": ev["severity"], "severity_meaning": SEVERITY_MEANING[ev["severity"]],
            "reasons": reason, "recommendations": advice}


def explain_point(row: pd.Series) -> str:
    """One-line explanation of the current status of a single minute."""
    if row["status"] == "insufficient_data":
        return "Not enough valid recent data or history for this time slot - no judgement made."
    base = (f"Recent power {row['observed_kw']:.2f} kW vs normal {row['expected_kw']:.2f} kW for this hour "
            f"(robust z = {row['z']:.1f}).")
    if row["status"] == "normal":
        extra = f" Elevated for {int(row['run_minutes'])} min - not yet long enough to alert." if row["run_minutes"] else ""
        return base + extra
    return base + f" Elevated for {int(row['run_minutes'])} consecutive minutes."
