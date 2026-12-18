import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synth():
    """3 weeks of synthetic 1-minute data with a daily pattern, a few missing minutes, and one high-usage episode."""
    idx = pd.date_range("2024-01-01", periods=21 * 1440, freq="min", name="timestamp")
    rng = np.random.default_rng(0)
    hour = idx.hour.values
    p = 0.4 + 0.8 * ((hour >= 18) & (hour <= 22)) + rng.normal(0, 0.03, len(idx))
    p = np.clip(p, 0.05, None)
    p[18 * 1440 + 14 * 60: 18 * 1440 + 15 * 60] += 2.0          # day 19, 14:00-15:00
    df = pd.DataFrame({"Global_active_power": p, "Global_reactive_power": 0.1, "Voltage": 240.0,
                       "Global_intensity": p * 4.2, "Sub_metering_1": 0.0, "Sub_metering_2": 0.0,
                       "Sub_metering_3": rng.integers(0, 3, len(idx)).astype(float)}, index=idx)
    df.iloc[5000:5004] = np.nan
    return df.astype("float32")
