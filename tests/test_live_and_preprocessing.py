import pandas as pd
import pytest
from datetime import datetime, timedelta
from src import data_preprocessing as dp
from src.live_data_ingestion import PrototypeLogger, ReadingError, load_prototype, parse_line, staleness_seconds


# ---------- serial parsing
def test_parse_good_line():
    r = parse_line("INA,1234,12.010,152.30,1829.10")
    assert r["bus_V"] == 12.01 and r["power_W"] == pytest.approx(1.8291)


@pytest.mark.parametrize("line", ["", "# hello", "garbage", "INA,1,2,3", "INA,x,1,2,3", "INA,1,99,10,10", "INA,1,12,99999,1", "INA,1,nan,1,1"])
def test_parse_bad_lines(line):
    with pytest.raises(ReadingError):
        parse_line(line)


def test_logger_roundtrip_and_staleness(tmp_path):
    lg = PrototypeLogger(tmp_path)
    old = datetime.now() - timedelta(seconds=60)
    lg.append(parse_line("INA,1,12.0,150,1800"), "serial", ts=old)
    d = load_prototype(tmp_path)
    assert len(d) == 1 and staleness_seconds(d) > 50
    assert load_prototype(tmp_path / "nothing").empty


def test_demo_data_not_loaded_unless_requested(tmp_path):
    PrototypeLogger(tmp_path, prefix="demo").append(parse_line("INA,1,12.0,150,1800"), "demo")
    assert load_prototype(tmp_path).empty
    assert len(load_prototype(tmp_path, include_demo=True)) == 1


# ---------- dataset validation
def _csv(tmp_path, rows, header="Date;Time;Global_active_power;Global_reactive_power;Voltage;Global_intensity;Sub_metering_1;Sub_metering_2;Sub_metering_3"):
    p = tmp_path / "d.csv"
    p.write_text(header + "\n" + "\n".join(rows) + "\n")
    return p


def test_loader_handles_uci_format(tmp_path):
    rows = ["16/12/2006;17:24:00;4.216;0.418;234.84;18.4;0;1;17", "16/12/2006;17:25:00;?;?;?;?;?;?;",
            "16/12/2006;17:26:00;5.374;0.498;233.29;23.0;0;2;16", "16/12/2006;17:26:00;9;0.498;233.29;23.0;0;2;16",
            "1/1/2007;00:00:00;1;0.1;240;4;0;0;0"]
    df, rep = dp.load_clean(_csv(tmp_path, rows))
    assert rep["duplicate_timestamps_dropped"] == 1
    assert rep["question_mark_values_per_column"]["Global_active_power"] == 1
    assert df.loc["2006-12-16 17:25", "Global_active_power"] != df.loc["2006-12-16 17:25", "Global_active_power"]   # NaN, not filled
    assert df.index[-1] == pd.Timestamp("2007-01-01") and (df.index[1] - df.index[0]).seconds == 60


def test_missing_column_error(tmp_path):
    with pytest.raises(dp.DataError, match="Missing required"):
        dp.load_raw(_csv(tmp_path, ["a;b"], header="Date;Time"))


def test_missing_file_error(tmp_path):
    with pytest.raises(dp.DataError, match="not found"):
        dp.load_raw(tmp_path / "nope.csv")


def test_bad_timestamps_error(tmp_path):
    rows = [f"xx/yy/zzzz;aa:bb:cc;1;0;240;4;0;0;0" for _ in range(5)]
    raw, _ = dp.load_raw(_csv(tmp_path, rows))
    with pytest.raises(dp.DataError, match="parse"):
        dp.clean(raw)


def test_wrong_sampling_interval_error(tmp_path):
    rows = [f"1/1/2007;00:{m:02d}:00;1;0;240;4;0;0;0" for m in range(0, 50, 10)]
    raw, _ = dp.load_raw(_csv(tmp_path, rows))
    with pytest.raises(dp.DataError, match="interval"):
        dp.clean(raw)


def test_out_of_range_becomes_missing(tmp_path):
    rows = [f"1/1/2007;00:{m:02d}:00;{999 if m == 2 else 1};0;240;4;0;0;0" for m in range(6)]
    df, rep = dp.load_clean(_csv(tmp_path, rows))
    assert rep["out_of_range_set_to_missing"]["Global_active_power"] == 1 and df.iloc[2, 0] != df.iloc[2, 0]
