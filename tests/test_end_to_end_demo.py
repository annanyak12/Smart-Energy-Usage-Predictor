"""Small end-to-end test on the uploaded demo sample (skipped if the file is absent)."""
import numpy as np
import pandas as pd
import pytest
from src import config as C
from src import data_preprocessing as dp
from src.feature_engineering import chronological_split, make_dataset
from src.inference import ArtifactError, load_artifacts, predict_at, predict_features
from src.train_model import train

pytestmark = pytest.mark.skipif(not C.DEMO_FILE.exists(), reason="demo sample not present")


def test_demo_pipeline(tmp_path, monkeypatch):
    # write artifacts to a temp folder, not into the project
    monkeypatch.setattr(C, "MODELS_DIR", tmp_path / "models"); monkeypatch.setattr(C, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(C, "FIGURES_DIR", tmp_path / "figs")
    df, rep = dp.load_clean(C.DEMO_FILE, nrows=20000)
    assert rep["rows_dropped_bad_timestamp"] == 1               # the damaged first row
    assert rep["modal_interval_seconds"] == 60
    meta = train(df, demo=True, quick=True)
    # artifacts load, feature order is preserved, inference matches batch features
    model, m2 = load_artifacts(demo=True)
    assert m2["feature_columns"] == meta["feature_columns"]
    X, y, _ = make_dataset(df)
    ts = X.index[-100]
    assert predict_at(model, m2, df, ts) == pytest.approx(predict_features(model, m2, X.loc[[ts]])[0], rel=1e-5)
    with pytest.raises(ValueError):
        predict_features(model, m2, X.drop(columns=[m2["feature_columns"][0]]))
    shuffled = X.loc[[ts]][list(reversed(m2["feature_columns"]))]
    assert predict_features(model, m2, shuffled)[0] == pytest.approx(predict_at(model, m2, df, ts), rel=1e-5)  # order enforced by name


def test_missing_artifacts_message(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "MODELS_DIR", tmp_path)
    with pytest.raises(ArtifactError, match="run_training"):
        load_artifacts()
