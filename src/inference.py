"""Load saved artifacts and predict. Never trains, never invents a fallback formula."""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .feature_engineering import FEATURE_COLUMNS, build_features

MIN_HISTORY = 61   # longest look-back is 60 minutes + current reading


class ArtifactError(RuntimeError):
    """Model or metadata file is missing/inconsistent."""


def artifact_paths(demo: bool = False):
    s = "_demo" if demo else ""
    return C.MODELS_DIR / f"model{s}.joblib", C.MODELS_DIR / f"model_metadata{s}.json"


def artifacts_exist(demo: bool = False) -> bool:
    return all(p.exists() for p in artifact_paths(demo))


def load_artifacts(demo: bool = False):
    mp, jp = artifact_paths(demo)
    if not (mp.exists() and jp.exists()):
        raise ArtifactError(
            "Trained model not found. Run  run_training.bat  (or  python -m src.train_model"
            f"{' --demo' if demo else ''})  first.")
    meta = json.loads(jp.read_text(encoding="utf-8"))
    if meta["feature_columns"] != FEATURE_COLUMNS:
        raise ArtifactError("Saved model was trained with a different feature set than the current code. Re-run training.")
    return joblib.load(mp), meta


def predict_features(model, meta: dict, X: pd.DataFrame) -> np.ndarray:
    cols = meta["feature_columns"]
    missing = [c for c in cols if c not in X.columns]
    if missing:
        raise ValueError(f"Missing feature columns at inference: {missing}")
    if X[cols].isna().any().any():
        raise ValueError("Features contain NaN (incomplete history). Refusing to predict.")
    return np.clip(model.predict(X[cols]), 0, None)     # explicit column order


def predict_at(model, meta: dict, df: pd.DataFrame, ts) -> float:
    """Predicted Wh for the 5 minutes after `ts`, using only data up to and including `ts`."""
    ts = pd.Timestamp(ts)
    hist = df.loc[:ts].tail(MIN_HISTORY + 5)
    if len(hist) < MIN_HISTORY or hist.index[-1] != ts:
        raise ValueError("Not enough history before the selected time.")
    X = build_features(hist).iloc[[-1]]
    if X.isna().any().any():
        raise ValueError("History window contains missing readings; cannot predict at this time.")
    return float(predict_features(model, meta, X)[0])
