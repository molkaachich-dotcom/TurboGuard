"""Train the RUL model and the anomaly detector, evaluate, log to MLflow."""
import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import GroupKFold

from .data import USEFUL, add_rul, features, read, test_rul

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
HEALTHY_CYCLES = 50   # early life, assumed healthy
PERSIST = 5           # consecutive anomalous cycles needed to raise an alarm
PARAMS = {"n_estimators": 400, "learning_rate": 0.02, "num_leaves": 31, "min_child_samples": 100,
          "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "random_state": 42, "verbose": -1}


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def nasa_score(y, p) -> float:
    """Asymmetric PHM08 score: late predictions cost more than early ones."""
    d = np.asarray(p) - np.asarray(y)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def first_alarm(flags: np.ndarray) -> int | None:
    run = 0
    for i, flag in enumerate(flags):
        run = run + 1 if flag else 0
        if run >= PERSIST:
            return i
    return None


def main() -> dict:
    train, test = read("train"), read("test")
    X, y, groups = features(train), add_rul(train), train["unit"]

    cv = []
    for tr, va in GroupKFold(5).split(X, y, groups):
        m = LGBMRegressor(**PARAMS).fit(X.iloc[tr], y.iloc[tr])
        cv.append(rmse(y.iloc[va], m.predict(X.iloc[va])))

    model = LGBMRegressor(**PARAMS).fit(X, y)
    last = test.groupby("unit").tail(1).index
    pred = np.clip(model.predict(features(test).loc[last]), 0, None)
    truth = test_rul().to_numpy()

    # Anomaly detection: hold out engines so lead time is measured on unseen ones.
    fit_units = train["unit"] <= 70
    iso = IsolationForest(n_estimators=200, contamination=0.01, random_state=42)
    iso.fit(X[fit_units & (train["cycle"] <= HEALTHY_CYCLES)].filter(regex="_mean$"))
    leads, false_alarms, held_out = [], 0, train[~fit_units]
    for _, engine in held_out.groupby("unit"):
        flags = iso.predict(X.loc[engine.index].filter(regex="_mean$")) == -1
        i = first_alarm(flags)
        if i is None:
            continue
        lead = int(engine["cycle"].max() - engine["cycle"].iloc[i])
        leads.append(lead)
        false_alarms += lead > 125

    metrics = {
        "cv_rmse_mean": float(np.mean(cv)),
        "cv_rmse_std": float(np.std(cv)),
        "test_rmse": rmse(truth, pred),
        "test_rmse_capped": rmse(np.minimum(truth, 125), pred),
        "test_nasa_score": nasa_score(truth, pred),
        "baseline_test_rmse": rmse(truth, np.full(len(truth), y.mean())),
        "anomaly_engines": int(held_out["unit"].nunique()),
        "anomaly_detected": len(leads),
        "anomaly_median_lead_cycles": float(np.median(leads)) if leads else 0.0,
        "anomaly_min_lead_cycles": int(min(leads)) if leads else 0,
        "anomaly_alarms_over_125_cycles_early": int(false_alarms),
    }

    ARTIFACTS.mkdir(exist_ok=True)
    reference = train[train["cycle"] <= HEALTHY_CYCLES][USEFUL]
    joblib.dump({"rul": model, "iso": iso, "reference": reference}, ARTIFACTS / "model.joblib")
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("turboguard")
    with mlflow.start_run():
        mlflow.log_params(PARAMS)
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(ARTIFACTS / "model.joblib"))
    return metrics


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
