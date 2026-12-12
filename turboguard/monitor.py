"""Scoring, explanation and drift detection."""
import joblib
import pandas as pd
import shap
from scipy.stats import ks_2samp

from .data import USEFUL, features
from .train import ARTIFACTS


class Monitor:
    def __init__(self, path=ARTIFACTS / "model.joblib"):
        bundle = joblib.load(path)
        self.rul, self.iso, self.reference = bundle["rul"], bundle["iso"], bundle["reference"]
        self.explainer = shap.TreeExplainer(self.rul)

    def score(self, history: pd.DataFrame) -> dict:
        """Score the latest cycle of one engine given its history."""
        x = features(history.sort_values("cycle").reset_index(drop=True)).tail(1)
        rul = max(0.0, float(self.rul.predict(x)[0]))
        contrib = pd.Series(self.explainer.shap_values(x)[0], index=x.columns)
        top = contrib.abs().sort_values(ascending=False).head(3).index
        return {
            "rul": round(rul, 1),
            "anomaly": bool(self.iso.predict(x.filter(regex="_mean$"))[0] == -1),
            "severity": "critical" if rul < 30 else "warning" if rul < 70 else "healthy",
            "top_factors": [{"feature": f, "effect_on_rul": round(float(contrib[f]), 2)} for f in top],
        }

    def drift(self, batch: pd.DataFrame, alpha: float = 0.01) -> dict:
        """Two-sample KS test per sensor against healthy training data (Bonferroni corrected)."""
        threshold = alpha / len(USEFUL)
        result = {s: ks_2samp(self.reference[s], batch[s]) for s in USEFUL}
        drifted = [s for s, r in result.items() if r.pvalue < threshold and r.statistic > 0.2]
        return {"drifted_sensors": drifted, "share": round(len(drifted) / len(USEFUL), 2)}
