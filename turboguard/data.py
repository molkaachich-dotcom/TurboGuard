"""C-MAPSS FD001 loading and leakage-free rolling features."""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
SETTINGS = ["op1", "op2", "op3"]
SENSORS = [f"s{i}" for i in range(1, 22)]
# Sensors that are constant (or near constant) in FD001 carry no signal.
USEFUL = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]
WINDOW = 20
RUL_CAP = 125


def read(split: str) -> pd.DataFrame:
    return pd.read_csv(DATA / f"{split}_FD001.txt", sep=r"\s+", header=None,
                       names=["unit", "cycle", *SETTINGS, *SENSORS])


def test_rul() -> pd.Series:
    return pd.read_csv(DATA / "RUL_FD001.txt", sep=r"\s+", header=None)[0]


def add_rul(df: pd.DataFrame) -> pd.Series:
    """Piecewise-linear target: cycles left until failure, capped."""
    last = df.groupby("unit")["cycle"].transform("max")
    return (last - df["cycle"]).clip(upper=RUL_CAP)


def features(df: pd.DataFrame) -> pd.DataFrame:
    """Past-only rolling features, computed per engine."""
    g = df.groupby("unit")[USEFUL]
    roll = g.rolling(WINDOW, min_periods=1)
    mean = roll.mean().reset_index(level=0, drop=True).sort_index()
    std = roll.std().reset_index(level=0, drop=True).sort_index().fillna(0)
    delta = (df[USEFUL] - g.shift(WINDOW).fillna(g.transform("first")))
    return pd.concat([df[["cycle", *USEFUL]], mean.add_suffix("_mean"),
                      std.add_suffix("_std"), delta.add_suffix("_delta")], axis=1)
