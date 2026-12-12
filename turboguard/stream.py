"""Replay test engines into the API one cycle at a time, like a live sensor feed."""
import argparse
import time

import requests

from .data import SENSORS, SETTINGS, read


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--units", type=int, nargs="+", default=[24, 34, 76])
    p.add_argument("--delay", type=float, default=0.1)
    a = p.parse_args()
    test = read("test")
    for _, row in test[test["unit"].isin(a.units)].sort_values(["cycle", "unit"]).iterrows():
        body = {"unit": int(row["unit"]), "cycle": int(row["cycle"]),
                "settings": row[SETTINGS].tolist(), "sensors": row[SENSORS].tolist()}
        r = requests.post(f"{a.url}/ingest", json=body, timeout=30)
        r.raise_for_status()
        out = r.json()
        print(f"engine {body['unit']:>3} cycle {body['cycle']:>3}  RUL {out['rul']:>6}  {out['severity']}")
        time.sleep(a.delay)


if __name__ == "__main__":
    main()
