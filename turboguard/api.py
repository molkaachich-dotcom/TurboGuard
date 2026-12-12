"""FastAPI service: ingest sensor readings, predict, query, explain."""
from collections import defaultdict

import duckdb
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .data import SENSORS, SETTINGS
from .monitor import Monitor
from .rag import Retriever
from .store import Store

app = FastAPI(title="TurboGuard")
monitor, retriever, store = Monitor(), Retriever(), Store()
history: dict[int, list[dict]] = defaultdict(list)  # in memory: one process, demo scale


class Reading(BaseModel):
    unit: int = Field(ge=1)
    cycle: int = Field(ge=1)
    settings: list[float] = Field(min_length=len(SETTINGS), max_length=len(SETTINGS))
    sensors: list[float] = Field(min_length=len(SENSORS), max_length=len(SENSORS))


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
def ingest(r: Reading):
    rows = history[r.unit]
    if rows and r.cycle <= rows[-1]["cycle"]:
        raise HTTPException(409, "cycle must increase for each engine")
    rows.append({"unit": r.unit, "cycle": r.cycle, **dict(zip(SETTINGS, r.settings)),
                 **dict(zip(SENSORS, r.sensors))})
    result = monitor.score(pd.DataFrame(rows))
    store.add(r.unit, r.cycle, result)
    return result


@app.get("/drift")
def drift():
    # Compare early life only, so that normal wear is not reported as data drift.
    latest = [row for rows in history.values() for row in rows if row["cycle"] <= 50]
    # A few engines differ from the fleet on their own, which is not data drift.
    if len({row["unit"] for row in latest}) < 20:
        raise HTTPException(409, "need early-life readings from at least 20 engines")
    return monitor.drift(pd.DataFrame(latest))


@app.get("/report/{unit}")
def report(unit: int):
    if not history.get(unit):
        raise HTTPException(404, "unknown engine")
    result = monitor.score(pd.DataFrame(history[unit]))
    factors = ", ".join(f["feature"] for f in result["top_factors"])
    advice = retriever.answer(f"{result['severity']} engine inspection actions for degradation")
    return {"report": f"Engine {unit}, cycle {history[unit][-1]['cycle']}: {result['severity']}. "
                      f"Estimated remaining life {result['rul']} cycles. Main factors: {factors}.",
            "guidance": advice}


@app.post("/ask/docs")
def ask_docs(q: Question):
    return retriever.answer(q.question)


@app.post("/ask/data")
def ask_data(q: Question):
    try:
        return store.ask(q.question)
    except (ValueError, duckdb.Error) as e:
        raise HTTPException(422, str(e)) from e
