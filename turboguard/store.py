"""Prediction history in DuckDB, plus guarded text-to-SQL."""
import threading

import duckdb
import pandas as pd

from .llm import chat

COLUMNS = "unit INTEGER, cycle INTEGER, rul DOUBLE, anomaly BOOLEAN, severity VARCHAR"
FALLBACKS = {
    "critical": "SELECT unit, cycle, rul FROM predictions WHERE severity = 'critical' ORDER BY rul",
    "anomal": "SELECT unit, min(cycle) AS first_anomaly FROM predictions WHERE anomaly GROUP BY unit",
}


class Store:
    def __init__(self):
        # No file or network access from SQL, and the setting cannot be re-enabled.
        self.db = duckdb.connect(config={"enable_external_access": False, "lock_configuration": True})
        self.db.execute(f"CREATE TABLE predictions ({COLUMNS})")
        self.lock = threading.Lock()

    def add(self, unit: int, cycle: int, result: dict) -> None:
        with self.lock:
            self.db.execute("INSERT INTO predictions VALUES (?, ?, ?, ?, ?)",
                            [unit, cycle, result["rul"], result["anomaly"], result["severity"]])

    def query(self, sql: str) -> pd.DataFrame:
        """Run exactly one SELECT statement."""
        statements = self.db.extract_statements(sql)
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            raise ValueError("Only a single SELECT statement is allowed")
        with self.lock:
            return self.db.execute(statements[0]).df().head(200)

    def ask(self, question: str) -> dict:
        sql = chat(f"Write one DuckDB SELECT over predictions({COLUMNS}). Severity is one of "
                   "'healthy', 'warning', 'critical'. Return SQL only, no markdown.", question)
        if sql:
            sql = sql.strip("` \n").removeprefix("sql").strip()
        else:
            sql = next((q for k, q in FALLBACKS.items() if k in question.lower()), None)
        if not sql:
            raise ValueError("LLM unavailable and no built-in query matches this question")
        return {"sql": sql, "rows": self.query(sql).to_dict("records")}
