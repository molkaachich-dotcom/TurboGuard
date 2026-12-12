import duckdb
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from turboguard.api import app
from turboguard.data import SENSORS, SETTINGS, features, read
from turboguard.rag import Retriever
from turboguard.store import Store


def test_features_use_only_the_past():
    engine = read("train").query("unit == 1").reset_index(drop=True)
    pd.testing.assert_series_equal(features(engine).iloc[49], features(engine.iloc[:50]).iloc[49],
                                   check_dtype=False)


@pytest.mark.parametrize("sql", ["DROP TABLE predictions", "SELECT 1; DELETE FROM predictions",
                                 "SELECT * FROM read_csv('/etc/passwd')"])
def test_unsafe_sql_is_refused(sql):
    with pytest.raises((ValueError, duckdb.Error)):
        Store().query(sql)


def test_retrieval_finds_compressor_note():
    assert "HPC degradation" in Retriever().search("compressor blades fouling")[0]["source"]


def test_ingest_report_and_order():
    client = TestClient(app)
    row = read("test").iloc[0]
    body = {"unit": 1, "cycle": 1, "settings": row[SETTINGS].tolist(), "sensors": row[SENSORS].tolist()}
    assert client.post("/ingest", json=body).status_code == 200
    assert client.post("/ingest", json=body).status_code == 409
    assert "Engine 1" in client.get("/report/1").json()["report"]
    assert client.get("/report/999").status_code == 404
