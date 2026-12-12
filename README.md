# TurboGuard

Predictive maintenance for turbofan engines on NASA C-MAPSS (FD001): remaining useful life (RUL),
anomaly detection, explanations, and questions over maintenance notes.

![demo](demo.png)

```
sensor replay -> FastAPI -> LightGBM + Isolation Forest + SHAP -> DuckDB (text-to-SQL)
                        \-> KS drift check          maintenance notes -> RAG
```

## Results

| Metric | Value |
|---|---|
| Test RMSE (cycles) | 16.4 (mean-prediction baseline: 43.1) |
| Test RMSE, true RUL capped at 125 | 15.2 |
| NASA score | 453 |
| 5-fold CV RMSE, split by engine | 15.7 ± 0.5 |
| Held-out engines with an alarm before failure | 30/30 |
| Median / minimum warning (cycles) | 53 / 19 |
| Alarms more than 125 cycles early | 2 |

## Run

```bash
pip install -r requirements.txt
python -m turboguard.train
pytest -q
streamlit run app.py
uvicorn turboguard.api:app          # API docs at /docs
python -m turboguard.stream         # second terminal: replay sensors
```

The LLM is optional: any OpenAI-compatible endpoint (`LLM_URL`, `LLM_MODEL`, `LLM_API_KEY`), Ollama by default.
Without one, the notes search returns the best matching passage and text-to-SQL answers only two built-in questions.

## Limits

- The drift check needs at least 20 engines: with only 3, normal engine-to-engine differences flag every sensor.
- The 3D engine and sensor positions are illustrative. Sensor status is a simple rule (2 and 3 standard
  deviations from healthy), separate from the engine-level anomaly detector.
- FD001 only: one operating condition and one fault mode.
- The maintenance notes are illustrative, not a real engine manual.
- Retrieval uses TF-IDF, not embeddings.
- The stream is a replay over HTTP, not a message broker, and API history is kept in memory.
