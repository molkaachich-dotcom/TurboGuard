# TurboGuard

![ci](https://github.com/molkaachich-dotcom/TurboGuard/actions/workflows/ci.yml/badge.svg)

**How many flights does a jet engine have left before it fails?** TurboGuard estimates it from sensor
readings, flags abnormal behaviour and shows which signals drove the prediction.

**Stack:** Python, LightGBM, scikit-learn, SHAP, MLflow, FastAPI, DuckDB, Streamlit, Docker, GitHub Actions

## Highlights

- Test RMSE of 16.4 cycles on NASA C-MAPSS FD001, against 43.1 for a mean-prediction baseline
- Alarm raised before failure on all 30 held-out engines, with a median warning of 53 cycles
- Past-only features and engine-level validation splits, to avoid data leakage
- Interactive 3D engine view with per-sensor status
- REST API, sensor replay, text-to-SQL and retrieval over maintenance notes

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

## Project structure

| Path | Content |
|---|---|
| `turboguard/` | features, training, monitoring, API, retrieval |
| `app.py` | Streamlit demo |
| `tests/` | automated tests |
| `knowledge/` | maintenance notes used for retrieval |
| `data/` | NASA C-MAPSS FD001 (simulated turbofan run-to-failure data) |

## Limits

- The drift check needs at least 20 engines: with only 3, normal engine-to-engine differences flag every sensor.
- FD001 only: one operating condition and one fault mode.
- The maintenance notes are illustrative, not a real engine manual.
- Retrieval uses TF-IDF, not embeddings.
- The stream is a replay over HTTP, not a message broker, and API history is kept in memory.

## Author

Molka Achich, engineering student in Data Science and AI at ENSI (Tunisia).
