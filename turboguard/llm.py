"""Any OpenAI-compatible chat endpoint (Ollama by default). Returns None if unreachable."""
import os

import requests


def chat(system: str, user: str) -> str | None:
    url = os.getenv("LLM_URL", "http://localhost:11434/v1/chat/completions")
    headers = {}
    if key := os.getenv("LLM_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    body = {"model": os.getenv("LLM_MODEL", "llama3"), "temperature": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    try:
        r = requests.post(url, json=body, headers=headers, timeout=60)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    except (requests.RequestException, KeyError, IndexError, ValueError):
        return None
