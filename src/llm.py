import os

import requests


def generate_answer(prompt: str, model: str | None = None) -> str:
    model = model or os.getenv("OLLAMA_MODEL", "qwen2.5:0.5b")

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {
            "num_ctx": 2048,
            "num_predict": 64,
        },
    }

    try:
        response = requests.post(
            "http://localhost:11434/api/chat",
            json=payload,
            timeout=120,
        )
    except requests.RequestException as exc:
        raise RuntimeError(
            "Could not connect to Ollama. Make sure Ollama is running on "
            "http://localhost:11434."
        ) from exc

    if response.status_code != 200:
        detail = response.text.strip() or "<empty response body>"
        raise RuntimeError(f"Ollama error {response.status_code}:\n{detail}")

    return response.json()["message"]["content"]
