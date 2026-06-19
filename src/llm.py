import os

import requests


OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:0.5b")
REQUEST_TIMEOUT_SECONDS = 120
DEFAULT_OPTIONS = {
    "num_ctx": 2048,
    "num_predict": 64,
}


def generate_answer(prompt: str, model: str | None = None) -> str:
    model = model or DEFAULT_MODEL

    response = post_chat({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": DEFAULT_OPTIONS,
    })

    return response["message"]["content"]


def post_chat(payload: dict) -> dict:
    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json=payload,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        raise RuntimeError(
            "Could not connect to Ollama. Make sure Ollama is running on "
            f"{OLLAMA_URL}."
        ) from exc

    if response.status_code != 200:
        detail = response.text.strip() or "<empty response body>"
        raise RuntimeError(f"Ollama error {response.status_code}:\n{detail}")

    return response.json()
