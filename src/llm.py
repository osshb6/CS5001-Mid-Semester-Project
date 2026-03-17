from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass


@dataclass(slots=True)
class OllamaClient:
    model: str
    host: str = "http://localhost:11434"
    api_key: str | None = None

    def generate(self, prompt: str, system: str | None = None, temperature: float = 0.0) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if system:
            payload["system"] = system

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        request = urllib.request.Request(
            f"{self.host}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                raw_body = response.read().decode("utf-8")
                body = json.loads(raw_body)
        except urllib.error.HTTPError as error:
            error_body = error.read().decode("utf-8", errors="replace")
            print("[ollama] request failed")
            print(f"[ollama] status={error.code}")
            print(f"[ollama] reason={error.reason}")
            print(f"[ollama] host={self.host}")
            print(f"[ollama] model={self.model}")
            print(f"[ollama] api_key_present={bool(self.api_key)}")
            print(f"[ollama] response_body={error_body}")
            raise
        return str(body.get("response", "")).strip()


def ollama_host_from_env() -> str:
    return os.getenv("OLLAMA_HOST", "https://ollama.com")


def ollama_api_key_from_env() -> str | None:
    value = os.getenv("OLLAMA_API_KEY")
    return value or None
