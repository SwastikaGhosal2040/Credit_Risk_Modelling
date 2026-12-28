"""Small client for any chat-completions-compatible LLM endpoint.

Set LLM_BASE_URL, LLM_API_KEY and LLM_MODEL to enable it. Without them the
project uses its built-in templates, so everything still runs offline.
"""
import json
import os
from datetime import datetime, timezone

import requests

from .data import ROOT

LOG_PATH = ROOT / "logs" / "llm_log.jsonl"


class ChatClient:
    def __init__(self, base_url, api_key, model, timeout=60):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key, self.model, self.timeout = api_key, model, timeout

    def chat(self, messages, tools=None):
        body = {"model": self.model, "messages": messages, "temperature": 0}
        if tools:
            body["tools"] = tools
        response = requests.post(self.url, json=body, timeout=self.timeout,
                                 headers={"Authorization": f"Bearer {self.api_key}"})
        response.raise_for_status()
        message = response.json()["choices"][0]["message"]
        self._log(messages, message)
        return message

    def _log(self, messages, reply):
        LOG_PATH.parent.mkdir(exist_ok=True)
        entry = {"time": datetime.now(timezone.utc).isoformat(), "model": self.model,
                 "messages": messages, "reply": reply}
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")


def client_from_env():
    values = [os.getenv(k) for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")]
    return ChatClient(*values) if all(values) else None
