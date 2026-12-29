"""Optional language model, over any OpenAI-compatible endpoint. Everything works without one.

Free choices: Groq's free tier (cloud) or Ollama (your own computer).
The model sees column names and tool results. It never sees raw rows unless a
tool such as explain_row returns one, and it cannot run code of its own.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .agent import SYSTEM_PROMPT, answer, context, run_tool, tool_schemas
from .util import AgentError

PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "openai/gpt-oss-120b", "GROQ_API_KEY"),
    "openai": ("https://api.openai.com/v1", "", "OPENAI_API_KEY"),
    "anthropic": ("https://api.anthropic.com/v1", "", "ANTHROPIC_API_KEY"),
    "ollama": ("http://localhost:11434/v1", "", ""),
}


@dataclass
class LLM:
    base_url: str
    model: str
    api_key: str = ""
    timeout: float = 30.0

    @classmethod
    def from_env(cls) -> LLM | None:
        """Read LLM_PROVIDER, LLM_MODEL, LLM_BASE_URL and the provider's key. None when nothing is configured."""
        provider = os.getenv("LLM_PROVIDER", "").lower()
        if provider not in PROVIDERS:
            return None
        url, default, key_name = PROVIDERS[provider]
        model, key = os.getenv("LLM_MODEL") or default, os.getenv(key_name, "") if key_name else ""
        if not model or (key_name and not key):
            return None
        return cls(os.getenv("LLM_BASE_URL") or url, model, key)

    def chat(self, messages: list[dict], tools: list[dict]) -> dict:
        import httpx

        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        body = {"model": self.model, "messages": messages, "tools": tools, "temperature": 0.2}
        for attempt in range(3):
            response = httpx.post(f"{self.base_url}/chat/completions", json=body, headers=headers, timeout=self.timeout)
            if response.status_code not in {429, 500, 502, 503} or attempt == 2:
                break
            time.sleep(min(8.0, float(response.headers.get("retry-after") or 2**attempt)))
        response.raise_for_status()
        return response.json()["choices"][0]["message"]


def ask_llm(
    session: Any,
    text: str,
    llm: LLM,
    history: list[dict] | None = None,
    emit: Callable | None = None,
    max_steps: int = 5,
) -> dict:
    """Let the model choose tools until it has an answer. Any failure falls back to the built-in planner."""
    messages = [
        {"role": "system", "content": f"{SYSTEM_PROMPT}\n\n{context(session)}"},
        *(history or [])[-8:],
        {"role": "user", "content": text[:2000]},
    ]
    blocks, trace, changed = [], [], set()
    try:
        for _ in range(max_steps):
            message = llm.chat(messages, tool_schemas())
            calls = message.get("tool_calls") or []
            if not calls:
                return {
                    "text": message.get("content") or "",
                    "blocks": blocks,
                    "trace": trace,
                    "changed": sorted(changed),
                    "by": llm.model,
                }
            messages.append({"role": "assistant", "content": message.get("content") or "", "tool_calls": calls})
            for call in calls:
                try:
                    result = run_tool(
                        session, call["function"]["name"], json.loads(call["function"]["arguments"] or "{}"), emit
                    )
                    blocks += result["blocks"]
                    trace += result["trace"]
                    changed |= set(result["changed"])
                    content = json.dumps({"text": result["text"], "data": result["blocks"]})[:6000]
                except (AgentError, json.JSONDecodeError, TypeError, KeyError) as error:
                    content = f"Error: {error}"
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": content})
        return {
            "text": "I ran out of steps. Try a narrower question.",
            "blocks": blocks,
            "trace": trace,
            "changed": sorted(changed),
            "by": llm.model,
        }
    except Exception as error:  # noqa: BLE001 - a provider outage must never break the product
        fallback = answer(session, text, emit)
        fallback["note"] = f"The language model did not answer ({type(error).__name__}), so the built-in planner did."
        fallback["changed"] = sorted(changed | set(fallback["changed"]))
        return fallback
