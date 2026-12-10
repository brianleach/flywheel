"""A minimal OpenAI-compatible chat client. Every instance checks the data
policy against its URL when it is built."""

import os
import re

import httpx

from flywheel.policy import DataPolicy, require_allowed

THINK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


class ChatClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        policy: DataPolicy,
        purpose: str,
        api_key_env: str | None = None,
        timeout_s: float = 300.0,
        transport: httpx.BaseTransport | None = None,
        reasoning_effort: str | None = None,
    ):
        require_allowed(policy, base_url, purpose)
        headers = {}
        if api_key_env:
            key = os.environ.get(api_key_env)
            if not key:
                raise RuntimeError(f"environment variable {api_key_env} is not set")
            headers["Authorization"] = f"Bearer {key}"
        self.model = model
        self.extra = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
        self.http = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers=headers,
            timeout=timeout_s,
            follow_redirects=False,
            transport=transport,
        )

    def chat(self, messages: list[dict], max_tokens: int, temperature: float = 0.0) -> dict:
        response = self.http.post(
            "/chat/completions",
            json={
                "model": self.model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stream": False,
                **self.extra,
            },
        )
        response.raise_for_status()
        return response.json()

    def complete(self, messages: list[dict], max_tokens: int, temperature: float = 0.0) -> str:
        body = self.chat(messages, max_tokens, temperature)
        content = body["choices"][0]["message"].get("content") or ""
        return THINK.sub("", content).strip()
