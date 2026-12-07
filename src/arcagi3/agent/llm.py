"""Minimal client for an OpenAI-compatible chat endpoint with tool calling (vLLM)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import requests


@dataclass
class Reply:
    content: str
    reasoning: str
    tool_calls: list[dict]
    finish_reason: str
    usage: dict = field(default_factory=dict)
    seconds: float = 0.0


@dataclass
class LLM:
    base_url: str = "http://127.0.0.1:18123"
    model: str = "qwen38"
    api_key: str = "none"
    # Qwen3.8 thinking-mode sampling (model card): temperature 1.0, top_p 0.95, top_k 20, min_p 0,
    # presence_penalty 0, repetition_penalty 1 - all sent explicitly, not left to server defaults
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 20
    min_p: float = 0.0
    presence_penalty: float = 0.0
    repetition_penalty: float = 1.0
    max_tokens: int = 32768
    timeout: float = 1200.0
    retries: int = 3

    def release(self, session: str) -> None:
        """Tell the server a game's context is dead (a trim, the game's end): its cached KV may go
        first (session-aware KV retention). One token; failures are ignored."""
        try:
            requests.post(
                f"{self.base_url}/v1/chat/completions",
                json={"model": self.model, "messages": [{"role": "user", "content": "."}],
                      "max_tokens": 1, "vllm_xargs": {"arc_session": session, "arc_release": 1}},
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=30,
            )
        except Exception:  # noqa: BLE001, S110 - a release is a hint only
            pass

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        deadline: float | None = None,
        tool_choice: str = "auto",
        max_tokens: int | None = None,
        xargs: dict | None = None,
    ) -> Reply:
        """deadline (epoch seconds): no attempt runs past it - timeouts shrink to fit, and
        DeadlineReached is raised instead of starting or retrying a request too late.
        tool_choice "none": a text reply with the same tools in the prompt (the prompt prefix,
        tools included, stays the same - prefix-cache hits)."""
        # thinking on, past turns' reasoning rendered back (the server's default reasoning effort: xhigh)
        template_kwargs = {"enable_thinking": True, "preserve_thinking": True}
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "presence_penalty": self.presence_penalty,
            "repetition_penalty": self.repetition_penalty,
            "max_tokens": min(self.max_tokens, max_tokens or self.max_tokens),
            "chat_template_kwargs": template_kwargs,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = tool_choice
        if xargs:  # (vllm_xargs: the server's session-aware KV retention, ignored elsewhere)
            body["vllm_xargs"] = xargs
        headers = {"Authorization": f"Bearer {self.api_key}"}
        last = None
        for attempt in range(self.retries):
            timeout = self.timeout
            if deadline is not None:
                timeout = min(timeout, deadline - time.time())
                if timeout < 5:
                    raise DeadlineReached(f"deadline reached ({last or 'before the request'})")
            t0 = time.perf_counter()
            try:
                r = requests.post(
                    f"{self.base_url}/v1/chat/completions",
                    json=body,
                    headers=headers,
                    timeout=timeout,
                )
                if r.status_code == 400 and "context" in r.text.lower():
                    raise ContextTooLong(r.text[:300])
                r.raise_for_status()
                data = r.json()
                choice = data["choices"][0]
                msg = choice["message"]
                return Reply(
                    content=msg.get("content") or "",
                    reasoning=msg.get("reasoning_content") or msg.get("reasoning") or "",
                    tool_calls=msg.get("tool_calls") or [],
                    finish_reason=choice.get("finish_reason") or "",
                    usage=data.get("usage") or {},
                    seconds=time.perf_counter() - t0,
                )
            except ContextTooLong:
                raise
            except (requests.RequestException, KeyError, ValueError) as e:
                last = e
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"LLM request failed after {self.retries} attempts: {last}")


class DeadlineReached(Exception):
    """The caller's deadline passed (or is too close) before a reply arrived."""


class ContextTooLong(Exception):
    pass
