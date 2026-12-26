"""Client for a running `vllm serve`, through its OpenAI-compatible completions API."""

from __future__ import annotations

import json
from collections.abc import Callable
from types import TracebackType
from typing import Protocol, Self

import aiohttp


class Engine(Protocol):
    async def complete(
        self, prompt: list[int], output_tokens: int, on_tokens: Callable[[int], None]
    ) -> None:
        """Generate exactly `output_tokens`, calling `on_tokens` as they arrive."""


class EngineError(RuntimeError):
    pass


class VllmEngine:
    def __init__(self, base_url: str, model: str | None = None, api_key: str | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_model_len: int | None = None
        self.version: str | None = None
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._session: aiohttp.ClientSession | None = None

    async def __aenter__(self) -> Self:
        self._session = aiohttp.ClientSession(
            headers=self._headers,
            # The scheduler limits requests in flight; the default of 100 would cut in first.
            connector=aiohttp.TCPConnector(limit=0),
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=300),
        )
        try:
            await self._read_model()
        except BaseException:
            await self._session.close()
            raise
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        assert self._session is not None
        await self._session.close()

    async def _read_model(self) -> None:
        assert self._session is not None
        try:
            async with self._session.get(f"{self.base_url}/v1/models") as r:
                if r.status != 200:
                    raise EngineError(f"{r.url} answered {r.status}: {await r.text()}")
                models = (await r.json())["data"]
            async with self._session.get(f"{self.base_url}/version") as r:
                if r.status == 200:
                    self.version = (await r.json()).get("version")
        except aiohttp.ClientError as e:
            raise EngineError(f"no vLLM server at {self.base_url}: {e}") from e
        served = {m["id"]: m for m in models}
        if self.model is None:
            self.model = models[0]["id"]
        elif self.model not in served:
            raise EngineError(f"{self.model} is not served; the server has {sorted(served)}")
        self.max_model_len = served[self.model].get("max_model_len")

    async def complete(
        self, prompt: list[int], output_tokens: int, on_tokens: Callable[[int], None]
    ) -> None:
        assert self._session is not None, "use `async with`"
        body = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": output_tokens,
            "min_tokens": output_tokens,
            "ignore_eos": True,
            "temperature": 0.0,
            "stream": True,
            # One chunk can carry several tokens, so count with the server's running total.
            "stream_options": {"include_usage": True, "continuous_usage_stats": True},
        }
        counted = 0
        finished = False
        async with self._session.post(f"{self.base_url}/v1/completions", json=body) as r:
            if r.status != 200:
                raise EngineError(f"vLLM answered {r.status}: {await r.text()}")
            async for line in r.content:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    finished = True
                    break
                event = json.loads(data)
                if "error" in event:
                    raise EngineError(f"vLLM stream error: {event['error']}")
                total = (event.get("usage") or {}).get("completion_tokens", counted)
                if total > counted:
                    on_tokens(total - counted)
                    counted = total
        if counted != output_tokens:
            raise EngineError(f"stream ended after {counted} of {output_tokens} tokens")
        if not finished:
            raise EngineError("stream was cut off before its end marker")
