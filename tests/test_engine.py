"""VllmEngine against a local server that streams in vLLM's format."""

import asyncio
import json
from contextlib import asynccontextmanager

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from powersched.engine import EngineError, VllmEngine


def chunk(**fields) -> bytes:
    return b"data: " + json.dumps(fields).encode() + b"\n\n"


def usage(n: int) -> dict:
    return {"prompt_tokens": 3, "completion_tokens": n, "total_tokens": n + 3}


@asynccontextmanager
async def vllm(chunks, status=200):
    seen = []

    async def models(request):
        return web.json_response({"data": [{"id": "qwen", "max_model_len": 4096}]})

    async def completions(request):
        seen.append(await request.json())
        if status != 200:
            return web.Response(status=status, text="too long")
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for c in chunks:
            await response.write(c)
        return response

    app = web.Application()
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/completions", completions)
    async with TestServer(app) as server, VllmEngine(str(server.make_url(""))) as engine:
        yield engine, seen


def complete(chunks, n, **kwargs):
    async def go():
        counts = []
        async with vllm(chunks, **kwargs) as (engine, seen):
            await engine.complete([5, 6, 7], n, counts.append)
            return counts, seen[0], engine

    return asyncio.run(go())


GOOD = [
    chunk(choices=[{"text": "a"}], usage=usage(1)),
    chunk(choices=[{"text": "bcd"}], usage=usage(4)),
    chunk(choices=[], usage=usage(4)),
    b"data: [DONE]\n\n",
]


def test_counts_tokens_not_chunks():
    counts, sent, engine = complete(GOOD, 4)
    assert counts == [1, 3]
    assert (engine.model, engine.max_model_len) == ("qwen", 4096)
    assert sent["prompt"] == [5, 6, 7]
    assert sent["max_tokens"] == sent["min_tokens"] == 4
    assert sent["ignore_eos"] is True


@pytest.mark.parametrize(
    ("chunks", "match"),
    [
        (GOOD[:2], "cut off"),
        ([GOOD[0], GOOD[3]], "ended after 1 of 4"),
        ([GOOD[0], chunk(error={"message": "out of memory"})], "out of memory"),
    ],
)
def test_broken_streams_are_errors(chunks, match):
    with pytest.raises(EngineError, match=match):
        complete(chunks, 4)


def test_refusal_carries_the_server_message():
    with pytest.raises(EngineError, match="400: too long"):
        complete([], 4, status=400)


def test_unknown_model_and_missing_server():
    async def wrong_model():
        async with vllm(GOOD) as (engine, _), VllmEngine(engine.base_url, "llama"):
            pass

    async def no_server():
        async with VllmEngine("http://127.0.0.1:9"):
            pass

    with pytest.raises(EngineError, match="not served"):
        asyncio.run(wrong_model())
    with pytest.raises(EngineError, match="no vLLM server"):
        asyncio.run(no_server())
