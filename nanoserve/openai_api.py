"""OpenAI-compatible HTTP API, so existing clients and tools work unchanged.

    from openai import OpenAI
    client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
    stream = client.chat.completions.create(model="nanoserve", stream=True,
                                            messages=[{"role": "user", "content": "Hi"}])

Routes: GET /v1/models, POST /v1/chat/completions, POST /v1/completions, each
streamed (SSE chunks) or not, following the OpenAI wire format: ids, `object`
types, `delta` chunks, `finish_reason`, `usage`, `stream_options.include_usage`,
and errors as {"error": {"message", "type", "param", "code"}}.

Supported parameters: max_tokens / max_completion_tokens, temperature (default
1.0, as in OpenAI), top_p, seed, stop (strings), stream, stream_options, plus
`top_k` and `ignore_eos` as extensions (as vLLM does). Parameters the engine can't honour
(n > 1, logprobs, non-zero presence/frequency penalties, tools) are rejected
with a 400 rather than silently ignored.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from nanoserve.engine import GenerationResult, StreamEvent
from nanoserve.llm_engine import LLMEngine
from nanoserve.sampling import SamplingParams

DEFAULT_MAX_TOKENS = 1024


class APIError(Exception):
    def __init__(self, message: str, status: int = 400, param: str | None = None,
                 type_: str = "invalid_request_error", code: str | None = None):
        super().__init__(message)
        self.status, self.param, self.type, self.code = status, param, type_, code

    def response(self) -> JSONResponse:
        return JSONResponse(status_code=self.status, content={"error": {
            "message": str(self), "type": self.type, "param": self.param, "code": self.code}})


# ------------------------------------------------------------------ request schemas


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: Literal["system", "developer", "user", "assistant"]
    content: str | list[dict[str, Any]] | None = None

    def text(self) -> str:
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        parts = []
        for p in self.content:
            if p.get("type") != "text":
                raise APIError(f"content part type {p.get('type')!r} is not supported (text only)", param="messages")
            parts.append(p.get("text", ""))
        return "".join(parts)


class _SamplingFields(BaseModel):
    model_config = ConfigDict(extra="allow")  # unknown fields are tolerated, as OpenAI-compatible servers do
    model: str | None = None
    max_tokens: int | None = Field(None, ge=1)
    max_completion_tokens: int | None = Field(None, ge=1)
    temperature: float = Field(1.0, ge=0, le=2)
    top_p: float = Field(1.0, gt=0, le=1)
    top_k: int = Field(0, ge=0)  # extension, as in vLLM
    ignore_eos: bool = False  # extension, as in vLLM: generate exactly max_tokens (benchmarks)
    seed: int | None = None
    stop: str | list[str] | None = None
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    n: int = 1
    logprobs: bool | int | None = None
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    tools: list | None = None

    def check_supported(self) -> None:
        if self.n != 1:
            raise APIError("only n=1 is supported", param="n")
        if self.logprobs:
            raise APIError("logprobs are not supported", param="logprobs")
        if self.presence_penalty or self.frequency_penalty:
            raise APIError("presence/frequency penalties are not supported", param="presence_penalty")
        if self.tools:
            raise APIError("tool calling is not supported", param="tools")

    def stop_list(self) -> list[str]:
        stops = [self.stop] if isinstance(self.stop, str) else (self.stop or [])
        if len(stops) > 4:
            raise APIError("at most 4 stop sequences", param="stop")
        return [s for s in stops if s]

    def sampling(self, prompt_len: int, max_seq_len: int) -> SamplingParams:
        room = max_seq_len - prompt_len
        if room < 1:
            raise APIError(f"prompt is {prompt_len} tokens; the context window is {max_seq_len}",
                           param="messages", code="context_length_exceeded")
        max_tokens = self.max_completion_tokens or self.max_tokens or min(DEFAULT_MAX_TOKENS, room)
        if max_tokens > room:
            raise APIError(f"prompt ({prompt_len} tokens) + max_tokens ({max_tokens}) exceeds the "
                           f"context window ({max_seq_len})", param="max_tokens", code="context_length_exceeded")
        return SamplingParams(max_tokens=max_tokens, temperature=self.temperature, top_p=self.top_p,
                              top_k=self.top_k, seed=self.seed, ignore_eos=self.ignore_eos)

    def include_usage(self) -> bool:
        return bool((self.stream_options or {}).get("include_usage"))


class ChatCompletionRequest(_SamplingFields):
    messages: list[ChatMessage] = Field(min_length=1)


class CompletionRequest(_SamplingFields):
    prompt: str | list[str]
    max_tokens: int | None = Field(16, ge=1)  # the legacy endpoint's OpenAI default


# ------------------------------------------------------------------ stop strings


class StopMatcher:
    """Cuts generated text at the first stop string, for streaming.

    A stop string can arrive split across tokens ("<|end" + "|>"), so text that
    might be the start of a stop string is held back until it either completes
    the stop (dropped) or can't anymore (released).
    """

    def __init__(self, stops: list[str]):
        self.stops = stops
        self.buf = ""

    def feed(self, delta: str) -> tuple[str, bool]:
        """Returns (text safe to emit, whether a stop string was hit)."""
        if not self.stops:
            return delta, False
        self.buf += delta
        hits = [i for i in (self.buf.find(s) for s in self.stops) if i >= 0]
        if hits:
            out, self.buf = self.buf[: min(hits)], ""
            return out, True
        hold = 0
        for s in self.stops:  # longest suffix of buf that is a proper prefix of some stop
            for k in range(min(len(s) - 1, len(self.buf)), 0, -1):
                if self.buf.endswith(s[:k]):
                    hold = max(hold, k)
                    break
        out = self.buf[: len(self.buf) - hold]
        self.buf = self.buf[len(self.buf) - hold:]
        return out, False

    def flush(self) -> str:
        out, self.buf = self.buf, ""
        return out


# ------------------------------------------------------------------ running a request


class _Run:
    """One engine request, consumed as ("text", str) items and a final ("done", reason, n_tokens)."""

    def __init__(self, engine: LLMEngine, prompt_ids: list[int], params: SamplingParams, stops: list[str]):
        self.engine = engine
        self.prompt_tokens = len(prompt_ids)
        loop = asyncio.get_running_loop()
        self.queue: asyncio.Queue = asyncio.Queue()
        try:
            self.handle = engine.add_request(prompt_ids, params,
                                             lambda ev: loop.call_soon_threadsafe(self.queue.put_nowait, ev))
        except ValueError as e:
            raise APIError(str(e), param="max_tokens")
        self.stops = StopMatcher(stops)

    async def events(self):
        n_tokens, finished = 0, False
        try:
            while True:
                ev = await self.queue.get()
                if isinstance(ev, StreamEvent):
                    n_tokens += 1
                    text, hit = self.stops.feed(ev.text)
                    if text:
                        yield ("text", text)
                    if hit:
                        finished = True
                        self.engine.abort(self.handle)  # stop generating; we have what we need
                        yield ("done", "stop", n_tokens)
                        return
                elif isinstance(ev, GenerationResult):
                    finished = True
                    rest = self.stops.flush()
                    if rest:
                        yield ("text", rest)
                    yield ("done", ev.finish_reason, ev.completion_tokens)
                    return
        finally:
            if not finished:  # client went away mid-stream
                self.engine.abort(self.handle)

    def usage(self, completion_tokens: int) -> dict:
        return {"prompt_tokens": self.prompt_tokens, "completion_tokens": completion_tokens,
                "total_tokens": self.prompt_tokens + completion_tokens}


def _sse(obj) -> str:
    return f"data: {obj if isinstance(obj, str) else json.dumps(obj)}\n\n"


# ------------------------------------------------------------------ routes


def register_openai_routes(app: FastAPI, engine: LLMEngine, served_model_name: str | None = None) -> None:
    model_id = served_model_name or engine.model_name
    created_at = int(time.time())

    @app.exception_handler(APIError)
    async def _api_error(_: Request, exc: APIError):
        return exc.response()

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError):
        if not request.url.path.startswith("/v1/"):  # other routes keep FastAPI's usual 422
            return await request_validation_exception_handler(request, exc)
        err = exc.errors()[0]
        param = ".".join(str(x) for x in err.get("loc", [])[1:]) or None
        return APIError(f"{param}: {err.get('msg')}" if param else err.get("msg", "invalid request"),
                        param=param).response()

    @app.get("/v1/models")
    def list_models():
        return {"object": "list", "data": [{"id": model_id, "object": "model", "created": created_at,
                                            "owned_by": "nanoserve", "max_model_len": engine.max_seq_len}]}

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest):
        req.check_supported()
        messages = [{"role": "system" if m.role == "developer" else m.role, "content": m.text()}
                    for m in req.messages]
        prompt_ids = engine.encode_prompt(messages=messages)
        run = _Run(engine, prompt_ids, req.sampling(len(prompt_ids), engine.max_seq_len), req.stop_list())
        rid, created = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time())

        def chunk(delta: dict, finish: str | None = None) -> dict:
            return {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                    "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}]}

        if req.stream:
            async def stream():
                yield _sse(chunk({"role": "assistant", "content": ""}))
                async for item in run.events():
                    if item[0] == "text":
                        yield _sse(chunk({"content": item[1]}))
                    else:
                        _, reason, n = item
                        yield _sse(chunk({}, reason))
                        if req.include_usage():
                            yield _sse({"id": rid, "object": "chat.completion.chunk", "created": created,
                                        "model": model_id, "choices": [], "usage": run.usage(n)})
                yield _sse("[DONE]")
            return StreamingResponse(stream(), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

        text, reason, n = await _collect(run)
        return {"id": rid, "object": "chat.completion", "created": created, "model": model_id,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                             "logprobs": None, "finish_reason": reason}],
                "usage": run.usage(n)}

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest):
        req.check_supported()
        if isinstance(req.prompt, list):
            if len(req.prompt) != 1:
                raise APIError("only a single prompt is supported", param="prompt")
            prompt = req.prompt[0]
        else:
            prompt = req.prompt
        prompt_ids = engine.encode_prompt(prompt)
        run = _Run(engine, prompt_ids, req.sampling(len(prompt_ids), engine.max_seq_len), req.stop_list())
        rid, created = f"cmpl-{uuid.uuid4().hex[:24]}", int(time.time())

        def body(text: str, finish: str | None) -> dict:
            return {"id": rid, "object": "text_completion", "created": created, "model": model_id,
                    "choices": [{"index": 0, "text": text, "logprobs": None, "finish_reason": finish}]}

        if req.stream:
            async def stream():
                async for item in run.events():
                    if item[0] == "text":
                        yield _sse(body(item[1], None))
                    else:
                        _, reason, n = item
                        yield _sse(body("", reason))
                        if req.include_usage():
                            yield _sse({**body("", None), "choices": [], "usage": run.usage(n)})
                yield _sse("[DONE]")
            return StreamingResponse(stream(), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

        text, reason, n = await _collect(run)
        return {**body(text, reason), "usage": run.usage(n)}


async def _collect(run: _Run) -> tuple[str, str, int]:
    parts, reason, n = [], "stop", 0
    async for item in run.events():
        if item[0] == "text":
            parts.append(item[1])
        else:
            _, reason, n = item
    if reason == "error":
        raise APIError("the engine failed while generating", status=500, type_="server_error")
    return "".join(parts), reason, n
