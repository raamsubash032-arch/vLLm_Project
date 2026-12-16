"""HTTP server: streams tokens as Server-Sent Events (SSE).

    python -m nanoserve.server --model Qwen/Qwen2.5-0.5B-Instruct --port 8000

    curl -N localhost:8000/generate -H 'content-type: application/json' \\
         -d '{"messages": [{"role": "user", "content": "Explain a KV-cache in one sentence."}]}'

SSE is plain HTTP: the response stays open and each event is a ``data: ...``
line followed by a blank line. Streaming events look like

    data: {"text": "A", "token_id": 32}
    data: {"text": " KV", "token_id": 84648}
    ...
    data: {"done": true, "finish_reason": "stop", "usage": {...}, "timings": {...}}
    data: [DONE]

Requests are continuously batched (Phase 4): concurrent clients share each
forward pass. Also served:

    /v1/chat/completions, /v1/completions, /v1/models   OpenAI-compatible API (openai_api.py)
    /dashboard                                          live view of the engine
    /stats                                              the numbers behind the dashboard
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Literal

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel, Field, model_validator

from nanoserve.device import best_device
from nanoserve.engine import GenerationResult, StreamEvent
from nanoserve.llm_engine import LLMEngine
from nanoserve.openai_api import register_openai_routes
from nanoserve.sampling import SamplingParams


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class GenerateRequest(BaseModel):
    prompt: str | None = None
    messages: list[Message] | None = None  # chat format; uses the model's chat template
    max_tokens: int = Field(256, ge=1)
    temperature: float = Field(0.0, ge=0)
    top_p: float = Field(1.0, gt=0, le=1)
    top_k: int = Field(0, ge=0)
    seed: int | None = None
    stream: bool = True

    @model_validator(mode="after")
    def _one_input(self):
        if (self.prompt is None) == (self.messages is None):
            raise ValueError("give exactly one of `prompt` or `messages`")
        return self

    def sampling(self) -> SamplingParams:
        return SamplingParams(max_tokens=self.max_tokens, temperature=self.temperature,
                              top_p=self.top_p, top_k=self.top_k, seed=self.seed)


def sse(obj) -> str:
    return f"data: {obj if isinstance(obj, str) else json.dumps(obj)}\n\n"


DASHBOARD = Path(__file__).parent / "static" / "dashboard.html"


def create_app(engine: LLMEngine, served_model_name: str | None = None) -> FastAPI:
    """The engine must already be running (engine.start()): it batches all requests together."""
    app = FastAPI(title="nanoserve", version="0.7.0")
    register_openai_routes(app, engine, served_model_name)

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/dashboard")

    @app.get("/dashboard", include_in_schema=False)
    def dashboard():
        """Live view of the engine: batch, queue, KV memory, throughput, and a load generator."""
        return FileResponse(DASHBOARD, media_type="text/html")

    @app.get("/health")
    def health():
        return {"status": "ok", "model": engine.model_name, "device": str(engine.device),
                "dtype": str(engine.dtype).removeprefix("torch."), "max_seq_len": engine.max_seq_len}

    @app.get("/stats")
    def stats():
        """Live scheduler state: batch size, queue length, KV blocks in use."""
        return engine.stats()

    @app.post("/generate")
    async def generate(req: GenerateRequest):
        messages = [m.model_dump() for m in req.messages] if req.messages is not None else None
        prompt_ids = engine.encode_prompt(req.prompt, messages)

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def on_event(ev):  # called on the engine thread
            loop.call_soon_threadsafe(queue.put_nowait, ev)

        # Bad requests (too long, bad sampling values) fail here, as a 400, before any streaming.
        try:
            handle = engine.add_request(prompt_ids, req.sampling(), on_event)
        except ValueError as e:
            raise HTTPException(400, str(e))

        if not req.stream:
            try:
                while not isinstance(ev := await queue.get(), GenerationResult):
                    pass
            except asyncio.CancelledError:
                engine.abort(handle)
                raise
            return {"text": ev.text, "finish_reason": ev.finish_reason, "usage": ev.usage(), "timings": ev.timings()}

        return StreamingResponse(stream_events(engine, handle, queue), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


async def stream_events(engine: LLMEngine, handle, queue: asyncio.Queue):
    """Relay a request's events as SSE.

    If the client disconnects, Starlette cancels this coroutine and the `finally`
    aborts the request; the scheduler drops it at the next step and frees its
    KV blocks. Nothing on this side holds a lock, so a dead client can never
    stall the engine (the Phase 2 deadlock can't come back).
    """
    finished = False
    try:
        while True:
            ev = await queue.get()
            if isinstance(ev, StreamEvent):
                if ev.text:
                    yield sse({"text": ev.text, "token_id": ev.token_id})
            elif isinstance(ev, GenerationResult):
                finished = True
                yield sse({"done": True, "finish_reason": ev.finish_reason,
                           "usage": ev.usage(), "timings": ev.timings()})
                break
        yield sse("[DONE]")
    finally:
        if not finished:
            engine.abort(handle)


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default=None, help="cuda / mps / cpu (default: best available)")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--kv-memory-gib", type=float, default=1.0, help="KV-cache pool size")
    ap.add_argument("--max-num-seqs", type=int, default=64, help="largest running batch")
    ap.add_argument("--served-model-name", default=None, help="model id reported by /v1/models")
    ap.add_argument("--triton", action="store_true", help="use the fused Triton kernels (CUDA only)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    if args.triton:
        from nanoserve import kernels

        kernels.enable_triton(True)
    engine = LLMEngine.from_pretrained(
        args.model, args.device or best_device(), getattr(torch, args.dtype), args.max_seq_len,
        kv_budget_bytes=int(args.kv_memory_gib * 2**30))
    engine.scheduler.config.max_num_seqs = args.max_num_seqs
    engine.start()
    try:
        uvicorn.run(create_app(engine, args.served_model_name), host=args.host, port=args.port)
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
