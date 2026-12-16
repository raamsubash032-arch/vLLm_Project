"""Phase 7 tests: the OpenAI-compatible API, checked with the official `openai` client."""

import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanoserve.openai_api import StopMatcher  # noqa: E402
from test_engine import MODEL, real_model  # noqa: E402


# ------------------------------------------------------------------ stop strings


def run_matcher(stops, chunks):
    m = StopMatcher(stops)
    out, hit = [], False
    for c in chunks:
        text, hit = m.feed(c)
        out.append(text)
        if hit:
            break
    if not hit:
        out.append(m.flush())
    return "".join(out), hit


def test_stop_string_split_across_chunks():
    assert run_matcher(["<|end|>"], ["Hello wor", "ld<|e", "nd|> ignored"]) == ("Hello world", True)


def test_partial_stop_prefix_is_released_when_it_does_not_complete():
    m = StopMatcher(["STOP"])
    assert m.feed("abc ST") == ("abc ", False)  # "ST" held back: might become STOP
    assert m.feed("ART") == ("START", False)    # it didn't
    assert run_matcher(["STOP"], ["no stop here, ST"]) == ("no stop here, ST", False)


def test_earliest_of_several_stops_wins_and_no_stops_passes_through():
    assert run_matcher(["\n\n", "END"], ["one END two\n\nthree"]) == ("one ", True)
    assert run_matcher([], ["a", "b"]) == ("ab", False)


# ------------------------------------------------------------------ the API, end to end


@pytest.fixture(scope="module")
def setup():
    pytest.importorskip("openai")
    if os.environ.get("NANOSERVE_SKIP_PARITY") == "1":
        pytest.skip("real model disabled")
    from fastapi.testclient import TestClient
    from openai import OpenAI

    from nanoserve.engine import Engine
    from nanoserve.llm_engine import LLMEngine
    from nanoserve.server import create_app

    engine = Engine(MODEL, device="cpu", dtype=torch.float32, max_seq_len=1024)
    llm = LLMEngine.from_engine(engine, num_blocks=128).start()
    http = TestClient(create_app(llm, served_model_name="nanoserve-test"))
    client = OpenAI(base_url="http://testserver/v1", api_key="unused", http_client=http, max_retries=0)
    yield engine, client, http
    llm.shutdown()


MSGS = [{"role": "user", "content": "List three primary colors, comma separated."}]


@real_model
def test_models_endpoint(setup):
    _, client, _ = setup
    models = client.models.list().data
    assert [m.id for m in models] == ["nanoserve-test"]


@real_model
def test_chat_completion_matches_engine_and_stream_matches_nonstream(setup):
    from nanoserve.sampling import SamplingParams

    engine, client, _ = setup
    r = client.chat.completions.create(model="nanoserve-test", messages=MSGS, temperature=0, max_tokens=30)
    expected = engine.generate(engine.encode_prompt(messages=MSGS), SamplingParams(max_tokens=30))
    assert r.object == "chat.completion" and r.id.startswith("chatcmpl-")
    assert r.choices[0].message.role == "assistant"
    assert r.choices[0].message.content == expected.text
    assert r.choices[0].finish_reason == expected.finish_reason
    assert r.usage.completion_tokens == expected.completion_tokens
    assert r.usage.prompt_tokens == len(engine.encode_prompt(messages=MSGS))

    chunks = list(client.chat.completions.create(model="nanoserve-test", messages=MSGS, temperature=0,
                                                 max_tokens=30, stream=True,
                                                 stream_options={"include_usage": True}))
    assert chunks[0].choices[0].delta.role == "assistant"
    text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    assert text == expected.text
    finals = [c.choices[0].finish_reason for c in chunks if c.choices and c.choices[0].finish_reason]
    assert finals == [expected.finish_reason]
    assert chunks[-1].choices == [] and chunks[-1].usage.completion_tokens == expected.completion_tokens


@real_model
def test_stop_sequence_truncates_and_reports_stop(setup):
    _, client, _ = setup
    full = client.chat.completions.create(model="m", messages=MSGS, temperature=0, max_tokens=30)
    text = full.choices[0].message.content
    words = text.split()
    assert len(words) >= 3, text
    stop = words[2]  # a word in the middle of the greedy answer
    cut = text[: text.index(stop)]
    for stream in (False, True):
        if stream:
            chunks = list(client.chat.completions.create(model="m", messages=MSGS, temperature=0, max_tokens=30,
                                                         stop=[stop], stream=True))
            got = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
            reason = [c.choices[0].finish_reason for c in chunks if c.choices and c.choices[0].finish_reason][0]
        else:
            r = client.chat.completions.create(model="m", messages=MSGS, temperature=0, max_tokens=30, stop=stop)
            got, reason = r.choices[0].message.content, r.choices[0].finish_reason
        assert got == cut and reason == "stop"


@real_model
def test_legacy_completions(setup):
    _, client, _ = setup
    r = client.completions.create(model="m", prompt="1, 2, 3, 4,", max_tokens=6, temperature=0)
    assert r.object == "text_completion" and r.usage.completion_tokens == 6
    streamed = "".join(c.choices[0].text for c in client.completions.create(
        model="m", prompt="1, 2, 3, 4,", max_tokens=6, temperature=0, stream=True) if c.choices)
    assert streamed == r.choices[0].text


@real_model
def test_ignore_eos_extension_generates_exactly_max_tokens(setup):
    _, client, _ = setup
    short = client.chat.completions.create(model="m", messages=[{"role": "user", "content": "Say hi."}],
                                           temperature=0, max_tokens=60)
    assert short.choices[0].finish_reason == "stop" and short.usage.completion_tokens < 60
    full = client.chat.completions.create(model="m", messages=[{"role": "user", "content": "Say hi."}],
                                          temperature=0, max_tokens=60, extra_body={"ignore_eos": True})
    assert full.choices[0].finish_reason == "length" and full.usage.completion_tokens == 60


@real_model
def test_seeded_sampling_is_reproducible(setup):
    _, client, _ = setup
    kw = dict(model="m", messages=MSGS, temperature=0.9, top_p=0.95, max_tokens=20, seed=42)
    a = client.chat.completions.create(**kw).choices[0].message.content
    b = client.chat.completions.create(**kw).choices[0].message.content
    assert a == b


@real_model
def test_errors_use_openai_format(setup):
    import openai

    _, client, http = setup
    with pytest.raises(openai.BadRequestError, match="n=1"):
        client.chat.completions.create(model="m", messages=MSGS, n=2)
    with pytest.raises(openai.BadRequestError) as e:
        client.chat.completions.create(model="m", messages=MSGS, max_tokens=5000)
    assert e.value.code == "context_length_exceeded"
    r = http.post("/v1/chat/completions", json={"model": "m"})  # no messages
    assert r.status_code == 400 and r.json()["error"]["param"] == "messages"
    r = http.post("/v1/chat/completions", json={"model": "m", "messages": MSGS, "temperature": 3})
    assert r.status_code == 400 and r.json()["error"]["type"] == "invalid_request_error"


@real_model
def test_dashboard_and_stats(setup):
    _, client, http = setup
    page = http.get("/dashboard")
    assert page.status_code == 200 and "nanoserve" in page.text and "/stats" in page.text
    assert http.get("/", follow_redirects=False).headers["location"] == "/dashboard"
    client.chat.completions.create(model="m", messages=MSGS, temperature=0, max_tokens=5)
    s = http.get("/stats").json()
    for key in ("running", "waiting", "kv_blocks_used", "tokens_per_s", "step_ms", "steps", "requests",
                "max_num_seqs", "uptime_s"):
        assert key in s, key
    assert s["steps"] > 0 and s["kv_blocks_used"] == 0 and s["requests"] == []
