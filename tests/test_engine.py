from __future__ import annotations

import time

import pytest

from sable.engine import Engine
from sable.tokenizer import BPETokenizer


def make_engine(model, tokenizer, **overrides) -> Engine:
    params = dict(
        model_name="tiny",
        max_batch_size=4,
        block_size=8,
        num_blocks=32,
        token_budget=128,
        seed=7,
    )
    params.update(overrides)
    return Engine(model, tokenizer, **params)


def drain_stream(req) -> list[dict]:
    chunks = []
    while True:
        item = req.stream_queue.get(timeout=5)
        if item is None:
            break
        chunks.append(item)
    return chunks


def test_single_completion_is_deterministic_per_seed(tiny_model, tiny_tokenizer):
    with make_engine(tiny_model, tiny_tokenizer, max_batch_size=2) as engine:
        first = engine.generate(
            "To be",
            max_tokens=6,
            temperature=0.7,
            top_k=0,
            top_p=0.9,
            seed=42,
        )
        second = engine.generate(
            "To be",
            max_tokens=6,
            temperature=0.7,
            top_k=0,
            top_p=0.9,
            seed=42,
        )
        assert first["object"] == "text_completion"
        assert first["model"] == "tiny"
        assert first["choices"][0]["finish_reason"] in ("stop", "length")
        choice = first["choices"][0]
        usage = first["usage"]
        assert usage["prompt_tokens"] == len(tiny_tokenizer.encode("To be"))
        assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
        if choice["finish_reason"] == "length":
            assert usage["completion_tokens"] == 6
        assert isinstance(choice["text"], str)
        timings = first["timings"]
        for key in ("queue_ms", "time_to_first_token_ms", "total_ms", "tokens_per_second"):
            assert key in timings
        assert first["choices"][0]["text"] == second["choices"][0]["text"]
        assert first["usage"] == second["usage"]
        metrics = engine.metrics()
        assert metrics["requests"]["completed"] == 2
        assert metrics["scheduler"]["active_sequences"] == 0
        assert metrics["scheduler"]["queue_depth"] == 0
        assert metrics["kv_cache"]["free_blocks"] == 32


def test_submit_validation(tiny_model, tiny_tokenizer):
    engine = make_engine(tiny_model, tiny_tokenizer, autostart=False)
    try:
        with pytest.raises(ValueError):
            engine.submit(123)
        with pytest.raises(ValueError):
            engine.submit("")
        with pytest.raises(ValueError):
            engine.submit("To be", max_tokens=0)
        with pytest.raises(ValueError):
            engine.submit("To be", max_tokens=True)
        with pytest.raises(ValueError):
            engine.submit("To be", max_tokens=23)
        with pytest.raises(ValueError):
            engine.submit("To be", max_tokens=4, temperature=-0.1)
        with pytest.raises(ValueError):
            engine.submit("To be", max_tokens=4, temperature=2.1)
        with pytest.raises(ValueError):
            engine.submit("To be", max_tokens=4, temperature=True)
        with pytest.raises(ValueError):
            engine.submit("To be", max_tokens=4, top_p=0.0)
        with pytest.raises(ValueError):
            engine.submit("To be", max_tokens=4, top_p=1.1)
        with pytest.raises(ValueError):
            engine.submit("To be", max_tokens=4, top_k=-1)
        with pytest.raises(ValueError):
            engine.submit("To be", max_tokens=4, seed=-1)
        with pytest.raises(ValueError):
            engine.submit("To be", max_tokens=4, seed=True)
        with pytest.raises(ValueError):
            engine.submit("To be", max_tokens=4, stop="")
        with pytest.raises(ValueError):
            engine.submit("To be", max_tokens=4, stop=["ok", ""])
        with pytest.raises(ValueError):
            engine.submit("To be", max_tokens=4, stop=[str(i) for i in range(9)])
        with pytest.raises(ValueError):
            engine.submit("To be", max_tokens=4, stop=5)
        with pytest.raises(ValueError):
            engine.submit("To be", max_tokens=4, stream=1)
        with pytest.raises(ValueError):
            engine.generate("To be", max_tokens=4, stream=True)
    finally:
        engine.close()

    with pytest.raises(ValueError):
        Engine(tiny_model, tiny_tokenizer, max_batch_size=0)
    with pytest.raises(ValueError):
        Engine(tiny_model, tiny_tokenizer, block_size=0)
    with pytest.raises(ValueError):
        Engine(tiny_model, tiny_tokenizer, num_blocks=0)
    with pytest.raises(ValueError):
        Engine(tiny_model, tiny_tokenizer, token_budget=0)

    small = make_engine(tiny_model, tiny_tokenizer, block_size=8, num_blocks=1, autostart=False)
    try:
        with pytest.raises(ValueError):
            small.submit("To be", max_tokens=12)
    finally:
        small.close()


def test_continuous_batching_forms_batches(tiny_model, tiny_tokenizer):
    engine = make_engine(
        tiny_model,
        tiny_tokenizer,
        max_batch_size=4,
        block_size=8,
        num_blocks=32,
        token_budget=128,
        autostart=False,
    )
    try:
        requests = [
            engine.submit("To be", max_tokens=10, temperature=0.8, seed=10 + i) for i in range(6)
        ]
        engine.start()
        for req in requests:
            assert req.done.wait(timeout=5), "request timed out"
            assert req.error is None
            assert req.result is not None
        metrics = engine.metrics()
        assert metrics["requests"]["completed"] == 6
        assert metrics["scheduler"]["max_batch_size_observed"] == 4
        assert metrics["scheduler"]["avg_batch_size"] >= 2.0
        assert metrics["scheduler"]["active_sequences"] == 0
        assert metrics["scheduler"]["queue_depth"] == 0
        assert metrics["kv_cache"]["free_blocks"] == 32
        assert metrics["kv_cache"]["in_use_blocks"] == 0
        assert metrics["tokens"]["generated_total"] == sum(
            req.result["usage"]["completion_tokens"] for req in requests
        )
    finally:
        engine.close()


def test_kv_pool_limits_active_batch(tiny_model, tiny_tokenizer):
    engine = make_engine(
        tiny_model,
        tiny_tokenizer,
        max_batch_size=4,
        block_size=8,
        num_blocks=4,
        token_budget=128,
        autostart=False,
    )
    try:
        requests = [engine.submit("To be", max_tokens=12, temperature=0.0, seed=1) for _ in range(3)]
        engine.start()
        for req in requests:
            assert req.done.wait(timeout=5)
            assert req.error is None
        metrics = engine.metrics()
        assert metrics["requests"]["completed"] == 3
        assert metrics["scheduler"]["max_batch_size_observed"] == 2
        assert metrics["kv_cache"]["free_blocks"] == 4
        assert metrics["scheduler"]["active_sequences"] == 0
    finally:
        engine.close()


def test_streaming_matches_result_and_handles_multitoken_stop(tiny_model, tiny_tokenizer):
    with make_engine(tiny_model, tiny_tokenizer, max_batch_size=2) as engine:
        base_req = engine.submit("To be", max_tokens=10, temperature=0.0, seed=1)
        assert base_req.done.wait(timeout=5)
        assert base_req.error is None
        baseline_text = base_req.text
        assert baseline_text, "test model produced no text"

        boundaries = [0]
        for count in range(len(base_req.generated_ids)):
            boundaries.append(len(tiny_tokenizer.decode(base_req.generated_ids[: count + 1])))
        stop = None
        stop_index = -1
        for index in range(1, len(boundaries) - 2):
            start, end = boundaries[index], boundaries[index + 2]
            if end <= start:
                continue
            candidate = baseline_text[start:end]
            found = baseline_text.find(candidate)
            if found > 0:
                stop = candidate
                stop_index = found
                break
        assert stop is not None, "could not build a multi-token stop string with a prefix"

        req = engine.submit(
            "To be",
            max_tokens=10,
            temperature=0.0,
            seed=1,
            stop=[stop],
            stream=True,
        )
        chunks = drain_stream(req)
        assert req.done.wait(timeout=5)
        assert req.error is None
        assert chunks
        joined = "".join(chunk["choices"][0]["text"] for chunk in chunks)
        assert joined == req.text
        assert stop not in req.text
        assert req.text == baseline_text[:stop_index]
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
        assert all(chunk["choices"][0]["finish_reason"] is None for chunk in chunks[:-1])

        req2 = engine.submit("To be", max_tokens=5, temperature=0.0, seed=1, stream=True)
        chunks2 = drain_stream(req2)
        assert req2.done.wait(timeout=5)
        assert "".join(chunk["choices"][0]["text"] for chunk in chunks2) == req2.text
        assert chunks2[-1]["choices"][0]["finish_reason"] in ("stop", "length")


def test_queued_cancellation(tiny_model, tiny_tokenizer):
    engine = make_engine(tiny_model, tiny_tokenizer, autostart=False)
    try:
        req = engine.submit("To be", max_tokens=5, temperature=0.0)
        engine.cancel(req)
        engine.start()
        assert req.done.wait(timeout=5)
        assert req.error == "request cancelled"
        assert req.state == "cancelled"
        assert req.finish_reason == "cancelled"
        assert req.result is None
        metrics = engine.metrics()
        assert metrics["requests"]["cancelled"] == 1
        assert metrics["requests"]["completed"] == 0
        assert metrics["scheduler"]["queue_depth"] == 0
        assert metrics["scheduler"]["active_sequences"] == 0
        assert metrics["kv_cache"]["free_blocks"] == 32
    finally:
        engine.close()


class SlowModel:
    def __init__(self, inner, delay: float):
        self.inner = inner
        self.delay = delay
        self.config = inner.config
        self.dtype = inner.dtype

    def forward_inference(self, *args, **kwargs):
        time.sleep(self.delay)
        return self.inner.forward_inference(*args, **kwargs)


def test_tiny_temperature_does_not_fail_co_batched_request(tiny_model, tiny_tokenizer):
    engine = make_engine(tiny_model, tiny_tokenizer, max_batch_size=4, autostart=False)
    try:
        tiny_req = engine.submit("To be", max_tokens=6, temperature=1e-310, seed=1)
        greedy_req = engine.submit("To be", max_tokens=6, temperature=0.0, seed=1)
        engine.start()
        assert tiny_req.done.wait(timeout=5)
        assert greedy_req.done.wait(timeout=5)
        assert tiny_req.error is None
        assert greedy_req.error is None
        assert tiny_req.result is not None
        assert greedy_req.result is not None
        assert tiny_req.text == greedy_req.text
        metrics = engine.metrics()
        assert metrics["requests"]["completed"] == 2
        assert metrics["requests"]["failed"] == 0
        assert metrics["kv_cache"]["free_blocks"] == 32
    finally:
        engine.close()


def test_staggered_request_admitted_while_another_is_active(tiny_model, tiny_tokenizer):
    slow = SlowModel(tiny_model, delay=0.015)
    engine = make_engine(slow, tiny_tokenizer, max_batch_size=4, autostart=False)
    try:
        engine.start()
        long_req = engine.submit("To be", max_tokens=12, temperature=0.0)
        deadline = time.monotonic() + 3.0
        while long_req.admitted_at is None and time.monotonic() < deadline:
            time.sleep(0.002)
        assert long_req.admitted_at is not None
        short_req = engine.submit("To be", max_tokens=2, temperature=0.0)
        assert short_req.done.wait(timeout=5)
        assert short_req.error is None
        assert not long_req.done.is_set(), "long request finished before the short request"
        assert long_req.done.wait(timeout=5)
        assert long_req.error is None
        metrics = engine.metrics()
        assert metrics["scheduler"]["max_batch_size_observed"] >= 2
        assert metrics["requests"]["completed"] == 2
        assert metrics["kv_cache"]["free_blocks"] == 32
    finally:
        engine.close()


def test_active_cancellation_releases_blocks(tiny_model, tiny_tokenizer):
    slow = SlowModel(tiny_model, delay=0.03)
    engine = make_engine(slow, tiny_tokenizer, max_batch_size=2, autostart=False)
    try:
        engine.start()
        req = engine.submit("To be", max_tokens=8, temperature=0.0)
        deadline = time.monotonic() + 3.0
        while req.admitted_at is None and time.monotonic() < deadline:
            time.sleep(0.002)
        assert req.admitted_at is not None
        engine.cancel(req)
        assert req.done.wait(timeout=5)
        assert req.error == "request cancelled"
        assert req.state == "cancelled"
        assert req.result is None
        metrics = engine.metrics()
        assert metrics["requests"]["cancelled"] == 1
        assert metrics["requests"]["completed"] == 0
        assert metrics["kv_cache"]["free_blocks"] == 32
        assert metrics["scheduler"]["active_sequences"] == 0
    finally:
        engine.close()
