"""Continuous-batching inference engine with a block-paged KV cache."""

from __future__ import annotations

import codecs
import math
import queue
import sys
import threading
import time
import traceback
import uuid
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .model import GPT
from .sampling import sample_token
from .tokenizer import BPETokenizer

MAX_STOP_STRINGS = 8


def _is_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _is_number(value) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


@dataclass(eq=False)
class Request:
    id: str
    prompt: str
    prompt_ids: list[int]
    max_tokens: int
    temperature: float
    top_k: int
    top_p: float
    seed: int | None
    stop: list[str]
    stream: bool
    created: int
    enqueued_at: float = field(default_factory=time.monotonic)
    state: str = "queued"
    cancelled: bool = False
    capacity_blocks: int = 0
    block_table: list[int] = field(default_factory=list)
    processed_len: int = 0
    generated_ids: list[int] = field(default_factory=list)
    last_token: int | None = None
    text: str = ""
    emitted_len: int = 0
    finish_reason: str | None = None
    error: str | None = None
    admitted_at: float | None = None
    first_token_at: float | None = None
    finished_at: float | None = None
    rng: np.random.Generator | None = None
    decoder: object | None = None
    done: threading.Event = field(default_factory=threading.Event)
    stream_queue: queue.Queue | None = None
    result: dict | None = None

    def cancel(self) -> None:
        self.cancelled = True


class KVCachePool:
    """Fixed-size KV blocks shared by all sequences in the engine."""

    def __init__(
        self,
        n_layers: int,
        n_heads: int,
        head_dim: int,
        num_blocks: int,
        block_size: int,
        dtype=np.float32,
    ):
        if n_layers < 1 or n_heads < 1 or head_dim < 1:
            raise ValueError("model dimensions must be positive")
        if num_blocks < 1 or block_size < 1:
            raise ValueError("num_blocks and block_size must be positive")
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.k = np.zeros((n_layers, num_blocks, block_size, n_heads, head_dim), dtype=dtype)
        self.v = np.zeros_like(self.k)
        self._free = list(range(num_blocks - 1, -1, -1))

    @property
    def free_count(self) -> int:
        return len(self._free)

    @property
    def in_use_count(self) -> int:
        return self.num_blocks - len(self._free)

    def allocate(self, count: int) -> list[int]:
        if count < 0:
            raise ValueError("count must be non-negative")
        if count > len(self._free):
            raise RuntimeError("KV cache pool exhausted")
        return [self._free.pop() for _ in range(count)]

    def release(self, block_ids: list[int]) -> None:
        for block_id in block_ids:
            self._free.append(int(block_id))


class Engine:
    """Runs continuous batching over a paged KV cache on one engine thread."""

    def __init__(
        self,
        model: GPT,
        tokenizer: BPETokenizer,
        *,
        model_name: str = "sable",
        max_batch_size: int = 8,
        block_size: int = 16,
        num_blocks: int = 256,
        token_budget: int = 512,
        seed: int = 1337,
        autostart: bool = True,
    ):
        if tokenizer.vocab_size != model.config.vocab_size:
            raise ValueError("tokenizer vocab size does not match the model")
        if not _is_int(max_batch_size) or max_batch_size < 1:
            raise ValueError("max_batch_size must be a positive integer")
        if not _is_int(block_size) or block_size < 1:
            raise ValueError("block_size must be a positive integer")
        if not _is_int(num_blocks) or num_blocks < 1:
            raise ValueError("num_blocks must be a positive integer")
        if not _is_int(token_budget) or token_budget < 1:
            raise ValueError("token_budget must be a positive integer")
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = str(model_name)
        self.max_batch_size = int(max_batch_size)
        self.block_size = int(block_size)
        self.num_blocks = int(num_blocks)
        self.token_budget = int(token_budget)
        self.max_context_len = model.config.max_seq_len
        self.pool = KVCachePool(
            model.config.n_layers,
            model.config.n_heads,
            model.config.head_dim,
            self.num_blocks,
            self.block_size,
            dtype=model.dtype,
        )
        self._incoming: queue.Queue[Request] = queue.Queue()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._state_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._started = False
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="sable-engine", daemon=True)
        self._master_rng = np.random.default_rng(seed)
        self._live_active: set[Request] = set()
        self._stats = {
            "started_at": time.monotonic(),
            "requests_total": 0,
            "requests_completed": 0,
            "requests_failed": 0,
            "requests_cancelled": 0,
            "generated_tokens_total": 0,
            "prompt_tokens_total": 0,
            "processed_tokens_total": 0,
            "scheduler_steps": 0,
            "total_batch_size": 0,
            "max_batch_size_observed": 0,
            "forward_seconds_total": 0.0,
            "step_seconds_total": 0.0,
            "ttft_ms_total": 0.0,
            "ttft_count": 0,
            "latency_ms_total": 0.0,
            "latency_count": 0,
            "queue_depth": 0,
            "active_sequences": 0,
        }
        self.config = {
            "max_batch_size": self.max_batch_size,
            "block_size": self.block_size,
            "num_blocks": self.num_blocks,
            "token_budget": self.token_budget,
            "max_context_len": self.max_context_len,
            "kv_cache_tokens": self.num_blocks * self.block_size,
        }
        if autostart:
            self.start()

    def start(self) -> None:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("engine is closed")
            if self._started:
                return
            self._started = True
            self._thread.start()

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            started = self._started
        self._stop.set()
        self._wake.set()
        if started:
            self._thread.join(timeout=10.0)
            if self._thread.is_alive():
                raise RuntimeError("engine thread did not stop")
        else:
            while True:
                try:
                    req = self._incoming.get_nowait()
                except queue.Empty:
                    break
                self._fail_queued(req, "engine stopped")

    def __enter__(self) -> "Engine":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def submit(
        self,
        prompt: str,
        *,
        max_tokens: int = 64,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        seed: int | None = None,
        stop: str | list[str] | tuple[str, ...] | None = None,
        stream: bool = False,
    ) -> Request:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("engine is closed")
        if not isinstance(prompt, str):
            raise ValueError("prompt must be a string")
        if not _is_int(max_tokens) or max_tokens < 1:
            raise ValueError("max_tokens must be an integer of at least 1")
        max_tokens = int(max_tokens)
        if not _is_number(temperature):
            raise ValueError("temperature must be a number")
        temperature = float(temperature)
        if not math.isfinite(temperature) or not 0.0 <= temperature <= 2.0:
            raise ValueError("temperature must be between 0 and 2")
        if not _is_int(top_k) or top_k < 0:
            raise ValueError("top_k must be a non-negative integer")
        top_k = int(top_k)
        if not _is_number(top_p):
            raise ValueError("top_p must be a number")
        top_p = float(top_p)
        if not math.isfinite(top_p) or not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if seed is not None:
            if not _is_int(seed) or not 0 <= int(seed) <= 2**63 - 1:
                raise ValueError("seed must be an integer between 0 and 2^63 - 1, or null")
            seed = int(seed)
        if not isinstance(stream, bool):
            raise ValueError("stream must be a boolean")
        if stop is None:
            stops: list[str] = []
        elif isinstance(stop, str):
            stops = [stop]
        elif isinstance(stop, (list, tuple)):
            stops = list(stop)
        else:
            raise ValueError("stop must be a string or a list of strings")
        if len(stops) > MAX_STOP_STRINGS:
            raise ValueError(f"at most {MAX_STOP_STRINGS} stop strings are allowed")
        for item in stops:
            if not isinstance(item, str) or item == "":
                raise ValueError("stop strings must be non-empty strings")
            if len(item) > 1024:
                raise ValueError("stop strings must be at most 1024 characters")
        stops = list(dict.fromkeys(stops))

        prompt_ids = self.tokenizer.encode(prompt)
        if not prompt_ids:
            raise ValueError("prompt must contain at least one token")
        if len(prompt_ids) + max_tokens > self.max_context_len:
            raise ValueError(
                f"prompt tokens ({len(prompt_ids)}) + max_tokens ({max_tokens}) "
                f"exceed the context length of {self.max_context_len}"
            )
        capacity_blocks = math.ceil((len(prompt_ids) + max_tokens) / self.block_size)
        if capacity_blocks > self.num_blocks:
            raise ValueError(
                f"request needs {capacity_blocks} KV blocks but the pool has {self.num_blocks}"
            )

        req = Request(
            id=f"cmpl-{uuid.uuid4().hex[:24]}",
            prompt=prompt,
            prompt_ids=prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
            stop=stops,
            stream=stream,
            created=int(time.time()),
            capacity_blocks=capacity_blocks,
            stream_queue=queue.Queue() if stream else None,
        )
        with self._state_lock:
            if self._closed:
                raise RuntimeError("engine is closed")
            with self._stats_lock:
                self._stats["requests_total"] += 1
                self._stats["queue_depth"] += 1
            self._incoming.put(req)
        self._wake.set()
        return req

    def cancel(self, req: Request) -> None:
        req.cancel()
        self._wake.set()

    def generate(self, prompt: str, **kwargs) -> dict:
        if kwargs.get("stream", False):
            raise ValueError("generate does not accept stream=True; use submit and read stream_queue")
        if not self._started:
            self.start()
        req = self.submit(prompt, **kwargs)
        req.done.wait()
        if req.error is not None:
            raise RuntimeError(req.error)
        return req.result

    # ------------------------------------------------------------------
    # Engine thread internals
    # ------------------------------------------------------------------

    def _run(self) -> None:
        pending: deque[Request] = deque()
        active: list[Request] = []
        try:
            while not self._stop.is_set():
                while True:
                    try:
                        pending.append(self._incoming.get_nowait())
                    except queue.Empty:
                        break
                if not active and not pending:
                    self._wake.clear()
                    if self._incoming.empty() and not self._stop.is_set():
                        self._wake.wait(timeout=0.1)
                    continue
                try:
                    active = self._step(active, pending)
                except Exception:
                    traceback.print_exc(file=sys.stderr)
                    for req in list(self._live_active):
                        self._fail_active(req, "generation failed")
                    active = []
                    while pending:
                        self._fail_queued(pending.popleft(), "generation failed")
        finally:
            while True:
                try:
                    pending.append(self._incoming.get_nowait())
                except queue.Empty:
                    break
            for req in list(self._live_active):
                self._fail_active(req, "engine stopped")
            active = []
            while pending:
                self._fail_queued(pending.popleft(), "engine stopped")

    def _step(self, active: list[Request], pending: deque[Request]) -> list[Request]:
        # Drop cancelled requests that are already active.
        filtered_active = []
        for req in active:
            if req.cancelled:
                self._fail_active(req, "request cancelled", cancelled=True)
            else:
                filtered_active.append(req)
        active = filtered_active

        new_seqs: list[Request] = []
        budget = len(active)
        while pending and (len(active) + len(new_seqs)) < self.max_batch_size:
            req = pending[0]
            if req.cancelled:
                pending.popleft()
                self._fail_queued(req, "request cancelled", cancelled=True)
                continue
            prompt_len = len(req.prompt_ids)
            if (active or new_seqs) and budget + prompt_len > self.token_budget:
                break
            if self.pool.free_count < req.capacity_blocks:
                break
            pending.popleft()
            block_table = self.pool.allocate(req.capacity_blocks)
            req.block_table = block_table
            req.admitted_at = time.monotonic()
            req.state = "active"
            req.rng = (
                np.random.default_rng(req.seed)
                if req.seed is not None
                else np.random.default_rng(int(self._master_rng.integers(0, 2**63 - 1)))
            )
            req.decoder = codecs.getincrementaldecoder("utf-8")("replace")
            budget += prompt_len
            new_seqs.append(req)
            self._live_active.add(req)
            with self._stats_lock:
                self._stats["queue_depth"] -= 1
                self._stats["active_sequences"] += 1

        batch = active + new_seqs
        if not batch:
            return active

        new_ids = {id(req) for req in new_seqs}
        chunks: list[list[int]] = []
        for req in batch:
            if id(req) in new_ids:
                chunks.append(list(req.prompt_ids))
            else:
                if req.last_token is None:
                    raise RuntimeError("active request is missing its pending token")
                chunks.append([int(req.last_token)])
        batch_size = len(batch)
        max_new = max(len(chunk) for chunk in chunks)
        tokens = np.zeros((batch_size, max_new), dtype=np.int64)
        valid_mask = np.zeros((batch_size, max_new), dtype=bool)
        past_lens = np.zeros(batch_size, dtype=np.int64)
        for i, (req, chunk) in enumerate(zip(batch, chunks)):
            n = len(chunk)
            tokens[i, max_new - n :] = chunk
            valid_mask[i, max_new - n :] = True
            past_lens[i] = req.processed_len
        max_past = int(np.max(past_lens))
        past_kv = self._gather_past(batch, max_past) if max_past > 0 else None

        step_started = time.perf_counter()
        forward_started = time.perf_counter()
        logits, new_kv = self.model.forward_inference(
            tokens,
            past_kv=past_kv,
            past_lens=past_lens,
            valid_mask=valid_mask,
            return_cache=True,
        )
        forward_seconds = time.perf_counter() - forward_started

        for i, (req, chunk) in enumerate(zip(batch, chunks)):
            n = len(chunk)
            self._append_kv(req, new_kv, i, max_new - n, n)
            req.processed_len += n

        next_active: list[Request] = []
        for i, req in enumerate(batch):
            if req.cancelled:
                self._fail_active(req, "request cancelled", cancelled=True)
                continue
            try:
                token_id = sample_token(
                    logits[i, max_new - 1, :],
                    req.rng,
                    temperature=req.temperature,
                    top_k=req.top_k,
                    top_p=req.top_p,
                )
                now = time.monotonic()
                if req.first_token_at is None:
                    req.first_token_at = now
                    with self._stats_lock:
                        self._stats["ttft_ms_total"] += (now - req.enqueued_at) * 1000.0
                        self._stats["ttft_count"] += 1
                finish_reason = self._accept_token(req, token_id)
            except Exception:
                traceback.print_exc(file=sys.stderr)
                self._fail_active(req, "generation failed")
                continue
            if finish_reason is None:
                req.last_token = token_id
                next_active.append(req)
            else:
                self._complete_active(req, finish_reason)

        step_seconds = time.perf_counter() - step_started
        with self._stats_lock:
            self._stats["scheduler_steps"] += 1
            self._stats["total_batch_size"] += batch_size
            self._stats["max_batch_size_observed"] = max(
                self._stats["max_batch_size_observed"], batch_size
            )
            self._stats["processed_tokens_total"] += int(np.sum(valid_mask))
            self._stats["forward_seconds_total"] += forward_seconds
            self._stats["step_seconds_total"] += step_seconds
        return next_active

    def _gather_past(self, batch: list[Request], max_past: int):
        cfg = self.model.config
        batch_size = len(batch)
        dense: list[tuple[np.ndarray, np.ndarray]] = []
        for layer in range(cfg.n_layers):
            keys = np.zeros(
                (batch_size, cfg.n_heads, max_past, cfg.head_dim), dtype=self.model.dtype
            )
            values = np.zeros_like(keys)
            for i, req in enumerate(batch):
                length = req.processed_len
                if length == 0:
                    continue
                blocks_needed = math.ceil(length / self.block_size)
                block_ids = np.asarray(req.block_table[:blocks_needed], dtype=np.int64)
                block_k = self.pool.k[layer, block_ids]
                block_v = self.pool.v[layer, block_ids]
                flat_k = block_k.reshape(blocks_needed * self.block_size, cfg.n_heads, cfg.head_dim)[
                    :length
                ]
                flat_v = block_v.reshape(blocks_needed * self.block_size, cfg.n_heads, cfg.head_dim)[
                    :length
                ]
                offset = max_past - length
                keys[i, :, offset:, :] = flat_k.transpose(1, 0, 2)
                values[i, :, offset:, :] = flat_v.transpose(1, 0, 2)
            dense.append((keys, values))
        return dense

    def _append_kv(
        self,
        req: Request,
        new_kv: list[tuple[np.ndarray, np.ndarray]],
        batch_index: int,
        start_col: int,
        count: int,
    ) -> None:
        start_pos = req.processed_len
        if start_pos + count > len(req.block_table) * self.block_size:
            raise RuntimeError("KV cache reservation exceeded")
        for layer, (keys, values) in enumerate(new_kv):
            layer_k = keys[batch_index, :, start_col : start_col + count, :]
            layer_v = values[batch_index, :, start_col : start_col + count, :]
            for j in range(count):
                pos = start_pos + j
                block_index = pos // self.block_size
                offset = pos % self.block_size
                block_id = req.block_table[block_index]
                self.pool.k[layer, block_id, offset] = layer_k[:, j, :]
                self.pool.v[layer, block_id, offset] = layer_v[:, j, :]

    @staticmethod
    def _find_stop(text: str, stops: list[str]) -> int | None:
        best: int | None = None
        for stop in stops:
            index = text.find(stop)
            if index >= 0 and (best is None or index < best):
                best = index
        return best

    def _push_chunk(self, req: Request, text: str, finish_reason: str | None) -> None:
        if req.stream_queue is None:
            return
        req.stream_queue.put(
            {
                "id": req.id,
                "object": "text_completion",
                "created": req.created,
                "model": self.model_name,
                "choices": [
                    {
                        "text": text,
                        "index": 0,
                        "logprobs": None,
                        "finish_reason": finish_reason,
                    }
                ],
            }
        )

    def _accept_token(self, req: Request, token_id: int) -> str | None:
        token_id = int(token_id)
        req.generated_ids.append(token_id)
        finish_reason: str | None = None
        if token_id == self.tokenizer.eos_id:
            finish_reason = "stop"
        else:
            piece = req.decoder.decode(self.tokenizer.token_bytes(token_id), final=False)
            if piece:
                req.text += piece
            hit = self._find_stop(req.text, req.stop)
            if hit is not None:
                req.text = req.text[:hit]
                finish_reason = "stop"
            elif len(req.generated_ids) >= req.max_tokens:
                finish_reason = "length"
                tail = req.decoder.decode(b"", final=True)
                if tail:
                    req.text += tail
                    hit = self._find_stop(req.text, req.stop)
                    if hit is not None:
                        req.text = req.text[:hit]
                        finish_reason = "stop"

        if req.stream_queue is not None:
            if finish_reason is None:
                hold = max((len(item) for item in req.stop), default=0) - 1
                if hold < 0:
                    hold = 0
                safe_len = max(req.emitted_len, len(req.text) - hold)
                if safe_len > req.emitted_len:
                    delta = req.text[req.emitted_len : safe_len]
                    req.emitted_len = safe_len
                    self._push_chunk(req, delta, None)
            else:
                delta = req.text[req.emitted_len :]
                req.emitted_len = len(req.text)
                self._push_chunk(req, delta, finish_reason)
        return finish_reason

    def _build_result(self, req: Request, finish_reason: str) -> dict:
        finished_at = req.finished_at or time.monotonic()
        admitted_at = req.admitted_at or req.enqueued_at
        total_ms = (finished_at - req.enqueued_at) * 1000.0
        queue_ms = max(0.0, (admitted_at - req.enqueued_at) * 1000.0)
        ttft_ms = (
            (req.first_token_at - req.enqueued_at) * 1000.0
            if req.first_token_at is not None
            else None
        )
        generation_seconds = max(1e-9, finished_at - admitted_at)
        return {
            "id": req.id,
            "object": "text_completion",
            "created": req.created,
            "model": self.model_name,
            "choices": [
                {
                    "text": req.text,
                    "index": 0,
                    "logprobs": None,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": len(req.prompt_ids),
                "completion_tokens": len(req.generated_ids),
                "total_tokens": len(req.prompt_ids) + len(req.generated_ids),
            },
            "timings": {
                "queue_ms": round(queue_ms, 3),
                "time_to_first_token_ms": round(ttft_ms, 3) if ttft_ms is not None else None,
                "total_ms": round(total_ms, 3),
                "tokens_per_second": round(len(req.generated_ids) / generation_seconds, 3),
            },
        }

    def _complete_active(self, req: Request, finish_reason: str) -> None:
        if req.done.is_set():
            return
        req.finish_reason = finish_reason
        req.state = "finished"
        req.finished_at = time.monotonic()
        self.pool.release(req.block_table)
        req.block_table = []
        self._live_active.discard(req)
        req.result = self._build_result(req, finish_reason)
        with self._stats_lock:
            self._stats["requests_completed"] += 1
            self._stats["active_sequences"] -= 1
            self._stats["generated_tokens_total"] += len(req.generated_ids)
            self._stats["prompt_tokens_total"] += len(req.prompt_ids)
            self._stats["latency_ms_total"] += (req.finished_at - req.enqueued_at) * 1000.0
            self._stats["latency_count"] += 1
        if req.stream_queue is not None:
            req.stream_queue.put(None)
        req.done.set()

    def _fail_active(self, req: Request, message: str, *, cancelled: bool = False) -> None:
        if req.done.is_set():
            return
        self.pool.release(req.block_table)
        req.block_table = []
        self._live_active.discard(req)
        req.error = message
        req.finish_reason = "cancelled" if cancelled else "error"
        req.state = "cancelled" if cancelled else "failed"
        req.finished_at = time.monotonic()
        with self._stats_lock:
            self._stats["active_sequences"] -= 1
            if cancelled:
                self._stats["requests_cancelled"] += 1
            else:
                self._stats["requests_failed"] += 1
        if req.stream_queue is not None:
            req.stream_queue.put(
                {
                    "error": {
                        "message": message,
                        "type": "cancelled" if cancelled else "server_error",
                    }
                }
            )
            req.stream_queue.put(None)
        req.done.set()

    def _fail_queued(self, req: Request, message: str, *, cancelled: bool = False) -> None:
        if req.done.is_set():
            return
        req.error = message
        req.finish_reason = "cancelled" if cancelled else "error"
        req.state = "cancelled" if cancelled else "failed"
        req.finished_at = time.monotonic()
        with self._stats_lock:
            self._stats["queue_depth"] -= 1
            if cancelled:
                self._stats["requests_cancelled"] += 1
            else:
                self._stats["requests_failed"] += 1
        if req.stream_queue is not None:
            req.stream_queue.put(
                {
                    "error": {
                        "message": message,
                        "type": "cancelled" if cancelled else "server_error",
                    }
                }
            )
            req.stream_queue.put(None)
        req.done.set()

    def metrics(self) -> dict:
        with self._stats_lock:
            s = dict(self._stats)
        uptime = time.monotonic() - s["started_at"]
        steps = s["scheduler_steps"]
        forward_seconds = s["forward_seconds_total"]
        return {
            "model": self.model_name,
            "uptime_seconds": round(uptime, 3),
            "requests": {
                "total": s["requests_total"],
                "completed": s["requests_completed"],
                "failed": s["requests_failed"],
                "cancelled": s["requests_cancelled"],
            },
            "tokens": {
                "prompt_total": s["prompt_tokens_total"],
                "generated_total": s["generated_tokens_total"],
                "processed_total": s["processed_tokens_total"],
                "generated_per_second": round(s["generated_tokens_total"] / uptime, 3)
                if uptime > 0
                else 0.0,
            },
            "scheduler": {
                "steps": steps,
                "avg_batch_size": round(s["total_batch_size"] / steps, 3) if steps else 0.0,
                "max_batch_size_observed": s["max_batch_size_observed"],
                "queue_depth": s["queue_depth"],
                "active_sequences": s["active_sequences"],
                "token_budget": self.token_budget,
            },
            "latency": {
                "avg_time_to_first_token_ms": round(s["ttft_ms_total"] / s["ttft_count"], 3)
                if s["ttft_count"]
                else None,
                "avg_total_ms": round(s["latency_ms_total"] / s["latency_count"], 3)
                if s["latency_count"]
                else None,
            },
            "performance": {
                "forward_seconds": round(forward_seconds, 4),
                "forward_tokens_per_second": round(s["processed_tokens_total"] / forward_seconds, 3)
                if forward_seconds > 0
                else None,
                "avg_step_ms": round(1000.0 * s["step_seconds_total"] / steps, 3) if steps else None,
            },
            "kv_cache": {
                "total_blocks": self.num_blocks,
                "free_blocks": self.pool.free_count,
                "in_use_blocks": self.pool.in_use_count,
                "block_size": self.block_size,
                "capacity_tokens": self.num_blocks * self.block_size,
            },
            "config": dict(self.config),
        }
