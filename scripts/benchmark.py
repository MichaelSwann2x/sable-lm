#!/usr/bin/env python3
"""Run a live HTTP benchmark against the Sable server.

The script loads a checkpoint, starts the engine and HTTP server on an
ephemeral localhost port, then sends synchronized request waves at two
concurrency levels. It records client wall time, token counts, latency
percentiles, and the engine's own scheduler and KV-cache metrics.
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sable.checkpoint import load_checkpoint
from sable.engine import Engine
from sable.server import create_server

PROMPTS = [
    "HAMLET.\nTo be, or not to be",
    "QUEEN.\nWhat, has he gone?",
    "KING.\nHow now, my lord?",
    "FIRST CITIZEN.\nHear me speak.",
    "HAMLET.\nSpeak, speak.",
    "OPHELIA.\nGood my lord,",
    "LAERTES.\nMy lord, I stand",
    "HORATIO.\nMy lord, I came",
]


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


def post_completion(port: int, model_name: str, prompt: str, max_tokens: int, seed: int):
    payload = json.dumps(
        {
            "model": model_name,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": seed,
        }
    ).encode("utf-8")
    started = time.perf_counter()
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    try:
        connection.request(
            "POST",
            "/v1/completions",
            body=payload,
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        raw = response.read()
        elapsed = time.perf_counter() - started
        if response.status != 200:
            raise RuntimeError(f"server returned {response.status}: {raw[:200]!r}")
        return elapsed, json.loads(raw.decode("utf-8"))
    finally:
        connection.close()


def get_json(port: int, path: str) -> dict:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        raw = response.read()
        if response.status != 200:
            raise RuntimeError(f"GET {path} returned {response.status}: {raw[:200]!r}")
        return json.loads(raw.decode("utf-8"))
    finally:
        connection.close()


def run_waves(
    port: int,
    model_name: str,
    *,
    requests: int,
    concurrency: int,
    max_tokens: int,
    seed_base: int,
) -> dict:
    latencies: list[float] = []
    completion_tokens = 0
    prompt_tokens = 0
    started = time.perf_counter()
    for wave_start in range(0, requests, concurrency):
        wave_size = min(concurrency, requests - wave_start)
        barrier = threading.Barrier(wave_size)

        def task(local_index: int):
            barrier.wait()
            request_index = wave_start + local_index
            prompt = PROMPTS[request_index % len(PROMPTS)]
            return post_completion(
                port,
                model_name,
                prompt,
                max_tokens,
                seed_base + request_index,
            )

        with ThreadPoolExecutor(max_workers=wave_size) as pool:
            results = list(pool.map(task, range(wave_size)))
        for elapsed, result in results:
            latencies.append(elapsed * 1000.0)
            completion_tokens += result["usage"]["completion_tokens"]
            prompt_tokens += result["usage"]["prompt_tokens"]
    wall = time.perf_counter() - started
    return {
        "concurrency": concurrency,
        "requests": requests,
        "wall_seconds": round(wall, 4),
        "completion_tokens": completion_tokens,
        "prompt_tokens": prompt_tokens,
        "tokens_per_second": round(completion_tokens / wall, 3) if wall > 0 else 0.0,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 3),
        "p50_latency_ms": round(percentile(latencies, 0.5), 3),
        "p95_latency_ms": round(percentile(latencies, 0.95), 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/sable-shakespeare")
    parser.add_argument("--requests", type=int, default=16, help="requests per concurrency level")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--max-batch-size", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--num-blocks", type=int, default=256)
    parser.add_argument("--token-budget", type=int, default=512)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--out", default="artifacts/carstair/sable-lm/benchmark.json")
    args = parser.parse_args()

    if args.requests < 1 or args.concurrency < 1:
        parser.error("--requests and --concurrency must be positive")
    if args.max_batch_size < args.concurrency:
        parser.error("--max-batch-size must be at least --concurrency")

    model, tokenizer, model_name = load_checkpoint(args.checkpoint)
    engine = Engine(
        model,
        tokenizer,
        model_name=model_name,
        max_batch_size=args.max_batch_size,
        block_size=args.block_size,
        num_blocks=args.num_blocks,
        token_budget=args.token_budget,
        seed=args.seed,
        autostart=False,
    )
    server = create_server(engine, host="127.0.0.1", port=0, request_timeout=180.0)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    engine.start()
    port = server.server_port
    try:
        results = []
        for concurrency in (1, args.concurrency):
            results.append(
                run_waves(
                    port,
                    model_name,
                    requests=args.requests,
                    concurrency=concurrency,
                    max_tokens=args.max_tokens,
                    seed_base=args.seed,
                )
            )
        metrics = get_json(port, "/metrics")
    finally:
        engine.close()
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=5)

    report = {
        "checkpoint": str(args.checkpoint),
        "model": model_name,
        "settings": {
            "requests_per_mode": args.requests,
            "max_tokens": args.max_tokens,
            "max_batch_size": args.max_batch_size,
            "block_size": args.block_size,
            "num_blocks": args.num_blocks,
            "token_budget": args.token_budget,
        },
        "results": results,
        "engine_metrics": metrics,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
