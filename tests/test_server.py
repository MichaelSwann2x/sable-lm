from __future__ import annotations

import http.client
import json
import socket
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from sable.engine import Engine
from sable.server import create_server


class LiveServer:
    def __init__(self, engine, **server_kwargs):
        self.engine = engine
        self.server = create_server(engine, host="127.0.0.1", port=0, **server_kwargs)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def port(self) -> int:
        return self.server.server_port

    def __enter__(self) -> "LiveServer":
        self.thread.start()
        self.engine.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.engine.close()
        self.thread.join(timeout=5)


def request(port, method, path, body=None, headers=None, raw_body=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    header_map = dict(headers or {})
    data = None
    if raw_body is not None:
        data = raw_body
    elif body is not None:
        data = json.dumps(body).encode("utf-8")
        header_map.setdefault("Content-Type", "application/json")
    connection.request(method, path, body=data, headers=header_map)
    response = connection.getresponse()
    raw = response.read()
    response_headers = {key.lower(): value for key, value in response.getheaders()}
    status = response.status
    connection.close()
    return status, response_headers, raw


def json_request(port, method, path, body=None, headers=None, raw_body=None):
    status, response_headers, raw = request(port, method, path, body=body, headers=headers, raw_body=raw_body)
    return status, response_headers, json.loads(raw.decode("utf-8"))


@pytest.fixture()
def live_server(tiny_model, tiny_tokenizer):
    engine = Engine(
        tiny_model,
        tiny_tokenizer,
        model_name="tiny",
        max_batch_size=4,
        block_size=8,
        num_blocks=32,
        token_budget=128,
        seed=7,
        autostart=False,
    )
    with LiveServer(engine, api_key=None, max_body_bytes=512, request_timeout=10.0) as live:
        yield live


def test_health_models_metrics_and_not_found(live_server):
    status, headers, health = json_request(live_server.port, "GET", "/health")
    assert status == 200
    assert health["status"] == "ok"
    assert health["model"] == "tiny"
    assert health["max_context_len"] == 24
    assert headers["content-type"].startswith("application/json")

    status, _, models = json_request(live_server.port, "GET", "/v1/models")
    assert status == 200
    assert models["object"] == "list"
    assert models["data"][0]["id"] == "tiny"

    status, _, metrics = json_request(live_server.port, "GET", "/metrics")
    assert status == 200
    assert metrics["model"] == "tiny"
    assert metrics["kv_cache"]["total_blocks"] == 32
    assert metrics["kv_cache"]["free_blocks"] == 32
    assert metrics["scheduler"]["token_budget"] == 128
    assert "requests" in metrics and "latency" in metrics

    status, headers, error = json_request(live_server.port, "GET", "/does-not-exist")
    assert status == 404
    assert error["error"]["code"] == 404
    assert error["error"]["type"] == "not_found_error"
    assert headers["connection"].lower() == "close"


def test_http_completion_and_seed_determinism(live_server):
    body = {
        "model": "tiny",
        "prompt": "To be",
        "max_tokens": 5,
        "temperature": 0,
        "seed": 3,
    }
    status, headers, result = json_request(live_server.port, "POST", "/v1/completions", body=body)
    assert status == 200
    assert headers["content-type"].startswith("application/json")
    assert result["object"] == "text_completion"
    assert result["model"] == "tiny"
    assert result["choices"][0]["finish_reason"] in ("stop", "length")
    assert isinstance(result["choices"][0]["text"], str)
    assert result["usage"]["total_tokens"] == result["usage"]["prompt_tokens"] + result["usage"]["completion_tokens"]
    assert "total_ms" in result["timings"]

    status, _, again = json_request(live_server.port, "POST", "/v1/completions", body=body)
    assert status == 200
    assert again["choices"][0]["text"] == result["choices"][0]["text"]
    assert again["usage"] == result["usage"]

    _, _, metrics = json_request(live_server.port, "GET", "/metrics")
    assert metrics["requests"]["completed"] == 2
    assert metrics["kv_cache"]["free_blocks"] == 32
    assert metrics["kv_cache"]["in_use_blocks"] == 0


def test_http_streaming_sse(live_server):
    body = {"prompt": "To be", "max_tokens": 4, "temperature": 0, "stream": True, "seed": 2}
    status, headers, raw = request(live_server.port, "POST", "/v1/completions", body=body)
    assert status == 200
    assert headers["content-type"].startswith("text/event-stream")
    text_body = raw.decode("utf-8")
    lines = [line[len("data: ") :] for line in text_body.splitlines() if line.startswith("data: ")]
    assert lines
    assert lines[-1] == "[DONE]"
    chunks = [json.loads(line) for line in lines[:-1]]
    assert chunks
    assert all("choices" in chunk for chunk in chunks)
    assert chunks[-1]["choices"][0]["finish_reason"] in ("stop", "length")
    assert all(chunk["choices"][0]["finish_reason"] is None for chunk in chunks[:-1])
    text = "".join(chunk["choices"][0]["text"] for chunk in chunks)
    assert isinstance(text, str)
    assert all(chunk["object"] == "text_completion" for chunk in chunks)

    _, _, metrics = json_request(live_server.port, "GET", "/metrics")
    assert metrics["requests"]["completed"] >= 1
    assert metrics["kv_cache"]["free_blocks"] == 32


def test_http_validation_errors(live_server):
    port = live_server.port
    cases = [
        (b"{bad", {"Content-Type": "application/json"}, 400),
        (b"[]", {"Content-Type": "application/json"}, 400),
        (json.dumps({"max_tokens": 4}).encode(), {"Content-Type": "application/json"}, 400),
        (json.dumps({"prompt": ["a"], "max_tokens": 4}).encode(), {"Content-Type": "application/json"}, 400),
        (json.dumps({"prompt": "To be", "max_tokens": 4, "echo": True}).encode(), {"Content-Type": "application/json"}, 400),
        (json.dumps({"prompt": "To be", "max_tokens": 4}).encode(), {}, 415),
        (json.dumps({"prompt": "To be", "max_tokens": 4}).encode(), {"Content-Type": "text/plain"}, 415),
        (json.dumps({"model": "other", "prompt": "To be", "max_tokens": 4}).encode(), {"Content-Type": "application/json"}, 404),
        (json.dumps({"prompt": "To be", "max_tokens": 0}).encode(), {"Content-Type": "application/json"}, 400),
        (json.dumps({"prompt": "To be", "max_tokens": True}).encode(), {"Content-Type": "application/json"}, 400),
        (json.dumps({"prompt": "To be", "max_tokens": 23}).encode(), {"Content-Type": "application/json"}, 400),
        (json.dumps({"prompt": "To be", "max_tokens": 4, "temperature": 5}).encode(), {"Content-Type": "application/json"}, 400),
        (json.dumps({"prompt": "x" * 600, "max_tokens": 1}).encode(), {"Content-Type": "application/json"}, 413),
    ]
    for raw_body, headers, expected in cases:
        status, _, payload = json_request(port, "POST", "/v1/completions", headers=headers, raw_body=raw_body)
        assert status == expected, (raw_body[:80], status, payload)
        assert payload["error"]["code"] == expected
        assert isinstance(payload["error"]["message"], str)

    status, headers, payload = json_request(port, "PUT", "/v1/completions")
    assert status == 405
    assert payload["error"]["code"] == 405
    assert headers["allow"] == "GET, POST"

    status, _, payload = json_request(port, "POST", "/not-a-route", body={"x": 1})
    assert status == 404
    assert payload["error"]["type"] == "not_found_error"

    _, _, metrics = json_request(port, "GET", "/metrics")
    assert metrics["kv_cache"]["free_blocks"] == 32
    assert metrics["scheduler"]["active_sequences"] == 0


def test_api_key_auth(tiny_model, tiny_tokenizer):
    engine = Engine(
        tiny_model,
        tiny_tokenizer,
        model_name="tiny",
        max_batch_size=2,
        block_size=8,
        num_blocks=16,
        token_budget=64,
        autostart=False,
    )
    with LiveServer(engine, api_key="secret-key", request_timeout=10.0) as live:
        port = live.port
        status, _, health = json_request(port, "GET", "/health")
        assert status == 200
        assert health["status"] == "ok"

        status, headers, error = json_request(port, "GET", "/v1/models")
        assert status == 401
        assert error["error"]["type"] == "authentication_error"
        assert headers["www-authenticate"] == "Bearer"

        status, _, error = json_request(
            port, "GET", "/v1/models", headers={"Authorization": "Bearer wrong"}
        )
        assert status == 401

        status, _, models = json_request(
            port, "GET", "/v1/models", headers={"Authorization": "Bearer secret-key"}
        )
        assert status == 200
        assert models["data"][0]["id"] == "tiny"

        body = {"prompt": "To be", "max_tokens": 3, "temperature": 0}
        status, _, error = json_request(port, "POST", "/v1/completions", body=body)
        assert status == 401

        status, _, result = json_request(
            port,
            "POST",
            "/v1/completions",
            body=body,
            headers={"Authorization": "Bearer secret-key"},
        )
        assert status == 200
        assert result["choices"]

        status, _, _ = json_request(port, "GET", "/metrics")
        assert status == 401
        status, _, _ = json_request(
            port, "GET", "/metrics", headers={"Authorization": "Bearer secret-key"}
        )
        assert status == 200


def raw_exchange(port, payload: bytes) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(payload)
        chunks = []
        while True:
            try:
                data = sock.recv(65536)
            except socket.timeout:
                break
            if not data:
                break
            chunks.append(data)
        return b"".join(chunks)


def parse_raw_response(raw: bytes):
    header, _, body = raw.partition(b"\r\n\r\n")
    status_line = header.split(b"\r\n", 1)[0].decode("latin1")
    return int(status_line.split()[1]), header.decode("latin1"), body


def test_keep_alive_body_framing_and_other_methods(live_server):
    port = live_server.port
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.request("GET", "/health")
        response = connection.getresponse()
        assert response.status == 200
        assert json.loads(response.read())["status"] == "ok"

        body = json.dumps({"prompt": "To be", "max_tokens": 3, "temperature": 0}).encode()
        connection.request(
            "POST",
            "/v1/completions",
            body=body,
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        assert response.status == 200
        assert json.loads(response.read())["choices"]
    finally:
        connection.close()

    missing_length = (
        b"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
        b"Content-Type: application/json\r\n\r\n"
    )
    status, _, response_body = parse_raw_response(raw_exchange(port, missing_length))
    assert status == 411
    assert json.loads(response_body)["error"]["code"] == 411

    chunked = (
        b"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
        b"Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n"
        b"2\r\n{}\r\n0\r\n\r\n"
    )
    status, _, response_body = parse_raw_response(raw_exchange(port, chunked))
    assert status == 411
    assert json.loads(response_body)["error"]["code"] == 411

    status, headers, response_body = request(port, "HEAD", "/health")
    assert status == 405
    assert headers["allow"] == "GET, POST"
    assert "content-length" in headers
    assert response_body == b""

    for method in ("TRACE", "FOO"):
        status, _, payload = json_request(port, method, "/health")
        assert status == 405
        assert payload["error"]["code"] == 405

    _, _, metrics = json_request(port, "GET", "/metrics")
    assert metrics["kv_cache"]["free_blocks"] == 32
    assert metrics["scheduler"]["active_sequences"] == 0


def test_tiny_temperature_http_returns_success(live_server):
    port = live_server.port
    tiny_body = {"prompt": "To be", "max_tokens": 4, "temperature": 1e-310, "seed": 5}
    greedy_body = {"prompt": "To be", "max_tokens": 4, "temperature": 0, "seed": 5}
    status, _, tiny_result = json_request(port, "POST", "/v1/completions", body=tiny_body)
    assert status == 200
    status, _, greedy_result = json_request(port, "POST", "/v1/completions", body=greedy_body)
    assert status == 200
    assert tiny_result["choices"][0]["text"] == greedy_result["choices"][0]["text"]
    _, _, metrics = json_request(port, "GET", "/metrics")
    assert metrics["requests"]["failed"] == 0
    assert metrics["kv_cache"]["free_blocks"] == 32


class SlowModel:
    def __init__(self, inner, delay: float):
        self.inner = inner
        self.delay = delay
        self.config = inner.config
        self.dtype = inner.dtype

    def forward_inference(self, *args, **kwargs):
        time.sleep(self.delay)
        return self.inner.forward_inference(*args, **kwargs)


def test_sse_disconnect_cancels_request(tiny_model, tiny_tokenizer):
    slow = SlowModel(tiny_model, delay=0.02)
    engine = Engine(
        slow,
        tiny_tokenizer,
        model_name="tiny",
        max_batch_size=2,
        block_size=8,
        num_blocks=16,
        token_budget=64,
        seed=7,
        autostart=False,
    )
    with LiveServer(engine, request_timeout=10.0) as live:
        port = live.port
        payload = json.dumps(
            {"prompt": "To be", "max_tokens": 20, "temperature": 0, "stream": True}
        ).encode()
        request_bytes = (
            b"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\nContent-Length: "
            + str(len(payload)).encode()
            + b"\r\n\r\n"
            + payload
        )
        sock = socket.create_connection(("127.0.0.1", port), timeout=5)
        try:
            sock.sendall(request_bytes)
            received = sock.recv(4096)
            assert b"200 OK" in received
            linger = struct.pack("hh", 1, 0) if sys.platform == "win32" else struct.pack("ii", 1, 0)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, linger)
        finally:
            sock.close()

        deadline = time.monotonic() + 5.0
        metrics = None
        while time.monotonic() < deadline:
            status, _, metrics = json_request(port, "GET", "/metrics")
            assert status == 200
            if metrics["requests"]["cancelled"] >= 1:
                break
            time.sleep(0.02)
        assert metrics is not None
        assert metrics["requests"]["cancelled"] >= 1
        assert metrics["requests"]["completed"] == 0
        assert metrics["scheduler"]["active_sequences"] == 0
        assert metrics["scheduler"]["queue_depth"] == 0
        assert metrics["kv_cache"]["free_blocks"] == 16
        assert metrics["kv_cache"]["in_use_blocks"] == 0


def test_concurrent_http_requests(tiny_model, tiny_tokenizer):
    engine = Engine(
        tiny_model,
        tiny_tokenizer,
        model_name="tiny",
        max_batch_size=4,
        block_size=8,
        num_blocks=32,
        token_budget=128,
        seed=7,
        autostart=False,
    )
    with LiveServer(engine, request_timeout=10.0) as live:
        def call(index: int):
            status, _, result = json_request(
                live.port,
                "POST",
                "/v1/completions",
                body={"prompt": "To be", "max_tokens": 4, "temperature": 0.5, "seed": index},
            )
            return status, result

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(call, range(4)))
        assert all(status == 200 for status, _ in results)
        assert all(result["choices"] for _, result in results)
        _, _, metrics = json_request(live.port, "GET", "/metrics")
        assert metrics["requests"]["completed"] == 4
        assert metrics["kv_cache"]["free_blocks"] == 32
        assert metrics["scheduler"]["active_sequences"] == 0
