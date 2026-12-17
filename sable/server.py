"""HTTP server for the Sable inference engine (stdlib only)."""

from __future__ import annotations

import hmac
import json
import queue
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from . import __version__
from .engine import Engine

ALLOWED_FIELDS = {"model", "prompt", "max_tokens", "temperature", "top_k", "top_p", "seed", "stop", "stream"}


class ApiError(Exception):
    def __init__(self, status: int, message: str, error_type: str = "invalid_request_error", headers: dict | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.error_type = error_type
        self.headers = headers or {}


class SableHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address: tuple[str, int],
        engine: Engine,
        *,
        api_key: str | None = None,
        max_body_bytes: int = 1_048_576,
        request_timeout: float = 300.0,
    ):
        self.engine = engine
        self.api_key = api_key or None
        self.max_body_bytes = int(max_body_bytes)
        self.request_timeout = float(request_timeout)
        super().__init__(address, SableRequestHandler)


class SableRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = f"Sable/{__version__}"
    sys_version = ""

    def version_string(self) -> str:
        return self.server_version

    def log_message(self, format: str, *args) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), format % args))

    def _check_auth(self) -> None:
        expected_key = self.server.api_key
        if not expected_key:
            return
        header = self.headers.get("Authorization", "")
        expected = f"Bearer {expected_key}"
        if not hmac.compare_digest(header.encode("utf-8"), expected.encode("utf-8")):
            raise ApiError(
                401,
                "missing or invalid API key",
                "authentication_error",
                headers={"WWW-Authenticate": "Bearer"},
            )

    def _send_json(self, status: int, payload: dict, headers: dict | None = None) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _send_api_error(self, error: ApiError) -> None:
        self.close_connection = True
        headers = dict(error.headers or {})
        headers["Connection"] = "close"
        self._send_json(
            error.status,
            {"error": {"message": error.message, "type": error.error_type, "code": error.status}},
            headers=headers,
        )

    def _read_body(self) -> bytes:
        transfer_encoding = self.headers.get("Transfer-Encoding")
        if transfer_encoding:
            raise ApiError(411, "Transfer-Encoding is not supported; send Content-Length")
        length_header = self.headers.get("Content-Length")
        if length_header is None:
            raise ApiError(411, "Content-Length is required")
        try:
            length = int(length_header)
        except ValueError as exc:
            raise ApiError(400, "invalid Content-Length header") from exc
        if length < 0:
            raise ApiError(400, "invalid Content-Length header")
        if length > self.server.max_body_bytes:
            raise ApiError(413, f"request body exceeds {self.server.max_body_bytes} bytes")
        return self.rfile.read(length)

    def _read_json(self) -> dict:
        content_type = self.headers.get("Content-Type", "").split(";")[0].strip().lower()
        if content_type != "application/json":
            raise ApiError(415, "Content-Type must be application/json")
        raw = self._read_body()
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ApiError(400, "request body must be valid JSON") from exc
        if not isinstance(parsed, dict):
            raise ApiError(400, "request body must be a JSON object")
        return parsed

    def _handle(self, action) -> None:
        try:
            action()
        except ApiError as error:
            self._send_api_error(error)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
        except Exception:
            traceback.print_exc(file=sys.stderr)
            try:
                self._send_json(
                    500,
                    {
                        "error": {
                            "message": "internal server error",
                            "type": "server_error",
                            "code": 500,
                        }
                    },
                )
            except OSError:
                self.close_connection = True

    def do_GET(self) -> None:
        self._handle(self._get)

    def do_POST(self) -> None:
        self._handle(self._post)

    def do_PUT(self) -> None:
        self._method_not_allowed()

    def do_DELETE(self) -> None:
        self._method_not_allowed()

    def do_PATCH(self) -> None:
        self._method_not_allowed()

    def do_OPTIONS(self) -> None:
        self._method_not_allowed()

    def __getattr__(self, name: str):
        if name.startswith("do_"):
            return self._method_not_allowed
        raise AttributeError(name)

    def _method_not_allowed(self) -> None:
        try:
            self._read_body()
        except ApiError:
            pass
        body = json.dumps(
            {"error": {"message": "method not allowed", "type": "invalid_request_error", "code": 405}},
            separators=(",", ":"),
        ).encode("utf-8")
        self.send_response(405)
        self.send_header("Allow", "GET, POST")
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        if self.command == "HEAD":
            return
        try:
            self.wfile.write(body)
        except OSError:
            pass

    def _get(self) -> None:
        path = urlsplit(self.path).path
        engine = self.server.engine
        if path == "/health":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "model": engine.model_name,
                    "max_context_len": engine.max_context_len,
                    "version": __version__,
                },
            )
            return
        if path == "/v1/models":
            self._check_auth()
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": engine.model_name,
                            "object": "model",
                            "created": 0,
                            "owned_by": "local",
                        }
                    ],
                },
            )
            return
        if path == "/metrics":
            self._check_auth()
            self._send_json(200, engine.metrics())
            return
        raise ApiError(404, "not found", "not_found_error")

    def _post(self) -> None:
        path = urlsplit(self.path).path
        if path != "/v1/completions":
            try:
                self._read_body()
            except ApiError:
                pass
            raise ApiError(404, "not found", "not_found_error")
        self._check_auth()
        body = self._read_json()
        unsupported = sorted(set(body) - ALLOWED_FIELDS)
        if unsupported:
            raise ApiError(400, f"unsupported field(s): {', '.join(unsupported)}")
        engine = self.server.engine
        if "model" in body:
            model = body["model"]
            if not isinstance(model, str) or not model:
                raise ApiError(400, "'model' must be a non-empty string")
            if model != engine.model_name:
                raise ApiError(
                    404,
                    f"model '{model}' is not served here; available model: {engine.model_name}",
                    "not_found_error",
                )
        if "prompt" not in body:
            raise ApiError(400, "'prompt' is required")
        prompt = body["prompt"]
        if not isinstance(prompt, str):
            raise ApiError(400, "'prompt' must be a string; prompt arrays are not supported")
        try:
            req = engine.submit(
                prompt,
                max_tokens=body.get("max_tokens", 64),
                temperature=body.get("temperature", 1.0),
                top_k=body.get("top_k", 0),
                top_p=body.get("top_p", 1.0),
                seed=body.get("seed"),
                stop=body.get("stop"),
                stream=body.get("stream", False),
            )
        except (ValueError, TypeError) as exc:
            raise ApiError(400, str(exc)) from exc
        except RuntimeError as exc:
            raise ApiError(503, str(exc), "service_unavailable_error") from exc

        if req.stream:
            self._send_stream(req)
            return
        if not req.done.wait(timeout=self.server.request_timeout):
            engine.cancel(req)
            raise ApiError(504, "generation timed out", "timeout_error")
        if req.error is not None:
            err_type = "server_error"
            raise ApiError(503 if req.error == "engine stopped" else 500, req.error, err_type)
        self._send_json(200, req.result)

    def _send_stream(self, req) -> None:
        engine = self.server.engine
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            while True:
                try:
                    item = req.stream_queue.get(timeout=self.server.request_timeout)
                except queue.Empty:
                    engine.cancel(req)
                    item = {
                        "error": {"message": "generation timed out", "type": "timeout_error"}
                    }
                    payload = json.dumps(item, ensure_ascii=False, separators=(",", ":"))
                    self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    break
                if item is None:
                    break
                payload = json.dumps(item, ensure_ascii=False, separators=(",", ":"))
                self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            engine.cancel(req)
            self.close_connection = True


def create_server(
    engine: Engine,
    host: str = "127.0.0.1",
    port: int = 8000,
    *,
    api_key: str | None = None,
    max_body_bytes: int = 1_048_576,
    request_timeout: float = 300.0,
) -> SableHTTPServer:
    return SableHTTPServer(
        (host, int(port)),
        engine,
        api_key=api_key,
        max_body_bytes=max_body_bytes,
        request_timeout=request_timeout,
    )
