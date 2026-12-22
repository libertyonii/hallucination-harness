import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from hallu.backends import AnthropicBackend, BackendError, OpenAICompatBackend, _post_with_retry


class Fake(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), self.Handler)
        self.requests, self.fail_first = [], 0

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            self.server.requests.append((self.path, dict(self.headers), body))
            if self.server.fail_first > 0:
                self.server.fail_first -= 1
                return self._send(429, {"error": "rate"})
            if self.path == "/v1/messages":
                return self._send(200, {"content": [{"type": "text", "text": " Canberra \n"}]})
            if self.path == "/v1/chat/completions":
                return self._send(200, {"choices": [{"message": {"content": "Canberra"}}]})
            if self.path == "/bad":
                return self._send(400, {"error": "bad request"})
            self._send(404, {})

        def _send(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)


@pytest.fixture
def server():
    s = Fake()
    t = threading.Thread(target=s.serve_forever, daemon=True)
    t.start()
    yield s
    s.shutdown()
    s.server_close()


def url(s):
    return f"http://127.0.0.1:{s.server_port}"


def test_anthropic_request_shape_and_parse(server):
    be = AnthropicBackend("some-model", api_key="k", base_url=url(server))
    assert be.generate("hi", temperature=1.0, seed=3, max_tokens=16) == "Canberra"
    path, headers, body = server.requests[0]
    assert path == "/v1/messages"
    assert headers["x-api-key"] == "k" and headers["anthropic-version"] == "2023-06-01"
    assert body == {"model": "some-model", "max_tokens": 16, "temperature": 1.0,
                    "messages": [{"role": "user", "content": "hi"}]}


def test_anthropic_requires_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(BackendError):
        AnthropicBackend("m")


def test_openai_compat_shape_and_seed(server):
    be = OpenAICompatBackend("m", base_url=url(server) + "/v1", api_key="tok")
    assert be.generate("hi", temperature=0.0, seed=9) == "Canberra"
    path, headers, body = server.requests[0]
    assert path == "/v1/chat/completions" and headers["authorization"] == "Bearer tok"
    assert body["seed"] == 9 and body["temperature"] == 0.0


def test_retry_on_429_then_success(server):
    server.fail_first = 2
    be = AnthropicBackend("m", api_key="k", base_url=url(server))
    assert be.generate("hi") == "Canberra"
    assert len(server.requests) == 3


def test_client_error_is_not_retried(server):
    with pytest.raises(BackendError, match="HTTP 400"):
        _post_with_retry(url(server) + "/bad", {}, {}, sleep=lambda s: None)
    assert len(server.requests) == 1


def test_gives_up_after_retries(server):
    server.fail_first = 99
    with pytest.raises(BackendError):
        _post_with_retry(url(server) + "/v1/messages", {}, {}, retries=2, sleep=lambda s: None)
    assert len(server.requests) == 3


def test_rpm_throttle_spaces_requests(server):
    import time
    from hallu.backends import OpenAICompatBackend
    b = OpenAICompatBackend("m", base_url=url(server) + "/v1", api_key="k", rpm=600)  # 0.1 s apart
    t0 = time.perf_counter()
    for _ in range(4):
        b.generate("Question: x", 0.0, 0, 8)
    assert time.perf_counter() - t0 >= 0.28


def test_openai_extra_and_max_tokens_override(server):
    be = OpenAICompatBackend("m", base_url=url(server) + "/v1", api_key="k", extra={"reasoning_effort": "low"}, max_tokens=512)
    be.generate("hi", 0.0, 1, 64)
    body = server.requests[0][2]
    assert body["reasoning_effort"] == "low" and body["max_tokens"] == 512
