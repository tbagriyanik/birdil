"""Integration tests for the run_web.py HTTP API.

These tests launch ``run_web.py`` as a real subprocess on an ephemeral port
and exercise the endpoints over HTTP: validation, rate limiting, per-session
memory isolation and concurrent requests. Running the server out-of-process
matches production (torch inference only works on the server's main thread)
and keeps the test suite isolated from the parent's interpreter state.

Skipped when torch or the trained model is unavailable.
"""

import json
import os
import socket
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "runs" / "small_lm"


def _deps_available():
    if not (MODEL_DIR / "model.pt").exists():
        return False
    try:
        import torch  # noqa: F401
    except Exception:
        return False
    return True


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@unittest.skipUnless(_deps_available(), "torch or trained model not available")
class WebApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = _free_port()
        env = dict(os.environ)
        env["PORT"] = str(cls.port)
        env["HOST"] = "127.0.0.1"
        env["BIRDIL_DEVICE"] = "cpu"  # fast + avoids CUDA in CI
        # Fail loudly instead of silently binding a fallback port: the test must
        # never talk to a stale server that happens to own the selected port.
        env["BIRDIL_STRICT_PORT"] = "1"
        cls.proc = subprocess.Popen(
            [sys.executable, str(ROOT / "run_web.py")],
            cwd=str(ROOT), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True)
        cls.base = f"http://127.0.0.1:{cls.port}"
        # Wait until /api/health responds on the exact selected port and from
        # this process. A fallback bind or stale server must fail loudly.
        deadline = time.time() + 120
        while time.time() < deadline:
            if cls.proc.poll() is not None:
                out = cls.proc.stdout.read() if cls.proc.stdout else ""
                raise RuntimeError(f"run_web.py exited early:\n{out}")
            try:
                with urllib.request.urlopen(cls.base + "/api/health",
                                            timeout=2) as resp:
                    data = json.loads(resp.read())
                if data.get("ok") and data.get("pid") == cls.proc.pid \
                        and data.get("port") == cls.port:
                    return
                if data.get("ok"):
                    raise RuntimeError(
                        "run_web.py answered on the wrong port/process "
                        f"(pid={data.get('pid')}, port={data.get('port')}, "
                        f"expected pid={cls.proc.pid}, port={cls.port})")
            except Exception:
                time.sleep(0.5)
        cls.proc.kill()
        raise RuntimeError("run_web.py did not become healthy in time")

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        try:
            cls.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            cls.proc.kill()

    def _req(self, method, path, payload=None, headers=None, raw=None):
        data = raw if raw is not None else (
            json.dumps(payload).encode("utf-8") if payload is not None else None)
        req_headers = {"Content-Type": "application/json"}
        req_headers.update(headers or {})
        req = urllib.request.Request(self.base + path, data=data,
                                     method=method, headers=req_headers)
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = resp.read()
                try:
                    return resp.status, json.loads(body)
                except json.JSONDecodeError:
                    return resp.status, body
        except urllib.error.HTTPError as exc:
            body = exc.read()
            try:
                return exc.code, json.loads(body)
            except json.JSONDecodeError:
                return exc.code, body

    def _chat(self, message, session="test-session"):
        return self._req("POST", "/api/chat", {"message": message},
                         {"X-Session-Id": session})

    # --- limits mirrored from run_web.py -----------------------------------
    # The subprocess owns its constants; keep these in sync with
    # run_web.MAX_MESSAGE_CHARS / MAX_BODY_BYTES.
    MAX_MESSAGE_CHARS = 2000
    MAX_BODY_BYTES = 64 * 1024
    RATE_LIMIT = 30  # run_web.CHAT_RATE_LIMIT

    # --- static / health -------------------------------------------------

    def test_index_serves_html(self):
        status, body = self._req("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"birdil", body.lower())

    def test_offline_page_serves_html(self):
        status, body = self._req("GET", "/offline")
        self.assertEqual(status, 200)
        self.assertIn(b"birdil", body.lower())

    def test_service_worker_served(self):
        status, body = self._req("GET", "/sw.js")
        self.assertEqual(status, 200)
        self.assertIn(b"birdil-shell", body)

    def test_health(self):
        status, data = self._req("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertTrue(data["ok"])
        self.assertEqual(data["model"], "small_lm")

    def test_settings_get(self):
        status, data = self._req("GET", "/api/settings",
                                 headers={"X-Session-Id": "s-settings"})
        self.assertEqual(status, 200)
        for key in ("show_distribution", "min_confidence", "max_memory",
                    "language", "device", "force_prediction"):
            self.assertIn(key, data)

    def test_unknown_route_404(self):
        status, _ = self._req("GET", "/api/nope")
        self.assertEqual(status, 404)
        status, _ = self._req("POST", "/api/nope", {})
        self.assertEqual(status, 404)

    # --- chat validation ---------------------------------------------------

    def test_chat_ok(self):
        status, data = self._chat("Hava güzel mi?", session="s-ok")
        self.assertEqual(status, 200)
        self.assertIn("label", data)
        self.assertIn("confidence", data)
        self.assertIn("probs", data)

    def test_chat_body_session_id_fallback(self):
        status, data = self._req("POST", "/api/chat",
                                 {"message": "Hava güzel mi?",
                                  "session_id": "s-body"})
        self.assertEqual(status, 200)
        self.assertIn("label", data)

    def test_chat_empty_message(self):
        status, data = self._chat("   ", session="s-empty")
        self.assertEqual(status, 400)
        self.assertIn("error", data)

    def test_chat_message_too_long(self):
        status, data = self._chat("a" * (self.MAX_MESSAGE_CHARS + 1),
                                  session="s-long")
        self.assertEqual(status, 400)
        self.assertIn("too long", data["error"].lower())

    def test_chat_invalid_json(self):
        status, _ = self._req("POST", "/api/chat", raw=b"{not json",
                             headers={"X-Session-Id": "s-badjson"})
        self.assertEqual(status, 400)

    def test_chat_body_too_large(self):
        big = json.dumps({"message": "x" * (self.MAX_BODY_BYTES + 10)})
        try:
            status, _ = self._req("POST", "/api/chat",
                                  raw=big.encode("utf-8"),
                                  headers={"X-Session-Id": "s-big"})
        except (ConnectionAbortedError, ConnectionResetError,
                urllib.error.URLError):
            # The server rejects before draining the body, so the client may
            # see a reset instead of the 413 — both mean "rejected".
            return
        self.assertEqual(status, 413)

    def test_invalid_session_id_falls_back_safely(self):
        # A hostile session id must be rejected, not used unchecked.
        status, data = self._chat("Hava güzel mi?",
                                  session="bad id! with spaces")
        self.assertEqual(status, 200)
        self.assertIn("label", data)

    # --- server hardening ----------------------------------------------------

    def test_settings_post_cannot_change_device(self):
        headers = {"X-Session-Id": "s-device"}
        status, data = self._req("POST", "/api/settings",
                                 {"device": "cuda"}, headers)
        self.assertEqual(status, 200)
        self.assertEqual(data["device"], "cpu")

    def test_stalled_client_does_not_block_others(self):
        with socket.create_connection(("127.0.0.1", self.port)) as slow:
            slow.sendall(b"POST /api/chat HTTP/1.1\r\nHost: x\r\n"
                         b"Content-Length: 100\r\n\r\n{")
            with urllib.request.urlopen(self.base + "/api/health",
                                        timeout=5) as resp:
                self.assertEqual(resp.status, 200)

    # --- sessions ----------------------------------------------------------

    def test_session_memory_isolation(self):
        self._req("POST", "/api/reset", {}, {"X-Session-Id": "s-iso-a"})
        self._req("POST", "/api/reset", {}, {"X-Session-Id": "s-iso-b"})
        status, _ = self._chat("Hava güzel mi?", session="s-iso-a")
        self.assertEqual(status, 200)

        _, data_a = self._req("GET", "/api/memory",
                              headers={"X-Session-Id": "s-iso-a"})
        _, data_b = self._req("GET", "/api/memory",
                              headers={"X-Session-Id": "s-iso-b"})
        self.assertEqual(len(data_a["memory"]), 1)
        self.assertEqual(len(data_b["memory"]), 0)

    def test_reset_clears_session_memory(self):
        self._req("POST", "/api/reset", {}, {"X-Session-Id": "s-reset"})
        self._chat("Hava güzel mi?", session="s-reset")
        _, data = self._req("GET", "/api/memory",
                            headers={"X-Session-Id": "s-reset"})
        self.assertEqual(len(data["memory"]), 1)
        self._req("POST", "/api/reset", {}, {"X-Session-Id": "s-reset"})
        _, data = self._req("GET", "/api/memory",
                            headers={"X-Session-Id": "s-reset"})
        self.assertEqual(len(data["memory"]), 0)

    # --- async web research queue ------------------------------------------

    def test_web_research_unknown_job_404(self):
        status, data = self._req("GET", "/api/web_research?job_id=does-not-exist")
        self.assertEqual(status, 404)
        self.assertIn("error", data)

    def test_research_queue_runs_off_the_http_thread(self):
        # The worker is a dedicated daemon thread; a blocked research call
        # must not stall job enqueueing or status polling on the HTTP thread.
        sys.path.insert(0, str(ROOT))
        from server import research
        from unittest import mock

        release = threading.Event()
        entered = threading.Event()

        def slow_research(query):
            entered.set()
            release.wait(timeout=5)
            return [{"title": "Ankara", "url": "", "snippet": "Ankara"}]

        with mock.patch.object(research, "web_research",
                               side_effect=slow_research):
            job_id = research.enqueue_research("türkiye başkenti")
            self.assertTrue(job_id)
            self.assertTrue(entered.wait(timeout=3))
            self.assertFalse(research.research_job_status(job_id)["done"])
            release.set()
            deadline = time.monotonic() + 5
            job = None
            while time.monotonic() < deadline:
                job = research.research_job_status(job_id)
                if job["done"]:
                    break
                time.sleep(0.02)
            self.assertTrue(job["done"])
            self.assertEqual(job["answer"], "Ankara")

    # --- rate limiting -----------------------------------------------------
    # Named test_zz_* so it runs last: it deliberately exhausts the per-IP
    # window, and later tests would otherwise see 429s for ~60 seconds.

    def test_zz_rate_limit_eventually_returns_429(self):
        codes = []
        # Keep firing until the window trips or we hit a sane ceiling.
        for i in range(self.RATE_LIMIT + 15):
            status, _ = self._chat(f"rate test {i}", session="s-rl")
            codes.append(status)
            if status == 429:
                break
        self.assertIn(429, codes)
        self.assertEqual(codes[0], 200)

    # --- concurrency --------------------------------------------------------

    def test_concurrent_chat_requests(self):
        # Persistent-memory mode may retain client-chosen IDs between test
        # runs.  Use a process-scoped namespace so this test always starts
        # with a fresh session while still exercising concurrent isolation.
        session_prefix = f"s-conc-{os.getpid()}"

        def one(i):
            return self._chat(f"Hava güzel mi? {i}",
                              session=f"{session_prefix}-{i}")[0]

        # Requests may race the rate limiter; retry 429s once the window
        # slides is not possible in-test, so keep the burst under the limit
        # minus headroom used by earlier tests.
        with ThreadPoolExecutor(max_workers=4) as pool:
            codes = list(pool.map(one, range(4)))
        self.assertEqual(codes, [200] * 4)

        _, data = self._req("GET", "/api/memory",
                            headers={"X-Session-Id": f"{session_prefix}-3"})
        self.assertEqual(len(data["memory"]), 1)


if __name__ == "__main__":
    unittest.main()
