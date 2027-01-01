"""Exercise the actual streaming client against a loopback fixture, without a model."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from threading import Event, Thread
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prefix_lanes as P  # noqa: E402


def answer(history):
    marker = history[1]["content"].split()[4].rstrip(".")
    return " ".join([marker] * 8)


class Fixture(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if getattr(self.server, "early_exit", None):
            self.server.failures += 1
            if self.server.early_exit == 503:
                self.send_error(503)
            else:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b"data: [DONE]\n\n")
            return
        history = body["messages"]
        response = {"choices": [{"delta": {"content": answer(history)}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1000, "completion_tokens": 48,
                              "prompt_tokens_details": {"cached_tokens": 0 if len(history) == 2 else 920}}}
        if len(history) > 2:
            response["usage"].pop("prompt_tokens_details")
            response["tensorfold"] = {"uncached_tokens": 80, "cached_bytes": 6000}
            if self.server.report_hits:
                response["tensorfold"]["cached_tokens"] = 920
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(("data: " + json.dumps(response) + "\n\ndata: [DONE]\n\n").encode())


class Lanes(unittest.TestCase):
    def test_cold_leader_and_free_followups(self):
        for mode in ("first-token", "first-reply"):
            with self.subTest(mode=mode):
                sent, follower, finished = Event(), Event(), Event()

                def reply(messages, *args, first=None, cancel=None, **kwargs):
                    if len(messages) == 2:
                        if cancel is not None:
                            sent.set()
                            if mode == "first-token":
                                first.set()
                                self.assertTrue(follower.wait(3))
                            else:
                                self.assertIsNone(first)
                            finished.set()
                        else:
                            self.assertTrue(sent.is_set())
                            if mode == "first-reply":
                                self.assertTrue(finished.is_set())
                            follower.set()
                    else:
                        self.assertIsNone(first)
                    return dict(text=answer(messages), prompt_tokens=100, cached_tokens=0 if cancel else 95,
                                completion_tokens=32, ttft=.3, finish_reason="stop")

                with patch.object(P.C.Server, "stream", side_effect=reply):
                    data = P.measure(P.C.Server("http://127.0.0.1", timeout=3), 6, 2, 256, 1, "trial", mode)
                self.assertEqual(data["cold_computed"], 125)
                self.assertTrue(follower.is_set())
                self.assertEqual(data["cold_last_ttft"], max(r["start_delay"] + r["ttft"]
                                                             for r in data["waves"][0]["rows"]))

    def test_early_error_does_not_admit_followers(self):
        for mode in ("first-token", "first-reply"):
            with patch.object(P.C.Server, "stream", return_value={"error": "HTTP 503"}) as mocked:
                with self.assertRaisesRegex(ValueError, "HTTP 503"):
                    P.measure(P.C.Server("http://127.0.0.1", timeout=3), 6, 2, 256, 1, "trial", mode)
                self.assertEqual(mocked.call_count, 1)

    def test_incomplete_first_reply_stops_fanout(self):
        with patch.object(P.C.Server, "stream", return_value={"ttft": .2, "finish_reason": "length"}) as mocked:
            with self.assertRaisesRegex(ValueError, "first lane"):
                P.measure(P.C.Server("http://127.0.0.1", timeout=3), 6, 2, 256, 1, "trial", "first-reply")
            self.assertEqual(mocked.call_count, 1)

    def test_http_failure_cannot_signal_content(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), Fixture) as http:
            http.failures = 0
            thread = Thread(target=http.serve_forever, daemon=True)
            thread.start()
            try:
                srv = P.C.Server(f"http://127.0.0.1:{http.server_port}", "fixture", 3)
                with patch.object(P.C, "headers", return_value={"Content-Type": "application/json"}):
                    for status, message in ((200, "no complete reply"), (503, "HTTP 503")):
                        http.early_exit = status
                        for mode in ("first-token", "first-reply"):
                            http.failures = 0
                            with self.assertRaisesRegex(ValueError, message):
                                P.measure(srv, 6, 2, 256, 1, "trial", mode)
                            self.assertEqual(http.failures, 1)
                    http.early_exit = 503
                    for content_only in (False, True):
                        first = Event()
                        row = srv.stream([], first=first, first_content_only=content_only)
                        self.assertEqual(row["http_status"], 503)
                        self.assertEqual(first.is_set(), not content_only)
            finally:
                http.shutdown()
                thread.join(3)

    def test_timeout_cancels_a_stalled_leader_without_followers(self):
        for mode in ("first-token", "first-reply"):
            cancelled = Event()

            def stall(*args, cancel=None, **kwargs):
                if (cancel or Event()).wait(1):
                    cancelled.set()
                return {"cancelled": True}

            with self.subTest(mode=mode), patch.object(P.C.Server, "stream", side_effect=stall) as mocked:
                with self.assertRaisesRegex(ValueError, "timed out"):
                    P.measure(P.C.Server("http://127.0.0.1", timeout=.05), 6, 2, 256, 1, "trial", mode)
                self.assertTrue(cancelled.is_set())
                self.assertEqual(mocked.call_count, 1)

    def test_streaming_history(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), Fixture) as http:
            http.report_hits = True
            thread = Thread(target=http.serve_forever, daemon=True)
            thread.start()
            try:
                srv = P.C.Server(f"http://127.0.0.1:{http.server_port}", "fixture", 5)
                with patch.object(P.C, "headers", return_value={"Content-Type": "application/json"}):
                    data = P.measure(srv, 6, 4, 8192, 42, "trial")
                    http.report_hits = False
                    with self.assertRaisesRegex(ValueError, "missing or invalid metrics"):
                        P.measure(srv, 1, 1, 8192, 42, "other")
            finally:
                http.shutdown()
                thread.join(3)
        self.assertEqual(data["min_reuse"], .92)
        self.assertEqual(data["seed"], 42)
        self.assertEqual(data["salt_sha"], P.C.sha("trial"))
        self.assertGreater(data["warm_wall_tok_s"], 0)
        self.assertGreaterEqual(data["warm_p95"], data["warm_ttft"])
        self.assertNotIn("lane-", json.dumps(data))
        self.assertNotEqual(data["waves"][0]["rows"][0]["lane"], data["waves"][1]["rows"][0]["lane"])

    def test_fail_closed(self):
        for changes in (dict(cached_tokens=None), dict(cached_tokens=89), dict(cached_tokens=True),
                        dict(text="other lane"), dict(cancelled=True), dict(ttft=float("nan")),
                        dict(completion_tokens=0), dict(finish_reason="length")):
            def reply(messages, *args, **kwargs):
                row = dict(text=answer(messages), prompt_tokens=100, cached_tokens=0, completion_tokens=32,
                           ttft=.3, finish_reason="stop")
                if len(messages) > 2:
                    row["cached_tokens"] = 90
                    row.update(changes)
                return row

            with self.subTest(changes=changes), self.assertRaises(ValueError):
                with patch.object(P.C.Server, "stream", side_effect=reply):
                    P.measure(P.C.Server("http://127.0.0.1"), 1, 2, 256, 1, "trial")

    def test_lane_and_cause_on_stream_error(self):
        for reason in ("HTTP 503", "invalid cached_tokens"):
            with patch.object(P.C.Server, "stream", return_value={"error": reason}), \
                    self.assertRaisesRegex(ValueError, f"lane 0, turn 0 .*{reason}"):
                P.measure(P.C.Server("http://127.0.0.1"), 1, 2, 256, 1, "trial")

    def test_no_cold_leader(self):
        def reply(messages, *args, **kwargs):
            return dict(text=answer(messages), prompt_tokens=100, cached_tokens=99, completion_tokens=32,
                        ttft=.3, finish_reason="stop")

        with patch.object(P.C.Server, "stream", side_effect=reply), self.assertRaisesRegex(ValueError, "cold leader"):
            P.measure(P.C.Server("http://127.0.0.1"), 6, 2, 256, 1, "trial")
