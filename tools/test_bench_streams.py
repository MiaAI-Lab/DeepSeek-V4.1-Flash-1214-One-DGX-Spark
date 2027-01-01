"""Exercise bench.py's stream parser and multi-stream accounting without a model."""
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
with patch.dict(os.environ, {"API_KEY": "", "API_KEY_FILE": "/dev/null"}):
    import bench


class StreamMetricsTests(unittest.TestCase):
    def setUp(self):
        self.ctx = SimpleNamespace(model="fixture", url="http://localhost", timeout=2, seed=1,
                                   thinking=False, streams=[2], reps=1, salt="test", decode_tokens=4)

    def multi(self, rows):
        def reply(ctx, messages, limit, gate):
            gate.wait(timeout=3)
            return rows[int(messages[0]["content"].rsplit("-", 1)[1])]

        with patch.object(bench, "stream_chat", side_effect=reply), patch("builtins.print"):
            return bench.suite_multi(self.ctx)[0]

    def test_no_decode_interval(self):
        for count in (1, 4):
            with self.subTest(count=count):
                row = self.multi([dict(completion_tokens=count, decode_tok_s=None,
                                       ttft_s=t, t_first=t, t_last=t) for t in (1, 3)])
                self.assertEqual(row["completion_tokens"], 2 * count)
                self.assertEqual(row["ttft_s"], [1, 3])
                self.assertEqual(row["errors"], [])
                self.assertIsNone(row["mean_stream_decode_tok_s"])
                self.assertIsNone(row["aggregate_tok_s"])
                summary = bench.summarize([row])
                self.assertIsNone(summary["multi.2.aggregate_tok_s"])
                self.assertIsNone(summary["multi.2.per_stream_tok_s"])

    def test_mixed_and_normal_intervals(self):
        first = dict(completion_tokens=5, decode_tok_s=2, ttft_s=1, t_first=1, t_last=3)
        single = dict(completion_tokens=1, decode_tok_s=None, ttft_s=2, t_first=2, t_last=2)
        second = dict(completion_tokens=7, decode_tok_s=3, ttft_s=2, t_first=2, t_last=4)
        mixed = self.multi([first, single])
        self.assertEqual(mixed["mean_stream_decode_tok_s"], 2)
        self.assertEqual(mixed["aggregate_tok_s"], 2)
        buffered = self.multi([first, dict(single, completion_tokens=10)])
        self.assertEqual(buffered["mean_stream_decode_tok_s"], 2)
        self.assertEqual(buffered["completion_tokens"], 15)
        self.assertIsNone(buffered["aggregate_tok_s"])
        normal = self.multi([first, second])
        self.assertEqual(normal["mean_stream_decode_tok_s"], 2.5)
        self.assertAlmostEqual(normal["aggregate_tok_s"], 10 / 3)

    def test_error_event_after_content_cannot_be_hidden_by_usage(self):
        events = [{"choices": [{"delta": {"content": "partial"}}]},
                  {"error": {"message": "server detail"}},
                  {"usage": {"prompt_tokens": 16, "completion_tokens": 2}}]
        data = "".join("data: " + json.dumps(e) + "\n\n" for e in events) + "data: [DONE]\n\n"
        response = io.BytesIO(data.encode())
        with patch.object(bench.OPENER, "open", return_value=response):
            row = bench.stream_chat(self.ctx, [], 4)
        self.assertTrue(response.closed)
        self.assertIn("error", row)
        self.assertNotIn("server detail", str(row))
        self.assertNotIn("decode_tok_s", row)
        self.assertEqual(bench.summarize([self.multi([row, row])])["errors"], 1)

    def test_null_error_is_not_a_failure(self):
        events = [{"error": None, "choices": [{"delta": {"content": "ok"}}]},
                  {"usage": {"prompt_tokens": 16, "completion_tokens": 1}}]
        data = "".join("data: " + json.dumps(e) + "\n\n" for e in events) + "data: [DONE]\n\n"
        with patch.object(bench.OPENER, "open", return_value=io.BytesIO(data.encode())):
            row = bench.stream_chat(self.ctx, [], 1)
        self.assertEqual(row["text"], "ok")
        self.assertIsNone(row["decode_tok_s"])
