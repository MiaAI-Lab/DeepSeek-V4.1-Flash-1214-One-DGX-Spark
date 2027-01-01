"""CPU-only endpoint configuration regression tests; never execute local.sh."""
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location("bench", Path(__file__).with_name("bench.py"))
bench = importlib.util.module_from_spec(SPEC)
with patch.dict(os.environ, {"API_KEY": "", "API_KEY_FILE": "/dev/null"}):
    SPEC.loader.exec_module(bench)


class PrefillUsageTests(unittest.TestCase):
    def chat(self, extra, **usage):
        data = {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 1, **usage}, "tensorfold": extra}
        body = io.BytesIO(("data: " + json.dumps(data) + "\n\ndata: [DONE]\n\n").encode())
        ctx = SimpleNamespace(model="fixture", seed=1, thinking=False, url="http://localhost", timeout=1)
        with patch.object(bench.OPENER, "open", return_value=body):
            return bench.stream_chat(ctx, [], 1)

    def test_missing_cached_count_does_not_assume_cold(self):
        row = self.chat({"uncached_tokens": 99, "cached_bytes": 80, "cached_tokens_total": 90})
        self.assertIsNone(row["cached_tokens"])
        self.assertIsNone(row["prefill_tok_s"])

    def test_explicit_counts_and_zero_precedence(self):
        for extra in ({"uncached_tokens": 99, "cached_tokens": 1}, {"cached": 1}):
            row = self.chat(extra)
            self.assertEqual(row["cached_tokens"], 1)
            self.assertAlmostEqual(row["prefill_tok_s"] * row["ttft_s"], 99)
        row = self.chat({"cached_tokens": 99}, prompt_tokens_details={"cached_tokens": 0})
        self.assertEqual(row["cached_tokens"], 0)
        self.assertAlmostEqual(row["prefill_tok_s"] * row["ttft_s"], 100)

    def test_invalid_counters_are_errors(self):
        for count in (-1, True, "1", 1.0, 101):
            with self.subTest(count=count):
                self.assertIn("error", self.chat({"cached_tokens": count}))
                self.assertIn("error", self.chat({"cached": 1}, prompt_tokens_details={"cached_tokens": count}))
        for invalid in ({"prompt_tokens": 0}, {"prompt_tokens_details": []}, {"completion_tokens": False}):
            self.assertIn("error", self.chat({}, **invalid))


class EndpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "scripts").mkdir()
        self.local = self.root / "scripts/local.sh"
        self.env = patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.location = patch.object(bench, "__file__", str(self.root / "tools/bench.py"))
        self.location.start()
        self.addCleanup(self.location.stop)

    def test_missing_file(self):
        self.assertEqual(bench.default_base(), "http://127.0.0.1:8888")

    def test_literal_and_precedence(self):
        self.local.write_text('export PORT="8007" # local\n')
        self.assertEqual(bench.default_base(), "http://127.0.0.1:8007")
        with patch.dict(os.environ, {"PORT": "9999"}):
            self.assertEqual(bench.default_base(), "http://127.0.0.1:9999")
        with patch.dict(os.environ, {"PORT": "9999", "API_URL": "http://localhost:7777/v1"}):
            self.assertEqual(bench.default_base(), "http://localhost:7777/v1")

    def test_last_assignment(self):
        self.local.write_text("PORT=8006\nPORT='8007'\n")
        self.assertEqual(bench.default_base(), "http://127.0.0.1:8007")

    def test_ignores_shell_code_and_mismatched_quotes(self):
        marker = self.root / "executed"
        self.local.write_text(f"# PORT=9001\nSOME_PORT=9002\nPORT=8007\"\nPORT=$(touch {marker})\n")
        self.assertEqual(bench.default_base(), "http://127.0.0.1:8888")
        self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
