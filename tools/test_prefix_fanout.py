"""Counter regressions for the prefix fan-out CLI, without an endpoint."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prefix_fanout as fan  # noqa: E402


class FanoutAccountingTests(unittest.TestCase):
    def run_level(self, rows, snapshots=({}, {}), *, level=1, extra=(), system_count=4120):
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp, "receipt.json")
            args = ["probe", "--levels", str(level), "--fanout", str(len(rows)),
                    "--system-tokens", "4096", "--dup-tolerance", "0", "--receipt", str(receipt), *extra]
            with patch.object(sys, "argv", args), patch.object(fan.C, "Server") as make, \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                server = make.return_value
                server.url = "http://localhost"
                server.wait_healthy.return_value = True
                server.tokenize.return_value = (system_count, None, {})
                server.chat.side_effect = rows
                server.counters.side_effect = snapshots
                result = fan.main()
            doc = json.loads(receipt.read_text())
            return result, doc["checks"][0]

    def test_empty_or_incomplete_batch(self):
        for prompts, hits in (([], []), ([4150], []), ([4150], [0, 0])):
            with self.assertRaises(ValueError):
                fan.computed_tokens(prompts, hits, {}, {})

    def test_missing_usage_is_not_a_zero_cost_pass(self):
        code, check = self.run_level([{}, {}], system_count=None)
        self.assertEqual((code, check["status"]), (1, "FAIL"))
        self.assertIsNone(check["duplicate_prefill_tokens"])
        self.assertIsNone(check["computed_tokens"])

    def test_unknown_hits_are_not_measured_misses(self):
        rows = [{"prompt_tokens": 4150, "cached_tokens": 0}, {"prompt_tokens": 4150}]
        for level in (1, 2):
            code, check = self.run_level(rows, level=level)
            self.assertEqual(code, 1)
            self.assertIsNone(check["computed_tokens"])
            self.assertIsNone(check["duplicate_per_follower"])
            self.assertIn("cached_tokens", check["detail"])

    def test_counter_delta_requires_a_valid_pair(self):
        key = "prompt_cache.computed_tokens"
        rows = [{"prompt_tokens": 4150}] * 2
        code, check = self.run_level(rows, ({key: 500.0}, {key: 4704.0}))
        self.assertEqual((code, check["computed_tokens"], check["duplicate_prefill_tokens"]), (0, 4204, 0))
        self.assertEqual(self.run_level(rows, ({key: 500}, {key: 4704}), extra=["--strict-cold"])[0], 1)
        partial = [dict(rows[0], cached_tokens=0), rows[1]]
        self.assertEqual(self.run_level(partial, ({key: 500}, {key: 4704}), extra=["--strict-cold"])[0], 0)
        self.assertEqual(self.run_level(partial, ({key: 500}, {key: 1000}))[0], 1)
        for delta in (0, 100):
            snapshots = ({key: 500}, {key: 500 + delta})
            self.assertEqual(self.run_level(rows, snapshots)[1]["status"], "SKIP")
            self.assertEqual(self.run_level(rows, snapshots, extra=["--strict-cold"])[0], 1)
        for before, after in (({}, {key: 4204}), ({key: 8000}, {key: 2000}),
                              ({key: 1}, {key: 99999}), ({key: 1}, {key: 4204.5})):
            with self.subTest(before=before, after=after):
                code, check = self.run_level(rows, (before, after))
                self.assertEqual(code, 1)
                self.assertIsNone(check["computed_tokens"])

    def test_malformed_counts_cannot_pass_or_skip(self):
        for p, c in ((True, 1), (0, 1), ("4150", 1), (4150, True), (4150, -1), (4150, 4151), (4150, "1")):
            with self.subTest(prompt=p, cached=c):
                code, check = self.run_level([{"prompt_tokens": p, "cached_tokens": c}] * 2)
                self.assertEqual((code, check["status"]), (1, "FAIL"))
                self.assertIsNone(check["duplicate_prefill_tokens"])

    def test_valid_hits_misses_warm_and_server_error(self):
        miss = {"prompt_tokens": 4150, "cached_tokens": 0}
        hit = dict(miss, cached_tokens=4096)
        code, check = self.run_level([miss, hit])
        self.assertEqual((code, check["computed_tokens"], check["duplicate_prefill_tokens"]), (0, 4204, 0))
        code, check = self.run_level([miss, miss])
        self.assertEqual((code, check["duplicate_prefill_tokens"]), (1, 4096))
        self.assertEqual(self.run_level([hit, hit])[1]["status"], "SKIP")
        self.assertEqual(self.run_level([hit, hit], extra=["--strict-cold"])[0], 1)
        code, check = self.run_level([miss, {"error": "HTTP 503"}])
        self.assertEqual(code, 1)
        self.assertIn("HTTP 503", check["detail"])
        self.assertIsNone(check["computed_tokens"])
