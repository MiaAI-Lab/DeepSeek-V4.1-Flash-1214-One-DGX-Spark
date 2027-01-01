"""Check relative completion times without an endpoint or real sleeps."""
import contextlib
import io
import json
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prefill_yield_check as probe  # noqa: E402


class YieldTimingTests(unittest.TestCase):
    def run_case(self, sent, short_end, long_end):
        # Per-thread clocks avoid depending on thread scheduling.
        caller = threading.current_thread()
        long_times = iter([100.0, 100.0 + long_end])
        short_times = iter([100.0 + sent, 100.0 + short_end])

        def now():
            return next(short_times if threading.current_thread() is caller else long_times)

        def answer(*args):
            duration = short_end - sent if threading.current_thread() is caller else long_end
            return dict(seconds=round(duration, 2), prompt_tokens=500, cached_tokens=0, token_sha="test")

        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.object(probe, "ask", side_effect=answer), patch.object(probe, "time") as clock, \
                patch.object(sys, "argv", ["probe", "--long-words", "16", "--delay", str(sent)]), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            clock.monotonic.side_effect = now
            self.assertEqual(probe.main(), 0)
        data, _ = json.JSONDecoder().raw_decode(stdout.getvalue())
        self.assertEqual(data["long"]["total_wall_s"], round(long_end, 1))
        self.assertEqual(data["short"]["sent_after_s"], round(sent, 1))
        return stderr.getvalue()

    def test_short_finishes_inside_long_request(self):
        self.assertEqual(self.run_case(8, 9, 10), "")

    def test_shorter_duration_still_finishes_later(self):
        self.assertIn("did not finish before", self.run_case(8, 11, 10))

    def test_long_finished_during_delay(self):
        self.assertIn("no overlap", self.run_case(8, 9, 5))

    def test_order_before_rounding(self):
        self.assertIn("did not finish before", self.run_case(8, 10.001, 10))
        self.assertEqual(self.run_case(8, 9.999, 10), "")
        self.assertIn("no overlap", self.run_case(8, 9, 8))
