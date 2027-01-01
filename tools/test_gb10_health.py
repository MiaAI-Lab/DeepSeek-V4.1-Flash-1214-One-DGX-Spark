#!/usr/bin/env python3
"""Deterministic unit tests for gb10_health.py covering all fail-closed guardrails."""
import os
import subprocess
import tempfile
import unittest
from unittest import mock

import gb10_health as gh


SAMPLE_VMSTAT = """nr_free_pages 123456
pswpin 42
pswpout 100
pgscan_direct 0
"""

SAMPLE_MEMINFO = """MemTotal:       134217728 kB
MemFree:         20000000 kB
MemAvailable:    25000000 kB
SwapTotal:       16777216 kB
SwapFree:        16000000 kB
"""


def _snap(
    host="spark7",
    boot_id="boot-aaa",
    pswpout=100,
    xid_events=None,
    xid_source="journalctl",
    ts=1000.0,
):
    return {
        "host": host,
        "boot_id": boot_id,
        "ts": ts,
        "mem_avail_mib": 20000.0,
        "swap_used_mib": 0.0,
        "swappiness": 1,
        "pswpin": 0,
        "pswpout": pswpout,
        "xid_count": len(xid_events) if isinstance(xid_events, list) else None,
        "xid_events": xid_events,
        "xid_source": xid_source,
    }


class TestGb10Health(unittest.TestCase):
    def test_parsers_and_xid_formats(self):
        vm = gh.parse_vmstat(SAMPLE_VMSTAT)
        self.assertEqual(vm["pswpin"], 42)
        self.assertEqual(vm["pswpout"], 100)
        mi = gh.parse_meminfo(SAMPLE_MEMINFO)
        self.assertEqual(mi["SwapTotal"] - mi["SwapFree"], 777216)
        log = (
            "[ 10.0] kernel: normal boot\n"
            "[ 12.1] kernel: NVRM: Xid (PCI:0000:01:00): 79, pid=123\n"
            "[ 15.2] kernel: NVRM: Xid (0000:03:00): 14, pid=456\n"
        )
        ev = gh.parse_xid_lines(log)
        self.assertEqual(len(ev), 2)

    def test_missing_swap_free_is_none(self):
        s = gh.build_snapshot(
            "spark7", SAMPLE_VMSTAT, "SwapTotal: 1024 kB\n", "1", "b1", [], "journalctl"
        )
        self.assertIsNone(s["swap_used_mib"])

    def test_gates_pass_clean_zero_delta(self):
        before = {"head": _snap(xid_events=[]), "worker": _snap(host="spark8", boot_id="boot-bbb", xid_events=[])}
        after = {"head": _snap(xid_events=[], ts=1010.0), "worker": _snap(host="spark8", boot_id="boot-bbb", xid_events=[], ts=1010.0)}
        deltas = gh.diff_cluster(before, after)
        ok, reasons = gh.check_gates(deltas)
        self.assertTrue(ok, reasons)

    def test_gates_fail_on_swapout_and_new_xid_even_under_log_rotation(self):
        before = {"head": _snap(pswpout=100, xid_events=["[ 10.0] NVRM: Xid (0000:01:00): 31"])}
        # Old Xid rolled out, new Xid appeared -> count stays 1, but event-set diff catches it!
        after = {"head": _snap(pswpout=105, xid_events=["[ 99.0] NVRM: Xid (0000:01:00): 79"], ts=1020.0)}
        deltas = gh.diff_cluster(before, after)
        self.assertEqual(deltas["head"]["delta_pswpout"], 5)
        self.assertEqual(deltas["head"]["delta_xid"], 1)
        ok, reasons = gh.check_gates(deltas)
        self.assertFalse(ok)
        self.assertTrue(any("pswpout" in r for r in reasons))
        self.assertTrue(any("Xid" in r for r in reasons))

    def test_gates_fail_closed_on_missing_telemetry_and_counter_reset(self):
        # Missing pswpout and unavailable Xid MUST FAIL
        before = {"head": _snap(pswpout=None, xid_events=None, xid_source="unavailable")}
        after = {"head": _snap(pswpout=None, xid_events=None, xid_source="unavailable", ts=1010.0)}
        ok, reasons = gh.check_gates(gh.diff_cluster(before, after))
        self.assertFalse(ok)
        self.assertTrue(any("pswpout telemetry unavailable" in r for r in reasons))
        self.assertTrue(any("Xid telemetry unavailable" in r for r in reasons))

        # Negative delta (counter reset) MUST FAIL
        b2 = {"head": _snap(pswpout=500, xid_events=[])}
        a2 = {"head": _snap(pswpout=10, xid_events=[], ts=1010.0)}
        ok2, reasons2 = gh.check_gates(gh.diff_cluster(b2, a2))
        self.assertFalse(ok2)
        self.assertTrue(any("reset" in r for r in reasons2))

    def test_gates_fail_on_boot_id_host_or_source_change_and_missing_worker(self):
        b = {"head": _snap(boot_id="boot-1", xid_events=[]), "worker": _snap(host="spark8", boot_id="boot-w1", xid_events=[])}
        # Missing worker in after raises ValueError
        with self.assertRaises(ValueError):
            gh.diff_cluster(b, {"head": _snap(boot_id="boot-1", xid_events=[])})
        # Empty delta fails check_gates
        ok_empty, _ = gh.check_gates({})
        self.assertFalse(ok_empty)
        # Boot ID change fails
        a_boot = {"head": _snap(boot_id="boot-2", xid_events=[]), "worker": _snap(host="spark8", boot_id="boot-w1", xid_events=[])}
        ok_b, reasons_b = gh.check_gates(gh.diff_cluster(b, a_boot))
        self.assertFalse(ok_b)
        self.assertTrue(any("boot_id" in r for r in reasons_b))
        # Xid source change fails
        a_src = {"head": _snap(boot_id="boot-1", xid_events=[], xid_source="dmesg"), "worker": _snap(host="spark8", boot_id="boot-w1", xid_events=[])}
        ok_s, reasons_s = gh.check_gates(gh.diff_cluster(b, a_src))
        self.assertFalse(ok_s)
        self.assertTrue(any("source changed" in r for r in reasons_s))

    def test_remote_uses_stdin_transport_and_cli_rejects_same_file(self):
        fake_res = subprocess.CompletedProcess(args=[], returncode=0, stdout='{"host":"spark8","pswpout":0}', stderr="")
        with mock.patch("subprocess.run", return_value=fake_res) as m_run:
            out = gh.collect_remote("spark8")
            self.assertEqual(out["host"], "spark8")
            cmd = m_run.call_args[0][0]
            self.assertEqual(cmd[-3:], ["spark8", "python3", "-"])
            self.assertIn("input", m_run.call_args[1])

        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "snap.json")
            with mock.patch.object(gh, "collect_cluster", return_value={"head": _snap(xid_events=[])}):
                self.assertEqual(gh.main(["--save", p, "--json"]), 0)
                # Same file for --save and --compare must be rejected (exit 2)
                self.assertEqual(gh.main(["--save", p, "--compare", p, "--json"]), 2)
                # Different file passes
                p2 = os.path.join(td, "after.json")
                self.assertEqual(gh.main(["--save", p2, "--compare", p, "--json"]), 0)
                # Hard-link to baseline MUST also be rejected
                p_link = os.path.join(td, "hardlink.json")
                os.link(p, p_link)
                self.assertEqual(gh.main(["--save", p_link, "--compare", p, "--json"]), 2)
                # JSON null baseline MUST fail closed (exit 2)
                p_null = os.path.join(td, "null.json")
                with open(p_null, "w", encoding="utf-8") as f:
                    f.write("null\n")
                self.assertEqual(gh.main(["--compare", p_null, "--json"]), 2)

    def test_no_entries_journal_and_empty_dmesg_fail_closed(self):
        fake_no_entries = subprocess.CompletedProcess(args=[], returncode=0, stdout="-- No entries --\n", stderr="")
        fake_empty = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
        with mock.patch("subprocess.run", side_effect=[fake_no_entries, fake_empty, fake_empty]):
            ev, src = gh.read_xid_events()
            self.assertIsNone(ev)
            self.assertEqual(src, "unavailable")


if __name__ == "__main__":
    unittest.main()
