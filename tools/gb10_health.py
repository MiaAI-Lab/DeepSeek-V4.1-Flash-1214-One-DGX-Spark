#!/usr/bin/env python3
"""GB10 unified-memory zero-swap & NVRM Xid health guardrail (head + worker).

Inspired by WARMIND (https://github.com/jcartu/WARMIND, Joshua Cartu / @jcartu, MIT)
GB10 unified-memory zero-swap & Xid verification discipline; clean-room implementation
for 2x DGX Spark TensorFold.

Captures /proc/vmstat (pswpin, pswpout), /proc/meminfo (MemTotal, MemAvailable,
SwapTotal, SwapFree), /proc/sys/vm/swappiness, /proc/sys/kernel/random/boot_id,
and kernel NVRM Xid events on both the local host (head) and an optional remote
SSH worker (e.g. spark8).

Strict fail-closed gates:
  - Δpswpout == 0 (missing telemetry, counter resets, or boot changes FAIL)
  - ΔXid == 0 (unreadable kernel logs, log-source changes, boot changes, or any
    new NVRM Xid event FAIL — including under log rotation)
  - Cluster role set and host identities must match between before and after.

Stdlib only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

# Matches both "NVRM: Xid (PCI:0000:01:00): 79" and "NVRM: Xid (0000:03:00): 14"
XID_RE = re.compile(r"NVRM:.*Xid\s*\((?:PCI:)?[^)]*\):\s*(\d+)", re.IGNORECASE)


def _read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def parse_vmstat(text: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] in ("pswpin", "pswpout", "pgsteal_direct", "pgscan_direct"):
            try:
                val = int(parts[1])
                if val >= 0:
                    out[parts[0]] = val
            except ValueError:
                pass
    return out


def parse_meminfo(text: str) -> Dict[str, int]:
    """Parse /proc/meminfo values in KiB."""
    want = {"MemTotal", "MemFree", "MemAvailable", "SwapTotal", "SwapFree", "Buffers", "Cached"}
    out: Dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        if key not in want:
            continue
        parts = rest.split()
        if parts:
            try:
                val = int(parts[0])
                if val >= 0:
                    out[key] = val
            except ValueError:
                pass
    return out


def parse_xid_lines(text: str) -> List[str]:
    """Return all normalized lines matching NVIDIA NVRM Xid patterns."""
    return [line.strip() for line in text.splitlines() if XID_RE.search(line)]


def _has_real_log_lines(stdout: str) -> bool:
    for line in stdout.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("-- ") and s.endswith(" --"):
            continue
        return True
    return False


def read_xid_events(timeout: int = 10) -> Tuple[Optional[List[str]], str]:
    """Return (xid_lines, source) from kernel log.

    Returns (None, 'unavailable') if neither journalctl nor dmesg returns at least
    one real kernel log entry (fail-closed against '-- No entries --' or empty output).
    """
    for cmd, src in (
        (["journalctl", "-k", "-b", "--no-pager", "-o", "short-monotonic"], "journalctl"),
        (["dmesg", "-T"], "dmesg"),
        (["dmesg"], "dmesg"),
    ):
        try:
            r = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
            if r.returncode == 0 and _has_real_log_lines(r.stdout):
                return parse_xid_lines(r.stdout), src
        except (OSError, subprocess.SubprocessError):
            continue
    return None, "unavailable"


def build_snapshot(
    host: str,
    vmstat_text: str,
    meminfo_text: str,
    swappiness_text: Optional[str],
    boot_id_text: Optional[str],
    xid_events: Optional[List[str]],
    xid_source: str,
    ts: Optional[float] = None,
) -> Dict[str, Any]:
    vm = parse_vmstat(vmstat_text)
    mi = parse_meminfo(meminfo_text)
    swappiness: Optional[int] = None
    if swappiness_text is not None:
        try:
            swappiness = int(swappiness_text.strip())
        except ValueError:
            swappiness = None
    boot_id = boot_id_text.strip() if boot_id_text and boot_id_text.strip() else None

    swap_used_kib: Optional[int] = None
    if "SwapTotal" in mi and "SwapFree" in mi and mi["SwapFree"] <= mi["SwapTotal"]:
        swap_used_kib = mi["SwapTotal"] - mi["SwapFree"]

    xid_count = len(xid_events) if isinstance(xid_events, list) else None
    return {
        "host": host,
        "boot_id": boot_id,
        "ts": ts if ts is not None else time.time(),
        "mem_total_mib": round(mi["MemTotal"] / 1024.0, 1) if "MemTotal" in mi else None,
        "mem_avail_mib": round(mi["MemAvailable"] / 1024.0, 1) if "MemAvailable" in mi else None,
        "swap_total_mib": round(mi["SwapTotal"] / 1024.0, 1) if "SwapTotal" in mi else None,
        "swap_used_mib": round(swap_used_kib / 1024.0, 1) if swap_used_kib is not None else None,
        "swappiness": swappiness,
        "pswpin": vm.get("pswpin"),
        "pswpout": vm.get("pswpout"),
        "xid_count": xid_count,
        "xid_events": xid_events,
        "xid_source": xid_source,
    }


def collect_local() -> Dict[str, Any]:
    vm_text = _read_text("/proc/vmstat")
    mi_text = _read_text("/proc/meminfo")
    try:
        sw_text: Optional[str] = _read_text("/proc/sys/vm/swappiness")
    except OSError:
        sw_text = None
    try:
        boot_text: Optional[str] = _read_text("/proc/sys/kernel/random/boot_id")
    except OSError:
        boot_text = None
    xid_events, xid_src = read_xid_events()
    return build_snapshot(
        host=socket.gethostname(),
        vmstat_text=vm_text,
        meminfo_text=mi_text,
        swappiness_text=sw_text,
        boot_id_text=boot_text,
        xid_events=xid_events,
        xid_source=xid_src,
    )


_REMOTE_PROBE_PY = r"""
import json, re, socket, subprocess, time

XID_RE = re.compile(r"NVRM:.*Xid\s*\((?:PCI:)?[^)]*\):\s*(\d+)", re.IGNORECASE)

def rd(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None

vm_txt = rd("/proc/vmstat") or ""
mi_txt = rd("/proc/meminfo") or ""
sw_txt = rd("/proc/sys/vm/swappiness")
boot_txt = rd("/proc/sys/kernel/random/boot_id")

vm = {}
for line in vm_txt.splitlines():
    p = line.split()
    if len(p) == 2 and p[0] in ("pswpin", "pswpout", "pgsteal_direct", "pgscan_direct"):
        try:
            v = int(p[1])
            if v >= 0:
                vm[p[0]] = v
        except ValueError:
            pass

mi = {}
for line in mi_txt.splitlines():
    if ":" not in line:
        continue
    k, rest = line.split(":", 1)
    if k in ("MemTotal", "MemFree", "MemAvailable", "SwapTotal", "SwapFree", "Buffers", "Cached"):
        p = rest.split()
        if p:
            try:
                v = int(p[0])
                if v >= 0:
                    mi[k] = v
            except ValueError:
                pass

xid_events, xid_src = None, "unavailable"
def has_real(out):
    for ln in out.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith("-- ") and s.endswith(" --"):
            continue
        return True
    return False

for cmd, src in (
    (["journalctl", "-k", "-b", "--no-pager", "-o", "short-monotonic"], "journalctl"),
    (["dmesg", "-T"], "dmesg"),
    (["dmesg"], "dmesg"),
):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=8)
        if r.returncode == 0 and has_real(r.stdout):
            xid_events = [ln.strip() for ln in r.stdout.splitlines() if XID_RE.search(ln)]
            xid_src = src
            break
    except Exception:
        continue

swap_used_kib = None
if "SwapTotal" in mi and "SwapFree" in mi and mi["SwapFree"] <= mi["SwapTotal"]:
    swap_used_kib = mi["SwapTotal"] - mi["SwapFree"]

swappiness = None
if sw_txt is not None:
    try:
        swappiness = int(sw_txt.strip())
    except ValueError:
        pass

print(json.dumps({
    "host": socket.gethostname(),
    "boot_id": boot_txt.strip() if boot_txt and boot_txt.strip() else None,
    "ts": time.time(),
    "mem_total_mib": round(mi["MemTotal"] / 1024.0, 1) if "MemTotal" in mi else None,
    "mem_avail_mib": round(mi["MemAvailable"] / 1024.0, 1) if "MemAvailable" in mi else None,
    "swap_total_mib": round(mi["SwapTotal"] / 1024.0, 1) if "SwapTotal" in mi else None,
    "swap_used_mib": round(swap_used_kib / 1024.0, 1) if swap_used_kib is not None else None,
    "swappiness": swappiness,
    "pswpin": vm.get("pswpin"),
    "pswpout": vm.get("pswpout"),
    "xid_count": len(xid_events) if isinstance(xid_events, list) else None,
    "xid_events": xid_events,
    "xid_source": xid_src,
}))
"""


def collect_remote(host: str, timeout: int = 30) -> Dict[str, Any]:
    """Collect snapshot on remote host via SSH stdin transport (zero shell-quoting hazards)."""
    try:
        r = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "--", host, "python3", "-"],
            input=_REMOTE_PROBE_PY,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        if r.returncode != 0:
            return {"host": host, "error": f"ssh exit {r.returncode}: {r.stderr.strip()[:200]}"}
        return json.loads(r.stdout)
    except Exception as exc:
        return {"host": host, "error": f"{type(exc).__name__}: {exc}"}


def collect_cluster(worker: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    snap: Dict[str, Dict[str, Any]] = {"head": collect_local()}
    if worker:
        snap["worker"] = collect_remote(worker)
    return snap


def diff_snapshot(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
    if "error" in before or "error" in after:
        return {"error": before.get("error") or after.get("error")}

    errors: List[str] = []
    if before.get("host") != after.get("host"):
        errors.append(f"host changed ({before.get('host')} -> {after.get('host')})")
    if before.get("boot_id") is None or after.get("boot_id") is None:
        errors.append("boot_id unavailable")
    elif before.get("boot_id") != after.get("boot_id"):
        errors.append(f"boot_id changed ({before.get('boot_id')} -> {after.get('boot_id')})")

    def _int_delta(key: str) -> Optional[int]:
        b, a = before.get(key), after.get(key)
        if type(b) is int and type(a) is int:
            return a - b
        return None

    def _flt_delta(key: str) -> Optional[float]:
        b, a = before.get(key), after.get(key)
        if isinstance(b, (int, float)) and not isinstance(b, bool) and isinstance(a, (int, float)) and not isinstance(a, bool):
            return round(float(a) - float(b), 1)
        return None

    b_src, a_src = before.get("xid_source"), after.get("xid_source")
    xid_source_changed = b_src != a_src
    b_ev, a_ev = before.get("xid_events"), after.get("xid_events")
    new_xids: Optional[List[str]] = None
    delta_xid: Optional[int] = None
    if not xid_source_changed and a_src not in (None, "unavailable"):
        if isinstance(b_ev, list) and isinstance(a_ev, list):
            # Event-set diff catches new Xids even if an old Xid rotated out of the log
            b_counts: Dict[str, int] = {}
            for line in b_ev:
                b_counts[line] = b_counts.get(line, 0) + 1
            a_counts: Dict[str, int] = {}
            for line in a_ev:
                a_counts[line] = a_counts.get(line, 0) + 1
            new_list: List[str] = []
            for line, cnt in a_counts.items():
                extra = cnt - b_counts.get(line, 0)
                if extra > 0:
                    new_list.extend([line] * extra)
            new_xids = new_list
            delta_xid = len(new_list)
        # Never fall back to count-only subtraction when event lists are missing (fail-closed)

    return {
        "host": after.get("host") or before.get("host"),
        "boot_id": after.get("boot_id"),
        "integrity_errors": errors,
        "elapsed_s": round(float(after["ts"]) - float(before["ts"]), 2)
        if isinstance(before.get("ts"), (int, float)) and isinstance(after.get("ts"), (int, float))
        else None,
        "delta_pswpin": _int_delta("pswpin"),
        "delta_pswpout": _int_delta("pswpout"),
        "delta_swap_used_mib": _flt_delta("swap_used_mib"),
        "delta_mem_avail_mib": _flt_delta("mem_avail_mib"),
        "mem_avail_after_mib": after.get("mem_avail_mib"),
        "swap_used_after_mib": after.get("swap_used_mib"),
        "swappiness": after.get("swappiness"),
        "delta_xid": delta_xid,
        "new_xids": new_xids,
        "xid_source_before": b_src,
        "xid_source_after": a_src,
        "xid_source_changed": xid_source_changed,
    }


def diff_cluster(
    before: Dict[str, Dict[str, Any]],
    after: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    if not before or not after:
        raise ValueError("Empty cluster snapshot cannot be compared")
    if set(before.keys()) != set(after.keys()):
        raise ValueError(f"Cluster roles changed: {sorted(before.keys())} -> {sorted(after.keys())}")
    return {role: diff_snapshot(before[role], after[role]) for role in sorted(before.keys())}


def check_gates(
    deltas: Dict[str, Dict[str, Any]],
    fail_on_swap: bool = True,
    fail_on_xid: bool = True,
) -> Tuple[bool, List[str]]:
    """Evaluate strict fail-closed zero-swap and zero-Xid gates. Returns (passed, reasons)."""
    if not deltas:
        return False, ["cluster: empty health delta snapshot"]
    reasons: List[str] = []
    for role, d in sorted(deltas.items()):
        if "error" in d:
            reasons.append(f"{role}: telemetry error: {d['error']}")
            continue
        for err in d.get("integrity_errors") or []:
            reasons.append(f"{role}: {err}")
        if fail_on_swap:
            v = d.get("delta_pswpout")
            if type(v) is not int:
                reasons.append(f"{role}: pswpout telemetry unavailable")
            elif v < 0:
                reasons.append(f"{role}: pswpout counter reset/decreased ({v})")
            elif v > 0:
                reasons.append(f"{role}: pswpout increased by {v} pages (swap-out detected)")
        if fail_on_xid:
            if d.get("xid_source_changed"):
                reasons.append(
                    f"{role}: Xid log source changed ({d.get('xid_source_before')} -> {d.get('xid_source_after')})"
                )
            elif d.get("xid_source_after") in (None, "unavailable"):
                reasons.append(f"{role}: NVRM Xid telemetry unavailable (journalctl/dmesg unreadable)")
            else:
                v = d.get("delta_xid")
                if type(v) is not int:
                    reasons.append(f"{role}: NVRM Xid delta unavailable")
                elif v < 0:
                    reasons.append(f"{role}: NVRM Xid counter reset/decreased ({v})")
                elif v > 0:
                    reasons.append(f"{role}: NVRM Xid increased by {v}")
    return len(reasons) == 0, reasons


def validate_snapshot(snap: Dict[str, Dict[str, Any]], require_xid: bool = True) -> List[str]:
    errors: List[str] = []
    if not snap:
        return ["empty cluster snapshot"]
    for role, node in sorted(snap.items()):
        if "error" in node:
            errors.append(f"{role}: {node['error']}")
            continue
        if type(node.get("pswpout")) is not int:
            errors.append(f"{role}: missing pswpout")
        if not node.get("boot_id"):
            errors.append(f"{role}: missing boot_id")
        if require_xid and node.get("xid_source") in (None, "unavailable"):
            errors.append(f"{role}: unreadable Xid kernel log")
    return errors


def format_summary(deltas: Dict[str, Dict[str, Any]]) -> str:
    lines = []
    for role, d in sorted(deltas.items()):
        if "error" in d:
            lines.append(f"  {role}: ERROR ({d['error']})")
            continue
        lines.append(
            f"  {role} ({d.get('host')}): Δpswpout={d.get('delta_pswpout')} "
            f"Δpswpin={d.get('delta_pswpin')} Δswap={d.get('delta_swap_used_mib')} MiB "
            f"avail={d.get('mem_avail_after_mib')} MiB (Δ{d.get('delta_mem_avail_mib')}) "
            f"swappiness={d.get('swappiness')} Δxid={d.get('delta_xid')} ({d.get('xid_source_after')})"
        )
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="GB10 unified-memory zero-swap & NVRM Xid guardrail")
    ap.add_argument("--worker", default=os.environ.get("WORKER") or None, help="Remote worker SSH host (e.g. spark8)")
    ap.add_argument("--save", metavar="FILE", help="Save current cluster snapshot to JSON file")
    ap.add_argument("--compare", metavar="FILE", help="Compare current snapshot against a saved baseline JSON")
    ap.add_argument("--no-fail-on-swap", action="store_true", help="Do not fail exit code on Δpswpout != 0")
    ap.add_argument("--no-fail-on-xid", action="store_true", help="Do not fail exit code on ΔXid != 0")
    ap.add_argument("--json", action="store_true", help="Print JSON output only")
    args = ap.parse_args(argv)

    if args.save and args.compare:
        same = os.path.realpath(args.save) == os.path.realpath(args.compare)
        if not same and os.path.exists(args.save) and os.path.exists(args.compare):
            same = os.path.samefile(args.save, args.compare)
        if same:
            print("ERROR: --save and --compare must not reference the same file", file=sys.stderr)
            return 2

    # Read baseline BEFORE saving anything so we never overwrite a baseline in-place
    baseline: Optional[Dict[str, Dict[str, Any]]] = None
    if args.compare:
        with open(args.compare, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        if not isinstance(loaded, dict) or not loaded:
            print("ERROR: --compare baseline JSON must be a non-empty object", file=sys.stderr)
            return 2
        baseline = loaded

    snap = collect_cluster(worker=args.worker)
    if args.save:
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(snap, f, indent=2)

    if baseline is not None:
        try:
            deltas = diff_cluster(baseline, snap)
            ok, reasons = check_gates(
                deltas,
                fail_on_swap=not args.no_fail_on_swap,
                fail_on_xid=not args.no_fail_on_xid,
            )
        except ValueError as exc:
            deltas = {}
            ok, reasons = False, [str(exc)]
        out = {"passed": ok, "reasons": reasons, "deltas": deltas, "after": snap}
        if args.json:
            print(json.dumps(out, indent=2))
        else:
            print("GB10 Health Delta:")
            print(format_summary(deltas))
            print(f"Gate: {'PASS' if ok else 'FAIL'}" + ("" if ok else " — " + "; ".join(reasons)))
        return 0 if ok else 1

    snap_errs = validate_snapshot(snap, require_xid=not args.no_fail_on_xid)
    if args.json:
        print(json.dumps(snap, indent=2))
    else:
        for role, n in sorted(snap.items()):
            if "error" in n:
                print(f"  {role}: ERROR ({n['error']})")
            else:
                print(
                    f"  {role} ({n.get('host')}): avail={n.get('mem_avail_mib')} MiB "
                    f"swap={n.get('swap_used_mib')}/{n.get('swap_total_mib')} MiB "
                    f"swappiness={n.get('swappiness')} pswpout={n.get('pswpout')} "
                    f"xids={n.get('xid_count')} ({n.get('xid_source')})"
                )
        if snap_errs:
            print("Snapshot issues: " + "; ".join(snap_errs), file=sys.stderr)
    return 0 if not snap_errs else 1


if __name__ == "__main__":
    raise SystemExit(main())
