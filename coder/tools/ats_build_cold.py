#!/usr/bin/env python3
"""Build the 64-byte-aligned ATS cold-expert side file for a DeepSeek-V4.1 1214 pack.

Read-only on the model pack; writes experts.bin + manifest.json (+ selection.json)
under --out.  The manifest is consumed by the TensorFold dsv41 patch
(TF_DSV41_ATS_ALIAS=<out>): only routed-expert .trellis tensors are aliased.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import time

import numpy as np

CHUNK = 8 << 20
_PROJ = ("w1", "w2", "w3")
_TRELLIS_RE = re.compile(r"^(layers\.\d+)\.ffn\.experts\.(\d+)\.(w1|w2|w3)\.trellis$")


def header(path: str):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return n, json.loads(fh.read(n))


def scan_pack(model_dir: str):
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    with open(idx_path, encoding="utf-8") as fh:
        wm = json.load(fh)["weight_map"]
    by_shard = {}
    for k, sh in wm.items():
        mm = _TRELLIS_RE.match(k)
        if not mm:
            continue
        by_shard.setdefault(sh, []).append(k)
    expert_bytes = {}
    tensors = {}
    for shard, keys in by_shard.items():
        n, hdr = header(os.path.join(model_dir, shard))
        for k in keys:
            mm = _TRELLIS_RE.match(k)
            v = hdr[k]
            off0, off1 = v["data_offsets"]
            nb = off1 - off0
            key = (mm.group(1), int(mm.group(2)))
            ent = expert_bytes.setdefault(key, [0, []])
            ent[0] += nb
            ent[1].append(k)
            tensors[k] = {
                "shard": shard,
                "dtype": v["dtype"],
                "shape": list(v["shape"]),
                "file_offset": 8 + n + off0,
                "len": nb,
                "layer": mm.group(1),
                "expert": int(mm.group(2)),
                "proj": mm.group(3),
            }
    return tensors, {k: (v[0], v[1]) for k, v in expert_bytes.items()}


def load_stats(path: str):
    with open(path, encoding="utf-8") as fh:
        s = json.load(fh)
    if s.get("format") != "tf-dsv41-route-stats-v1":
        raise SystemExit(f"unexpected route stats format in {path}: {s.get('format')}")
    return s


def norm_fallback_scores(model_dir: str):
    """Approximate per-layer expert probabilities from router row L2 norms."""
    import struct
    idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json"), encoding="utf-8"))["weight_map"]
    scores = {}
    for L in range(40):
        name = f"layers.{L}.ffn.gate.weight"
        sh = idx.get(name)
        if sh is None:
            continue
        path = os.path.join(model_dir, sh)
        n, hdr = header(path)
        v = hdr[name]
        off0, off1 = v["data_offsets"]
        with open(path, "rb") as f:
            f.seek(8 + n + off0)
            raw = f.read(off1 - off0)
        arr = np.frombuffer(raw, dtype="<u2")
        f32 = (arr.astype(np.uint32) << 16).view(np.float32).reshape(v["shape"])
        norms = np.linalg.norm(f32.astype(np.float64), axis=1)
        scores[L] = norms / max(float(norms.sum()), 1e-12)
    return scores


def load_explicit(path: str):
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    out = {}
    for k, v in raw.items():
        if not v:
            continue
        if k.startswith("L"):
            lay = "layers." + k[1:]
        elif re.match(r"^\d+$", k):
            lay = "layers." + k
        else:
            lay = k
        out[lay] = sorted({int(x) for x in v})
    return out


def select_cold_scores(scores, expert_bytes, budget_bytes, rows_per_step, log=print):
    cand = []
    for li, probs in sorted(scores.items()):
        lay = f"layers.{li}"
        for eid, p in enumerate(probs):
            key = (lay, eid)
            if key not in expert_bytes:
                continue
            p = float(p)
            if p <= 0.0:
                p = 1e-12
            q = 1.0 - (1.0 - p) ** rows_per_step
            cand.append((q, p, lay, eid, expert_bytes[key][0]))
    cand.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    sel, used = {}, 0
    for q, p, lay, eid, nb in cand:
        if used + nb > budget_bytes:
            continue
        used += nb
        sel.setdefault(lay, []).append(eid)
        if used >= budget_bytes:
            break
    for lay in sel:
        sel[lay].sort()
    log(f"selected {sum(len(v) for v in sel.values())} cold experts over {len(sel)} layers, "
        f"{used / 2**30:.3f} GiB (norm fallback, budget {budget_bytes / 2**30:.3f} GiB)")
    return sel


def select_cold(stats, expert_bytes, budget_bytes, rows_per_step, log=print):
    layers = stats["layers"]
    experts = stats["experts"]
    tokens = stats["tokens"]
    counts = stats["counts"]
    cand = []
    for li in range(min(layers, len(tokens))):
        if tokens[li] <= 0:
            continue
        lay = f"layers.{li}"
        t = float(tokens[li])
        for eid in range(experts):
            key = (lay, eid)
            if key not in expert_bytes:
                continue
            p = float(counts[li][eid]) / t
            if p <= 0.0:
                p = 1e-12
            q = 1.0 - (1.0 - p) ** rows_per_step
            cand.append((q, p, lay, eid, expert_bytes[key][0]))
    cand.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    sel = {}
    used = 0
    for q, p, lay, eid, nb in cand:
        if used + nb > budget_bytes:
            continue
        used += nb
        sel.setdefault(lay, []).append(eid)
        if used >= budget_bytes:
            break
    for lay in sel:
        sel[lay].sort()
    covered = sum(len(v) for v in sel.values())
    log(f"selected {covered} cold experts over {len(sel)} layers, {used / 2**30:.3f} GiB "
        f"(budget {budget_bytes / 2**30:.3f} GiB, {len(cand)} candidates)")
    for lay in sorted(sel)[:8]:
        eids = sel[lay]
        qs = [x[0] for x in cand if x[2] == lay and x[3] in set(eids)]
        log(f"  {lay}: {len(eids)} experts, q_e {min(qs):.5f}..{max(qs):.5f}")
    return sel


def select_explicit(sel, expert_bytes, budget_bytes, log=print):
    used = 0
    out = {}
    for lay, eids in sel.items():
        if lay.startswith("mtp."):
            continue
        for eid in eids:
            key = (lay, eid)
            if key not in expert_bytes:
                raise SystemExit(f"expert {lay}.{eid} not in pack")
            used += expert_bytes[key][0]
            out.setdefault(lay, []).append(eid)
        out[lay] = sorted(out.get(lay, []))
    if used > budget_bytes:
        log(f"warning: explicit selection {used / 2**30:.3f} GiB exceeds budget {budget_bytes / 2**30:.3f} GiB")
    log(f"selected {sum(len(v) for v in out.values())} explicit cold experts, {used / 2**30:.3f} GiB")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget-gib", type=float, default=8.0)
    ap.add_argument("--rows", type=int, default=7, help="rows per decode step for touch probability")
    ap.add_argument("--select-stats", default="", help="route stats JSON from TF_DSV41_ROUTE_STATS")
    ap.add_argument("--norm-fallback", action="store_true", help="use router row L2 norms when no route stats are available")
    ap.add_argument("--experts-json", default="", help='explicit {"layers.4": [..]} selection')
    ap.add_argument("--exclude-upgrades", default="", help="upgrade selection JSON; exclude its (layer, expert) groups")
    ap.add_argument("--align", type=int, default=64)
    ap.add_argument("--file", default="experts.bin")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    assert a.align >= 16 and (a.align & (a.align - 1)) == 0
    if not a.select_stats and not a.experts_json and not a.norm_fallback:
        raise SystemExit("need --select-stats, --experts-json or --norm-fallback")

    tensors, expert_bytes = scan_pack(a.model_dir)
    log = print
    if a.experts_json:
        sel = select_explicit(load_explicit(a.experts_json), expert_bytes,
                              int(a.budget_gib * 2**30), log=log)
        source = {"kind": "explicit", "path": os.path.abspath(a.experts_json)}
    elif a.norm_fallback:
        sel = select_cold_scores(norm_fallback_scores(a.model_dir), expert_bytes,
                                 int(a.budget_gib * 2**30), a.rows, log=log)
        source = {"kind": "router_norm_fallback", "rows": a.rows}
    else:
        sel = select_cold(load_stats(a.select_stats), expert_bytes,
                          int(a.budget_gib * 2**30), a.rows, log=log)
        source = {"kind": "route_stats", "path": os.path.abspath(a.select_stats), "rows": a.rows}

    excluded = {}
    if a.exclude_upgrades:
        with open(a.exclude_upgrades, encoding="utf-8") as fh:
            up = json.load(fh)
        for g in up.get("groups", []):
            excluded.setdefault(f"layers.{g['L']}", set()).add(int(g["E"]))
        before = sum(len(v) for v in sel.values())
        for lay in list(sel):
            sel[lay] = [e for e in sel[lay] if e not in excluded.get(lay, set())]
            if not sel[lay]:
                del sel[lay]
        after = sum(len(v) for v in sel.values())
        log(f"excluded {before - after} cold experts overlapping upgrades")

    keys = []
    for lay, eids in sel.items():
        for eid in eids:
            for p in _PROJ:
                k = f"{lay}.ffn.experts.{eid}.{p}.trellis"
                if k not in tensors:
                    raise SystemExit(f"selected tensor missing from pack: {k}")
                keys.append(k)
    keys.sort()
    if not keys:
        raise SystemExit("nothing selected")
    hdrs = {sh: header(os.path.join(a.model_dir, sh)) for sh in sorted({tensors[k]["shard"] for k in keys})}

    align = a.align
    os.makedirs(a.out, exist_ok=True)
    out_path = os.path.join(a.out, a.file)
    total = 0
    plan = []
    for k in keys:
        t = tensors[k]
        n, _ = hdrs[t["shard"]]
        plan.append((t["shard"], 8 + n + t["file_offset"] - (8 + n), t["len"], k, t["dtype"], t["shape"]))
    # file_offset already includes the header; use it directly
    plan = [(tensors[k]["shard"], tensors[k]["file_offset"], tensors[k]["len"], k,
             tensors[k]["dtype"], tensors[k]["shape"]) for k in keys]
    total_raw = sum(x[2] for x in plan)
    total_aligned = sum((x[2] + align - 1) // align * align for x in plan)
    if total_raw > int(a.budget_gib * 2**30) * 1.02:
        log(f"warning: selected trellis payload {total_raw / 2**30:.3f} GiB exceeds budget")
    log(f"{len(plan)} tensors, {total_raw / 2**30:.3f} GiB payload, {total_aligned / 2**30:.3f} GiB aligned, align={align}")
    if a.dry_run:
        for sh, off, nb, k, dt, shp in plan[:5]:
            log(f"  {k} {dt}{shp} {nb} bytes")
        return 0

    free = os.statvfs(a.out).f_bavail * os.statvfs(a.out).f_frsize
    if free < total_aligned * 1.02:
        raise SystemExit(f"not enough space: need {total_aligned / 2**30:.1f} GiB, have {free / 2**30:.1f}")

    t0 = time.time()
    tm = {}
    cur = 0
    with open(out_path + ".tmp", "wb") as out:
        for i, (shard, abs_off, nb, k, dt, shp) in enumerate(plan):
            pad = (-cur) % align
            if pad:
                out.write(b"\0" * pad)
                cur += pad
            off = cur
            with open(os.path.join(a.model_dir, shard), "rb") as src:
                src.seek(abs_off)
                left = nb
                while left:
                    buf = src.read(min(CHUNK, left))
                    if not buf:
                        raise RuntimeError(f"short read {k}")
                    out.write(buf)
                    left -= len(buf)
            tm[k] = {"offset": off, "len": nb, "dtype": dt, "shape": list(shp)}
            cur += nb
            if (i + 1) % 2000 == 0:
                el = time.time() - t0
                log(f"  {i + 1}/{len(plan)} {cur / 2**30:.2f} GiB {cur / 2**20 / max(el, 1e-6):.1f} MiB/s")
        pad = (-cur) % align
        if pad:
            out.write(b"\0" * pad)
            cur += pad
        out.flush()
        os.fsync(out.fileno())
    os.replace(out_path + ".tmp", out_path)
    if os.path.getsize(out_path) != cur:
        raise SystemExit("side file size mismatch")

    # verify: offsets on grid, byte-exact spot check
    bad = [k for k, v in tm.items() if v["offset"] % align]
    if bad:
        raise SystemExit(f"grid violation: {bad[:3]}")
    step = max(1, len(plan) // 32)
    with open(out_path, "rb") as out:
        for shard, abs_off, nb, k, dt, shp in plan[::step]:
            off = tm[k]["offset"]
            with open(os.path.join(a.model_dir, shard), "rb") as src:
                src.seek(abs_off)
                a_bytes = src.read(min(nb, 1 << 20))
            out.seek(off)
            b_bytes = out.read(len(a_bytes))
            if hashlib.sha256(a_bytes).digest() != hashlib.sha256(b_bytes).digest():
                raise SystemExit(f"verify mismatch {k}")

    man = {
        "format": "tf-dsv41-ats-v1",
        "model_dir": os.path.abspath(a.model_dir),
        "file": a.file,
        "align": align,
        "bytes": os.path.getsize(out_path),
        "tensors": tm,
        "selection": {lay: eids for lay, eids in sorted(sel.items())},
        "source": source,
        "excluded_upgrades": os.path.abspath(a.exclude_upgrades) if a.exclude_upgrades else None,
    }
    man_path = os.path.join(a.out, "manifest.json")
    with open(man_path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(man, fh, indent=1, sort_keys=True)
    os.replace(man_path + ".tmp", man_path)
    with open(os.path.join(a.out, "selection.json"), "w", encoding="utf-8") as fh:
        json.dump({lay: eids for lay, eids in sorted(sel.items())}, fh, indent=1, sort_keys=True)
    log(f"wrote {man_path} and {out_path} ({cur / 2**30:.3f} GiB, {len(tm)} tensors, {time.time()-t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
