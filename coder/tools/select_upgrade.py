#!/usr/bin/env python3
"""Traffic-weighted upgrade selection for DeepSeek-V4.1 1214 (base 1.55 -> source 2.25 bpw).

score(group) = p_e(layer, expert) * sum_proj(2^-bits_base - 2^-bits_source)
where p_e = counts[layer][expert] / tokens[layer] from TF_DSV41_ROUTE_STATS (or router row-norm fallback).
Cold experts are excluded. One best group per layer first (coverage), then global score fill.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import struct

_PROJ = ("w1", "w2", "w3")
_TRELLIS_RE = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.(w1|w2|w3)\.trellis$")


def scan_index(pack):
    idx = json.load(open(os.path.join(pack, "model.safetensors.index.json"), encoding="utf-8"))["weight_map"]
    headers = {}
    H = {}
    for sh in sorted(set(idx.values())):
        with open(os.path.join(pack, sh), "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        headers[sh] = hdr
        base_off = 8 + n
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            H[k] = {"file": sh, "dtype": v["dtype"], "shape": tuple(v["shape"]),
                    "off0": v["data_offsets"][0], "off1": v["data_offsets"][1],
                    "hdr": base_off}
    return H


def scan_actual(pack):
    H = {}
    for path in sorted(glob.glob(os.path.join(pack, "*.safetensors"))):
        fn = os.path.basename(path)
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        base_off = 8 + n
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            if not k.startswith("layers."):
                continue
            H[k] = {"file": fn, "dtype": v["dtype"], "shape": tuple(v["shape"]),
                    "off0": v["data_offsets"][0], "off1": v["data_offsets"][1],
                    "hdr": base_off}
    return H


def load_pe(stats_path, base, H):
    if not stats_path:
        # fallback: router row L2 norm (per layer) as an importance prior
        pe = {}
        for L in range(40):
            name = f"layers.{L}.ffn.gate.weight"
            rec = H.get(name)
            if rec is None:
                continue
            with open(os.path.join(base, rec["file"]), "rb") as f:
                f.seek(rec["hdr"] + rec["off0"])
                raw = f.read(rec["off1"] - rec["off0"])
            import numpy as np
            arr = np.frombuffer(raw, dtype="<u2")
            f32 = (arr.astype(np.uint32) << 16).view(np.float32).reshape(rec["shape"])
            norms = np.linalg.norm(f32.astype(np.float64), axis=1)
            pe[L] = norms / max(float(norms.sum()), 1e-12)
        return pe, None
    s = json.load(open(stats_path, encoding="utf-8"))
    if s.get("format") != "tf-dsv41-route-stats-v1":
        raise SystemExit(f"unexpected stats format: {s.get('format')}")
    pe = {}
    for L in range(min(40, s["layers"])):
        t = float(s["tokens"][L]) if s["tokens"][L] > 0 else 0.0
        if t <= 0:
            pe[L] = [0.0] * s["experts"]
        else:
            pe[L] = [c / t for c in s["counts"][L]]
    return pe, s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.expanduser("~/models/hf/DeepSeek-V4.1-Flash-1214-One-DGX-Spark"))
    ap.add_argument("--source", default=os.path.expanduser(
        "~/.cache/huggingface/hub/models--jayleaton--DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw/snapshots/41c972505348cffc34892f03d19af5aa9225d496"))
    ap.add_argument("--stats", default="", help="route stats JSON (optional; router-norm fallback)")
    ap.add_argument("--cold", default="", help="cold selection JSON to exclude")
    ap.add_argument("--budget-gib", type=float, default=8.0)
    ap.add_argument("--max-bits", type=float, default=5.0)
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "bench", "upgrade_selection.json"))
    a = ap.parse_args()
    budget = int(a.budget_gib * 2 ** 30)

    A = scan_index(a.base)
    S = scan_actual(a.source)
    pe, stats = load_pe(a.stats, a.base, A)

    cold_set = set()
    if a.cold:
        c = json.load(open(a.cold, encoding="utf-8"))
        for k, v in c.items():
            if k.startswith("layers."):
                L = int(k.split(".")[1])
                for e in v:
                    cold_set.add((L, int(e)))
        print(f"excluding {len(cold_set)} cold experts")

    groups = []
    for L in range(a.layers):
        for E in range(384):
            if (L, E) in cold_set:
                continue
            kinds, cost, gain, trans = [], 0, 0.0, []
            for kind in _PROJ:
                nm = f"layers.{L}.ffn.experts.{E}.{kind}.trellis"
                if nm not in A or nm not in S:
                    continue
                ka = A[nm]["shape"][-1] / 16.0
                kb = S[nm]["shape"][-1] / 16.0
                if ka < kb <= a.max_bits:
                    kinds.append(kind)
                    cost += (S[nm]["off1"] - S[nm]["off0"]) - (A[nm]["off1"] - A[nm]["off0"])
                    gain += 2.0 ** (-ka) - 2.0 ** (-kb)
                    trans.append(f"{kind}:{ka:g}->{kb:g}")
            if kinds:
                p = float(pe.get(L, [0.0] * 384)[E]) if pe else 1.0
                groups.append({"L": L, "E": E, "kinds": kinds, "cost": cost,
                               "gain": gain, "p": round(p, 8), "score": p * gain,
                               "trans": trans})
    total_cost = sum(g["cost"] for g in groups)
    print(f"candidates {len(groups)}  total {total_cost/2**30:.2f} GiB")
    by_layer = collections.defaultdict(list)
    for g in groups:
        by_layer[g["L"]].append(g)
    sel, spent, used = [], 0, set()

    def take(g):
        nonlocal spent
        if spent + g["cost"] <= budget and (g["L"], g["E"]) not in used:
            sel.append(g)
            spent += g["cost"]
            used.add((g["L"], g["E"]))
            return True
        return False

    for L in range(a.layers):
        gl = sorted(by_layer.get(L, []), key=lambda g: g["score"], reverse=True)
        if gl:
            take(gl[0])
    for g in sorted(groups, key=lambda g: g["score"], reverse=True):
        take(g)

    tensors = []
    for g in sel:
        for kind in g["kinds"]:
            for suf in ("trellis", "suh", "svh", "mul1"):
                nm = f"layers.{g['L']}.ffn.experts.{g['E']}.{kind}.{suf}"
                if nm not in A or nm not in S:
                    raise SystemExit(f"missing companion tensor {nm}")
                tensors.append(nm)
    tensors.sort()
    # verify compatibility
    for nm in tensors:
        if A[nm]["dtype"] != S[nm]["dtype"]:
            raise SystemExit(f"dtype mismatch {nm}")
        if len(A[nm]["shape"]) != len(S[nm]["shape"]):
            raise SystemExit(f"rank mismatch {nm}")
        if nm.endswith(".trellis"):
            if A[nm]["shape"][:-1] != S[nm]["shape"][:-1]:
                raise SystemExit(f"trellis inner-shape mismatch {nm}")
        elif A[nm]["shape"] != S[nm]["shape"]:
            raise SystemExit(f"shape mismatch {nm}")

    cov = collections.Counter(g["L"] for g in sel)
    trans = collections.Counter(t for g in sel for t in g["trans"])
    print(f"selected {len(sel)} groups  {spent/2**30:.3f} GiB  layers {len(cov)}/{a.layers}")
    print("per layer:", {k: cov[k] for k in sorted(cov)})
    print("transitions:", dict(sorted(trans.items())))
    out = {
        "budget": budget, "spent_bytes": spent, "base": os.path.abspath(a.base),
        "source": os.path.abspath(a.source), "stats": os.path.abspath(a.stats) if a.stats else None,
        "cold": os.path.abspath(a.cold) if a.cold else None,
        "max_bits": a.max_bits, "n_groups": len(sel), "n_tensors": len(tensors),
        "groups": [{k: g[k] for k in ("L", "E", "kinds", "cost", "gain", "p", "score", "trans")} for g in sel],
        "tensors": tensors,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
