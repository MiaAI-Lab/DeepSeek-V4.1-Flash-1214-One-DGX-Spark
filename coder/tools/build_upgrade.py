#!/usr/bin/env python3
"""Build an upgraded 1214 pack: base pack + one side shard of selected tensors from the 2.25 source.

All unchanged base files are hardlinked; the new index remaps only upgraded tensor names to
upgrade-00001.safetensors (TensorFold's index owner check skips stale base copies).
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import sys

CHUNK = 16 << 20


def scan_index(pack):
    idx = json.load(open(os.path.join(pack, "model.safetensors.index.json"), encoding="utf-8"))["weight_map"]
    H = {}
    headers = {}
    for fn in sorted(set(idx.values())):
        with open(os.path.join(pack, fn), "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
        headers[fn] = h
        for k, v in h.items():
            if k == "__metadata__":
                continue
            H[k] = {"file": fn, "dtype": v["dtype"], "shape": tuple(v["shape"]),
                    "off0": v["data_offsets"][0], "off1": v["data_offsets"][1], "hdr": 8 + n}
    return H


def scan_source(pack):
    H = {}
    for fn in sorted(os.listdir(pack)):
        if not fn.endswith(".safetensors"):
            continue
        with open(os.path.join(pack, fn), "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
        for k, v in h.items():
            if k == "__metadata__":
                continue
            H[k] = {"file": fn, "dtype": v["dtype"], "shape": tuple(v["shape"]),
                    "off0": v["data_offsets"][0], "off1": v["data_offsets"][1], "hdr": 8 + n}
    return H


def copy_range(path, abs_off, n, dst):
    with open(path, "rb") as f:
        f.seek(abs_off)
        left = n
        while left > 0:
            b = f.read(min(CHUNK, left))
            if not b:
                raise IOError("short read " + path)
            dst.write(b)
            left -= len(b)


def main() -> int:
    sel_path = sys.argv[1]
    out = sys.argv[2]
    sel = json.load(open(sel_path, encoding="utf-8"))
    base = sel["base"]
    src = sel["source"]
    names = sorted(sel["tensors"])
    A = scan_index(base)
    S = scan_source(src)
    miss = [n for n in names if n not in A or n not in S]
    if miss:
        raise SystemExit(f"missing tensors: {miss[:5]}")
    for n in names:
        if A[n]["dtype"] != S[n]["dtype"]:
            raise SystemExit(f"dtype mismatch {n}")
        if len(A[n]["shape"]) != len(S[n]["shape"]):
            raise SystemExit(f"rank mismatch {n}")
        if n.endswith(".trellis"):
            if A[n]["shape"][:-1] != S[n]["shape"][:-1]:
                raise SystemExit(f"trellis inner shape mismatch {n}")
        elif A[n]["shape"] != S[n]["shape"]:
            raise SystemExit(f"shape mismatch {n}")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; remove it first")
    os.makedirs(out)
    for fn in os.listdir(base):
        srcp = os.path.join(base, fn)
        dstp = os.path.join(out, fn)
        if os.path.isdir(srcp):
            continue
        if fn == "model.safetensors.index.json":
            continue
        try:
            os.link(srcp, dstp)
        except OSError:
            import shutil
            shutil.copy2(srcp, dstp)

    newname = "upgrade-00001.safetensors"
    hdr = {}
    off = 0
    for n in names:
        nb = S[n]["off1"] - S[n]["off0"]
        hdr[n] = {"dtype": S[n]["dtype"], "shape": list(S[n]["shape"]),
                  "data_offsets": [off, off + nb]}
        off += nb
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    hb += b" " * ((-len(hb)) % 8)
    with open(os.path.join(out, newname), "wb") as dst:
        dst.write(struct.pack("<Q", len(hb)))
        dst.write(hb)
        for n in names:
            copy_range(os.path.join(src, S[n]["file"]), S[n]["hdr"] + S[n]["off0"],
                       S[n]["off1"] - S[n]["off0"], dst)

    idx = json.load(open(os.path.join(base, "model.safetensors.index.json"), encoding="utf-8"))
    wm = idx["weight_map"]
    delta = 0
    for n in names:
        delta += (S[n]["off1"] - S[n]["off0"]) - (A[n]["off1"] - A[n]["off0"])
        wm[n] = newname
    md = idx.get("metadata")
    if md and "total_size" in md:
        md["total_size"] = md["total_size"] + delta
    with open(os.path.join(out, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump(idx, f)

    C = scan_index(out)
    if set(C) != set(A):
        raise SystemExit("index tensor set changed")
    for n in names:
        if C[n]["file"] != newname or C[n]["shape"] != S[n]["shape"]:
            raise SystemExit(f"mapping wrong {n}")
    # spot byte check
    for n in names[:16] + names[-8:]:
        def digest(pack, rec, other=False):
            with open(os.path.join(pack, rec["file"] if not other else rec["file"]), "rb") as f:
                pass
        with open(os.path.join(src, S[n]["file"]), "rb") as f:
            f.seek(S[n]["hdr"] + S[n]["off0"])
            want = hashlib.sha256(f.read(S[n]["off1"] - S[n]["off0"])).digest()
        with open(os.path.join(out, newname), "rb") as f:
            f.seek(C[n]["hdr"] + C[n]["off0"])
            got = hashlib.sha256(f.read(C[n]["off1"] - C[n]["off0"])).digest()
        if want != got:
            raise SystemExit(f"byte mismatch {n}")
    print(f"built {out}")
    print(f"side shard: {os.path.getsize(os.path.join(out, newname))/2**20:.1f} MiB, "
          f"{len(names)} tensors, logical +{delta/2**30:.3f} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
