"""Complete the Triton AOT needs for short prefill tails at long contexts."""
import json
import sys
from pathlib import Path


def add_prefill_variants(needs, signatures):
    # INDEX_BOUND selects _dtopk_b for decode. A short last prefill segment
    # can still call _dtopk, even if none of aot-needs' sampled cuts did.
    kernels = needs["kernels"]
    bounded = [k for k in kernels if k["fn"] == "_dtopk_b"]
    if not bounded:
        return

    # These are ABI twins in the pinned sources. Keep the actual rank's
    # constexprs and alignment specializations (including non-div16 NK).
    sigs = signatures["kernels"]
    plain, = sigs["_dtopk"]
    twin, = sigs["_dtopk_b"]
    if plain["params"] != twin["params"]:
        raise ValueError("Incompatible _dtopk and _dtopk_b signatures")
    for k in bounded:
        if not any(p["fn"] == "_dtopk" and p["consts"] == k["consts"]
                   and p["runtime"] == k["runtime"] for p in kernels):
            kernels.append(dict(k, fn="_dtopk", function=plain["function"], launches=0))


if __name__ == "__main__":
    sig_path, needs_path = map(Path, sys.argv[1:])
    plan = json.loads(needs_path.read_text())
    add_prefill_variants(plan, json.loads(sig_path.read_text()))
    needs_path.write_text(json.dumps(plan, indent=1) + "\n")
