#!/usr/bin/env python3
"""Replay text/token traffic through a running TensorFold server for TF_DSV41_ROUTE_STATS.

Run the server with ROUTE_STATS_DIR=<dir> TF_DSV41_ROUTE_STATS=/route_stats/route_stats.json
and (for the capture run only) GRAPHS=0 DRAFTS=0. Stop the server cleanly afterwards to
flush route_stats.json.
"""
import json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = os.environ.get("BASE", "http://127.0.0.1:8888")
SOURCES = os.environ.get("CORPUS", "").split(",") if os.environ.get("CORPUS") else [
    os.path.expanduser("~/Applications/ds41/coder/bench/corpus_ref.jsonl"),
    os.path.expanduser("~/Applications/ds41/coder/bench/corpus_long.jsonl"),
]
CONC = int(os.environ.get("CONC", "2"))
CAP_TEXT = int(os.environ.get("CAP_TEXT", "0"))


def model_name():
    with urllib.request.urlopen(BASE + "/v1/models", timeout=30) as r:
        return json.load(r)["data"][0]["id"]


def post(name, text):
    body = json.dumps({"model": name, "prompt": text, "max_tokens": 1,
                       "temperature": 0}).encode()
    req = urllib.request.Request(BASE + "/v1/completions", body,
                                 {"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=1200) as r:
                return json.load(r)["usage"]["prompt_tokens"]
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1)


def main():
    name = model_name()
    total_tokens = 0
    t0 = time.time()
    for path in SOURCES:
        if not path or not os.path.exists(path):
            print("skip missing", path, flush=True)
            continue
        seqs, total = [], 0
        for line in open(path, encoding="utf-8"):
            d = json.loads(line)
            text = d.get("text") or d.get("prompt") or ""
            if not text:
                continue
            if CAP_TEXT and total + d.get("n_tokens", 0) > CAP_TEXT:
                break
            seqs.append(text)
            total += int(d.get("n_tokens", 0))
        print(f"=== {path}: {len(seqs)} seqs {total} tokens", flush=True)
        done = [0, 0]

        def run(text):
            try:
                n = post(name, text)
            except Exception as e:
                print("request failed:", e, flush=True)
                n = 0
            done[0] += 1
            done[1] += n
            if done[0] % 10 == 0:
                print(f"  {done[0]}/{len(seqs)} seqs {done[1]} tok", flush=True)

        with ThreadPoolExecutor(CONC) as ex:
            list(ex.map(run, seqs))
        total_tokens += done[1]
    print(f"sent {total_tokens} tokens in {time.time()-t0:.0f}s; stop server cleanly to flush route_stats.json")


if __name__ == "__main__":
    main()
