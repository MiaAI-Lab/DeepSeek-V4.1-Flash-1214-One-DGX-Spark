"""Stream six interleaved histories with shared context and a private marker per lane.

The first wave checks cold admission. Each new wave reverses or rotates the prior order.
Require an exact answer, reported cache hits and a fresh prefix. Output contains metrics only.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import secrets
from statistics import median
import sys
from threading import Event
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import checklib as C  # noqa: E402
from cache_usage import prompt_counts  # noqa: E402
from prefix_fanout import level_messages  # noqa: E402


STARTS = ("together", "first-token", "first-reply")


def wave(pool, server, inputs, order, mode):
    """Only stagger the cold wave. Charge the waiting time to every follower."""
    if mode not in STARTS:
        raise ValueError("unknown start mode")
    start = time.monotonic()

    def request(i, first=None, cancel=None):
        offset = time.monotonic() - start
        return offset, server.stream(inputs[i], 160, keep_text=True, first=first,
                                     first_content_only=True, cancel=cancel)

    requests = []
    if mode != "together" and len(order) > 1:
        ready, cancel = Event(), Event()
        leader = pool.submit(request, order[0], ready if mode == "first-token" else None, cancel)
        requests.append((order[0], leader))
        # A failed or empty stream can finish without a single content event.
        leader.add_done_callback(lambda _: ready.set())
        if not ready.wait(server.timeout):
            cancel.set()
            raise ValueError("timed out waiting for the first lane")
        if leader.done():
            _, row = leader.result()
            if (row.get("error") or row.get("cancelled") or not row.get("ttft")
                    or row.get("finish_reason") != "stop"):
                raise ValueError(f"first lane failed before fan-out ({row.get('error') or 'no complete reply'})")
        order = order[1:]
    requests.extend((i, pool.submit(request, i)) for i in order)
    replies = [(i, *future.result()) for i, future in requests]
    return replies, time.monotonic() - start


def measure(server, lanes, turns, tokens, seed, salt, start_mode="together"):
    inputs = level_messages(salt, lanes, lanes, tokens, seed)
    expected = []
    for i, history in enumerate(inputs):
        marker = f"lane-{i:02d}-{C.sha(salt + str(i))[:6]}"
        expected.append(" ".join([marker] * 8))
        history[-1]["content"] = (
            f"Your private marker is {marker}. Repeat the marker 8 times on one line, "
            "separated by single spaces. Output nothing else."
        )
    waves = []
    with ThreadPoolExecutor(max_workers=lanes) as pool:
        for turn in range(turns + 1):
            order = [(i + turn // 2) % lanes for i in range(lanes)]
            if turn % 2:
                order.reverse()
            replies, wall = wave(pool, server, inputs, order, "together" if turn else start_mode)
            rows = []
            for i, offset, reply in replies:
                if (reply.get("error") or reply.get("cancelled") or reply.get("finish_reason") != "stop"
                        or (reply.get("text") or "").strip() != expected[i]):
                    detail = reply.get("error") or ("cancelled" if reply.get("cancelled")
                                                    else reply.get("finish_reason"))
                    raise ValueError(f"wrong, stale or incomplete reply on lane {i}, turn {turn} ({detail})")
                prompt, cached = prompt_counts(reply, {"cached_tokens": reply.get("cached_tokens")})
                ttft = reply.get("ttft")
                generated = reply.get("completion_tokens")
                if (cached is None or type(generated) is not int or generated <= 1
                        or type(ttft) not in (float, int) or not math.isfinite(ttft) or ttft <= 0):
                    raise ValueError(f"missing or invalid metrics on lane {i}, turn {turn}")
                if turn and cached * 10 < 9 * prompt:
                    raise ValueError(f"under 90% reuse on lane {i}, turn {turn}")
                rows.append(dict(lane=i, prompt=prompt, cached=cached, generated=generated,
                                 ttft=ttft, start_delay=offset, wave_ttft=offset + ttft))
                inputs[i] = inputs[i] + [
                    {"role": "assistant", "content": expected[i]},
                    {"role": "user", "content": f"Round {turn + 1}. Repeat the same line exactly."}]
            if not turn and all(r["cached"] * 10 > r["prompt"] for r in rows):
                raise ValueError("no cold leader for this prefix")
            waves.append(dict(turn=turn, wall=wall, rows=rows,
                              tokens_per_second=sum(r["generated"] for r in rows) / wall))
    cold = waves[0]["rows"]
    warm = [row for wave in waves[1:] for row in wave["rows"]]
    ttfts = sorted(r["ttft"] for r in warm)
    # Several simultaneous arrivals may all be cold. Report their median request TTFT.
    cold_leaders = [r["ttft"] for r in cold if r["cached"] * 10 <= r["prompt"]]
    return dict(lanes=lanes, turns=turns, tokens=tokens, waves=waves, seed=seed, salt_sha=C.sha(salt),
                start_mode=start_mode, cold_computed=sum(r["prompt"] - r["cached"] for r in cold),
                cold_last_ttft=max(r["wave_ttft"] for r in cold),
                cold_leader_ttft=median(cold_leaders),
                warm_ttft=median(ttfts), warm_p95=ttfts[math.ceil(.95 * len(ttfts)) - 1],
                min_reuse=min(r["cached"] / r["prompt"] for r in warm),
                warm_wall_tok_s=median(w["tokens_per_second"] for w in waves[1:]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default=C.default_url())
    ap.add_argument("--model", default=os.environ.get("MODEL", C.DEFAULT_MODEL))
    ap.add_argument("--turns", type=int, default=5)
    ap.add_argument("--tokens", type=int, default=32768)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--start-mode", choices=STARTS, default="together",
                    help="release other cold requests immediately, at first content, or after the first reply")
    args = C.use_api_key_args(C.add_api_key_arg(ap).parse_args())
    if not 4 <= args.turns <= 16 or not 8192 <= args.tokens <= 131072:
        ap.error("expected 4..16 turns at 8192..131072 shared tokens")
    server = C.Server(args.url, args.model, 1800, args.seed)
    for lanes in (1, 6):
        try:
            data = measure(server, lanes, args.turns, args.tokens, args.seed, secrets.token_hex(8), args.start_mode)
        except ValueError as exc:
            sys.exit(f"prefix_lanes: {exc}")
        print(json.dumps(data, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
