#!/usr/bin/env python3
"""OOD-15 coarse-grained logprob KL gate + solo-vs-concurrent parity & prefix-cache isolation verifier.

Inspired by WARMIND (https://github.com/jcartu/WARMIND, Joshua Cartu / @jcartu, MIT)
OOD-15 logprob KL & concurrency parity discipline; clean-room implementation for TensorFold's
OpenAI-compatible /v1/chat/completions API (stdlib only).

Subcommands:
  ood15-record  Record reference greedy logprobs (top_logprobs=K) across 15 diverse OOD prompts.
  ood15-compare Compare candidate JSON against reference JSON on shared-prefix aligned positions
                using rigorous coarse-grained KL (common support + residual mass bucket),
                paired 95% Student-t CI, support overlap, aligned-step coverage, and Top-1 / Code Top-1.
  parity        Run 3 live fail-closed gates:
                  Gate A: Repeatability across identical greedy requests (all steps, top-5 + L_inf + L1)
                  Gate B: Solo vs C=N concurrent top-5 token identity + L_inf + L1 drift across all steps
                  Gate C: Prefix-cache hit & cross-prefix isolation with fresh full-UUID nonces (fail-closed)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from served_model import default_model  # type: ignore
except Exception:
    def default_model() -> str:
        return os.environ.get("MODEL", "DeepSeek-V4.1-Flash-1214-DERISKED")

try:
    from cache_usage import prompt_counts  # type: ignore
except Exception:
    def prompt_counts(usage: Dict[str, Any], server: Optional[Dict[str, Any]] = None) -> Tuple[int, Optional[int]]:
        pt = int(usage.get("prompt_tokens", 0))
        details = usage.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens")
        return pt, (int(cached) if isinstance(cached, int) else None)

SCHEMA = 2
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

OOD15_PROMPTS: List[Tuple[str, str, str]] = [
    ("code_py_dp", "code", "Write a Python function `min_edit_distance(a: str, b: str) -> int` using O(min(len(a),len(b))) space. Output code only."),
    ("code_rust_ring", "code", "Implement a lock-free single-producer single-consumer ring buffer skeleton in Rust with `push` and `pop` using `Acquire`/`Release` ordering."),
    ("code_sql_window", "code", "Write a PostgreSQL query using window functions to find the 30-day rolling 95th-percentile order value per customer_id from table orders(id, customer_id, created_at, amount_cents)."),
    ("code_c_bitops", "code", "Write a branchless C function `uint32_t next_pow2(uint32_t x)` that returns the smallest power of 2 >= x (returning 1 for x==0)."),
    ("code_cuda_warp", "code", "Write a CUDA `__device__` warp-level float sum reduction using `__shfl_xor_sync(0xffffffffu, val, offset)` without shared memory."),
    ("code_bash_json", "code", "Write a POSIX sh one-liner using `awk` to compute the mean and max of the 3rd whitespace-separated column of a file, skipping lines starting with '#'."),
    ("math_nt", "math", "Prove whether there exist infinitely many primes congruent to 3 modulo 4. Be concise and rigorous."),
    ("math_prob", "math", "Two fair 6-sided dice are rolled until the sum is either 7 or 11. What is the exact probability that the last roll is 11? Show the exact fraction."),
    ("math_linalg", "math", "Let A be an n x n real symmetric positive definite matrix. Show why A = L L^T has a unique lower-triangular factor L with positive diagonal entries."),
    ("logic_knights", "reasoning", "On an island of knights (always tell truth) and knaves (always lie), A says 'At least one of us is a knave' and B says nothing. Determine what A and B are."),
    ("sys_rdma", "systems", "Explain why RDMA Write with Immediate or a trailing atomic flag write requires memory-ordering care on aarch64 + PCIe/NVLink unified-memory hosts."),
    ("sys_kv_mla", "systems", "Explain the tradeoff between storing compressed MLA KV latents in FP8 (584 B/row) vs 4-bit E2M1 NoPE + BF16 RoPE (384 B/row) for long-context decode."),
    ("prose_history", "prose", "Summarize in one crisp paragraph how movable-type printing changed scientific peer communication in 16th-century Europe."),
    ("prose_extract", "structured", "Extract JSON with keys `company`, `quarter`, `revenue_usd_m`, `yoy_pct` from: 'In Q3 2026, Meridian Robotics posted $412.5M in revenue, up 18.4% year-over-year.' Output JSON only."),
    ("prose_translate", "multilingual", "Translate accurately into formal Japanese and Spanish: 'The latency regression disappeared once page-cache reclamation stopped triggering swap-out.'"),
]

T_CRIT_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    19: 2.093, 24: 2.064, 29: 2.045,
}


def prompt_suite_sha256() -> str:
    h = hashlib.sha256()
    for pid, cat, text in OOD15_PROMPTS:
        h.update(f"{pid}\0{cat}\0{text}\n".encode("utf-8"))
    return h.hexdigest()


def student_t_95(df: int) -> float:
    if df <= 0:
        raise ValueError(f"student_t_95 requires df >= 1, got {df}")
    if df in T_CRIT_95:
        return T_CRIT_95[df]
    # Conservative lookup: pick largest key <= df (which has a >= critical value), or 1.96 for df >= 120
    lower_keys = [k for k in T_CRIT_95 if k <= df]
    if df >= 120:
        return 1.96
    return T_CRIT_95[max(lower_keys)]


def _api_key() -> str:
    key = os.environ.get("API_KEY", "").strip()
    if key:
        return key
    path = os.environ.get("API_KEY_FILE", os.path.expanduser("~/.local/state/dsv41-tensorfold/api-key"))
    try:
        with open(path, "r", encoding="utf-8") as f:
            line = next((x.strip() for x in f if x.strip() and not x.startswith("#")), "")
    except OSError:
        return ""
    return line.split(":", 1)[1].strip() if ":" in line else line


def _default_url() -> str:
    if os.environ.get("API_URL"):
        return os.environ["API_URL"].rstrip("/")
    port = os.environ.get("PORT", "").strip()
    if not port:
        local_sh = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "local.sh")
        try:
            with open(local_sh, "r", encoding="utf-8") as f:
                for line in f:
                    m = re.match(r"^\s*(?:export\s+)?PORT=['\"]?(\d+)['\"]?", line)
                    if m:
                        port = m.group(1)
                        break
        except OSError:
            pass
    return f"http://127.0.0.1:{port or '8888'}"


def _headers() -> Dict[str, str]:
    h = {"Content-Type": "application/json"}
    k = _api_key()
    if k:
        h["Authorization"] = f"Bearer {k}"
    return h


def detect_logprobs_capability(url: str, model: str, timeout: int = 15) -> Optional[bool]:
    """Query /v1/models and return capabilities.logprobs if explicitly reported, else None."""
    try:
        req = urllib.request.Request(f"{url.rstrip('/')}/v1/models", headers=_headers())
        with OPENER.open(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    models = data.get("data")
    if not isinstance(models, list):
        return None
    chosen = None
    for m in models:
        if isinstance(m, dict) and m.get("id") == model:
            chosen = m
            break
    if chosen is None and len(models) == 1 and isinstance(models[0], dict):
        chosen = models[0]
    if not isinstance(chosen, dict):
        return None
    caps = chosen.get("capabilities")
    if isinstance(caps, dict) and isinstance(caps.get("logprobs"), bool):
        return caps["logprobs"]
    return None


def resolve_mode(url: str, model: str, requested_mode: str) -> str:
    if requested_mode in ("logprobs", "token"):
        return requested_mode
    if requested_mode != "auto":
        raise ValueError(f"Unsupported mode: {requested_mode!r}")
    cap = detect_logprobs_capability(url, model)
    return "token" if cap is False else "logprobs"


def chat_greedy(
    url: str,
    model: str,
    prompt: str,
    max_tokens: int = 16,
    seed: int = 12345,
    thinking: bool = False,
    timeout: int = 180,
) -> Dict[str, Any]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=_headers(),
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _word_tokens(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text)


def extract_token_trace(resp: Dict[str, Any]) -> Dict[str, Any]:
    choices = resp.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise ValueError("Response missing choices[0]")
    msg = choices[0].get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    if not isinstance(content, str) or not isinstance(reasoning, str):
        raise ValueError("Response message content/reasoning_content must be strings")
    usage = resp.get("usage") or {}
    comp_toks = usage.get("completion_tokens")
    if type(comp_toks) is not int or comp_toks < 1:
        raise ValueError(f"Expected completion_tokens >= 1, got {comp_toks!r}")
    tf = resp.get("tensorfold") if isinstance(resp.get("tensorfold"), dict) else {}
    spec = resp.get("speculative") if isinstance(resp.get("speculative"), dict) else {}
    tf_sha = tf.get("token_sha256")
    if isinstance(tf_sha, str) and len(tf_sha) == 64:
        sha = tf_sha
        sha_src = "tensorfold_token_sha256"
    else:
        sha = hashlib.sha256(
            json.dumps({"content": content, "reasoning": reasoning}, sort_keys=True).encode("utf-8")
        ).hexdigest()
        sha_src = "text_sha256"
    acc_rate = spec.get("acceptance_rate")
    tpr = spec.get("tokens_per_round")
    return {
        "content": content,
        "reasoning_content": reasoning,
        "finish_reason": choices[0].get("finish_reason"),
        "completion_tokens": comp_toks,
        "token_sha256": sha,
        "sha_source": sha_src,
        "acceptance_rate": float(acc_rate) if isinstance(acc_rate, (int, float)) and not isinstance(acc_rate, bool) else None,
        "tokens_per_round": float(tpr) if isinstance(tpr, (int, float)) and not isinstance(tpr, bool) else None,
    }


def chat_with_logprobs(
    url: str,
    model: str,
    prompt: str,
    max_tokens: int = 16,
    top_logprobs: int = 20,
    seed: int = 12345,
    thinking: bool = False,
    timeout: int = 180,
) -> Dict[str, Any]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": seed,
        "logprobs": True,
        "top_logprobs": top_logprobs,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=_headers(),
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _validate_top_list(raw_top: List[Any], min_k: int = 1) -> List[Tuple[str, float]]:
    """Validate and sort a top-K logprob list descending by logprob."""
    if not isinstance(raw_top, list) or len(raw_top) < min_k:
        raise ValueError(f"Expected at least {min_k} top_logprobs entries, got {len(raw_top) if isinstance(raw_top, list) else type(raw_top).__name__}")
    seen = set()
    parsed: List[Tuple[str, float]] = []
    for item in raw_top:
        if isinstance(item, dict):
            tok = item.get("token")
            lp = item.get("logprob")
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            tok, lp = item[0], item[1]
        else:
            raise ValueError(f"Malformed top_logprobs entry: {item!r}")
        if not isinstance(tok, str) or not isinstance(lp, (int, float)) or isinstance(lp, bool):
            raise ValueError(f"Invalid token/logprob types: {tok!r}, {lp!r}")
        lp_f = float(lp)
        if not math.isfinite(lp_f) or lp_f > 1e-4:
            raise ValueError(f"Invalid logprob value {lp_f!r} for token {tok!r}")
        lp_f = min(0.0, lp_f)
        if tok in seen:
            raise ValueError(f"Duplicate token string {tok!r} in top_logprobs list")
        seen.add(tok)
        parsed.append((tok, lp_f))
    parsed.sort(key=lambda kv: (-kv[1], kv[0]))
    total_mass = math.fsum(math.exp(lp) for _, lp in parsed)
    if total_mass > 1.0 + 2e-3:
        raise ValueError(f"Impossible top-K probability mass {total_mass:.6f} > 1.0")
    return parsed


def extract_token_steps(resp: Dict[str, Any], min_k: int = 1) -> List[Dict[str, Any]]:
    """Extract normalized per-token logprob steps from an OpenAI chat completion response."""
    choices = resp.get("choices") or []
    if not choices:
        raise ValueError("Response missing choices")
    lp_block = choices[0].get("logprobs") or {}
    content = lp_block.get("content")
    if not isinstance(content, list) or not content:
        raise ValueError("Response missing choices[0].logprobs.content (server must return logprobs)")
    steps: List[Dict[str, Any]] = []
    for idx, entry in enumerate(content):
        if "token" not in entry or not isinstance(entry["token"], str):
            raise ValueError(f"Step {idx}: missing explicit generated token")
        tok_lp = entry.get("logprob")
        if not isinstance(tok_lp, (int, float)) or isinstance(tok_lp, bool) or not math.isfinite(float(tok_lp)):
            raise ValueError(f"Step {idx}: invalid generated token logprob {tok_lp!r}")
        raw_top = entry.get("top_logprobs") or []
        top = _validate_top_list(raw_top, min_k=min_k)
        steps.append({
            "token": entry["token"],
            "logprob": min(0.0, float(tok_lp)),
            "top": [[t, lp] for t, lp in top],
        })
    return steps


def coarse_grained_kl(
    ref_top_raw: List[Any],
    cand_top_raw: List[Any],
    min_k: int = 1,
) -> Dict[str, float]:
    """Compute rigorous coarse-grained KL D(P || Q) over common support S + residual bucket R.

    For common tokens S = supp(ref_top) ∩ supp(cand_top):
        P_R = max(0, 1 - sum_{t in S} P_t),  Q_R = max(0, 1 - sum_{t in S} Q_t)
        D_coarse = sum_{t in S} P_t * log(P_t / Q_t) + P_R * log(P_R / Q_R)

    By the data-processing inequality, D_coarse <= D_full(P || Q) whenever P and Q are true
    normalized distributions (a lower bound on full-vocabulary KL; never hides mass leakage into
    the tail unlike renormalized-support KL).
    """
    ref_top = _validate_top_list(ref_top_raw, min_k=min_k)
    cand_top = _validate_top_list(cand_top_raw, min_k=min_k)

    # Normalize only tiny float overshoot (> 1.0 within 2e-3)
    ref_probs = {t: math.exp(lp) for t, lp in ref_top}
    cand_probs = {t: math.exp(lp) for t, lp in cand_top}
    r_tot = math.fsum(ref_probs.values())
    c_tot = math.fsum(cand_probs.values())
    if r_tot > 1.0:
        ref_probs = {t: p / r_tot for t, p in ref_probs.items()}
    if c_tot > 1.0:
        cand_probs = {t: p / c_tot for t, p in cand_probs.items()}

    common = [t for t in ref_probs if t in cand_probs]
    p_common = math.fsum(ref_probs[t] for t in common)
    q_common = math.fsum(cand_probs[t] for t in common)
    p_res = max(0.0, 1.0 - p_common)
    q_res = max(0.0, 1.0 - q_common)

    kl = 0.0
    infinite_kl = False
    for t in common:
        p = ref_probs[t]
        q = cand_probs[t]
        if p > 0.0:
            if q <= 0.0:
                infinite_kl = True
                break
            kl += p * math.log(p / q)
    if not infinite_kl and p_res > 1e-12:
        if q_res <= 1e-15:
            infinite_kl = True
        else:
            kl += p_res * math.log(p_res / q_res)

    if infinite_kl:
        return {
            "kl": float("inf"),
            "infinite_kl": 1.0,
            "support_overlap": len(common) / float(len(ref_probs)),
            "ref_common_mass": p_common,
            "cand_common_mass": q_common,
        }
    if not math.isfinite(kl):
        raise ValueError(f"Non-finite KL computed: {kl}")
    if kl < -1e-7:
        raise ValueError(f"Unexpectedly negative coarse KL ({kl}); check probability normalization")
    kl = max(0.0, kl)
    return {
        "kl": kl,
        "infinite_kl": 0.0,
        "support_overlap": len(common) / float(len(ref_probs)),
        "ref_common_mass": p_common,
        "cand_common_mass": q_common,
    }


def record_ood15(
    url: str,
    model: str,
    max_tokens: int = 16,
    top_logprobs: int = 20,
    seed: int = 12345,
    thinking: bool = False,
    mode: str = "auto",
) -> Dict[str, Any]:
    resolved_mode = resolve_mode(url, model, mode)
    if max_tokens < 1 or (resolved_mode == "logprobs" and top_logprobs < 1):
        raise ValueError("max_tokens and top_logprobs must be >= 1")
    items: List[Dict[str, Any]] = []
    for pid, cat, prompt in OOD15_PROMPTS:
        t0 = time.monotonic()
        if resolved_mode == "logprobs":
            resp = chat_with_logprobs(
                url=url,
                model=model,
                prompt=prompt,
                max_tokens=max_tokens,
                top_logprobs=top_logprobs,
                seed=seed,
                thinking=thinking,
            )
            dt = time.monotonic() - t0
            steps = extract_token_steps(resp, min_k=top_logprobs)
            items.append({
                "id": pid,
                "category": cat,
                "latency_s": round(dt, 3),
                "steps": steps,
            })
        else:
            resp = chat_greedy(
                url=url,
                model=model,
                prompt=prompt,
                max_tokens=max_tokens,
                seed=seed,
                thinking=thinking,
            )
            dt = time.monotonic() - t0
            trace = extract_token_trace(resp)
            items.append({
                "id": pid,
                "category": cat,
                "latency_s": round(dt, 3),
                "trace": trace,
            })
    return {
        "schema": SCHEMA,
        "suite": "ood15",
        "mode": resolved_mode,
        "prompt_suite_sha256": prompt_suite_sha256(),
        "model": model,
        "seed": seed,
        "max_tokens": max_tokens,
        "top_logprobs": top_logprobs if resolved_mode == "logprobs" else 0,
        "thinking": thinking,
        "ts": time.time(),
        "prompts": items,
    }


def _compare_ood15_token_mode(
    ref: Dict[str, Any],
    cand: Dict[str, Any],
    min_prefix: float = 0.85,
    min_code_prefix: float = 0.80,
    min_step0_top1: float = 0.90,
) -> Dict[str, Any]:
    ref_items = {r["id"]: r for r in ref["prompts"]}
    cand_items = {r["id"]: r for r in cand["prompts"]}

    per_prompt: List[Dict[str, Any]] = []
    exact_matches = 0
    first_tok_matches = 0
    prefix_ratios: List[float] = []
    code_prefix_ratios: List[float] = []
    acc_deltas: List[float] = []

    for pid, cat, _ in OOD15_PROMPTS:
        rt = ref_items[pid].get("trace")
        ct = cand_items[pid].get("trace")
        if not isinstance(rt, dict) or not isinstance(ct, dict):
            raise ValueError(f"Prompt {pid}: missing token trace object")
        r_text = (rt.get("reasoning_content") or "") + "\n" + (rt.get("content") or "")
        c_text = (ct.get("reasoning_content") or "") + "\n" + (ct.get("content") or "")
        r_toks = _word_tokens(r_text)
        c_toks = _word_tokens(c_text)
        if not r_toks or not c_toks:
            raise ValueError(f"Prompt {pid}: empty text trace in ref or cand")
        exact = (
            rt.get("token_sha256") == ct.get("token_sha256")
            and rt.get("content") == ct.get("content")
            and rt.get("reasoning_content") == ct.get("reasoning_content")
        )
        if exact:
            exact_matches += 1
        first_ok = r_toks[0] == c_toks[0]
        if first_ok:
            first_tok_matches += 1
        common_prefix = 0
        for a, b in zip(r_toks, c_toks):
            if a == b:
                common_prefix += 1
            else:
                break
        denom = max(len(r_toks), len(c_toks))
        pref_ratio = 1.0 if exact else (common_prefix / float(denom))
        prefix_ratios.append(pref_ratio)
        if cat == "code":
            code_prefix_ratios.append(pref_ratio)
        if isinstance(rt.get("acceptance_rate"), (int, float)) and isinstance(ct.get("acceptance_rate"), (int, float)):
            acc_deltas.append(float(ct["acceptance_rate"]) - float(rt["acceptance_rate"]))
        per_prompt.append({
            "id": pid,
            "category": cat,
            "exact_sha_match": exact,
            "first_token_match": first_ok,
            "prefix_agreement": round(pref_ratio, 4),
            "ref_tokens": rt.get("completion_tokens"),
            "cand_tokens": ct.get("completion_tokens"),
            "ref_sha": (rt.get("token_sha256") or "")[:12],
            "cand_sha": (ct.get("token_sha256") or "")[:12],
        })

    n = len(OOD15_PROMPTS)
    exact_rate = exact_matches / float(n)
    first_rate = first_tok_matches / float(n)
    mean_pref = sum(prefix_ratios) / float(n)
    code_pref = sum(code_prefix_ratios) / float(max(1, len(code_prefix_ratios)))
    mean_acc_delta = (sum(acc_deltas) / float(len(acc_deltas))) if acc_deltas else None
    passed = (
        first_rate >= min_step0_top1
        and mean_pref >= min_prefix
        and code_pref >= min_code_prefix
    )
    return {
        "schema": SCHEMA,
        "suite": "ood15_compare",
        "mode": "token",
        "n_prompts": n,
        "exact_sha_match_rate": round(exact_rate, 4),
        "exact_matches": exact_matches,
        "first_token_match_rate": round(first_rate, 4),
        "mean_prefix_agreement": round(mean_pref, 4),
        "code_prefix_agreement": round(code_pref, 4),
        "mean_acceptance_rate_delta": round(mean_acc_delta, 4) if mean_acc_delta is not None else None,
        "thresholds": {
            "min_prefix": min_prefix,
            "min_code_prefix": min_code_prefix,
            "min_step0_top1": min_step0_top1,
        },
        "passed": passed,
        "per_prompt": per_prompt,
    }


def compare_ood15(
    ref: Dict[str, Any],
    cand: Dict[str, Any],
    max_kl: float = 0.03,
    min_top1: float = 0.90,
    min_code_top1: float = 0.85,
    min_step0_top1: float = 0.90,
    min_coverage: float = 0.70,
    min_overlap: float = 0.50,
) -> Dict[str, Any]:
    if not (math.isfinite(max_kl) and max_kl >= 0.0):
        raise ValueError(f"Invalid max_kl: {max_kl}")
    for val, name in (
        (min_top1, "min_top1"),
        (min_code_top1, "min_code_top1"),
        (min_step0_top1, "min_step0_top1"),
        (min_coverage, "min_coverage"),
        (min_overlap, "min_overlap"),
    ):
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"{name} must be in [0, 1], got {val}")

    expected_sha = prompt_suite_sha256()
    ref_mode = ref.get("mode", "logprobs")
    cand_mode = cand.get("mode", "logprobs")
    if ref_mode not in ("logprobs", "token") or cand_mode not in ("logprobs", "token"):
        raise ValueError(f"Invalid mode: ref={ref_mode!r}, cand={cand_mode!r}")
    if ref_mode != cand_mode:
        raise ValueError(f"mode mismatch: ref={ref_mode!r} vs cand={cand_mode!r}")

    for label, doc in (("reference", ref), ("candidate", cand)):
        if doc.get("schema") != SCHEMA:
            raise ValueError(f"{label} schema must be {SCHEMA}, got {doc.get('schema')!r}")
        if doc.get("suite") != "ood15":
            raise ValueError(f"{label} suite must be 'ood15', got {doc.get('suite')!r}")
        if doc.get("prompt_suite_sha256") != expected_sha:
            raise ValueError(f"{label} prompt_suite_sha256 does not match local OOD-15 suite digest")
        if type(doc.get("thinking")) is not bool:
            raise ValueError(f"{label} missing boolean 'thinking' metadata")
        for ikey in ("seed", "max_tokens", "top_logprobs"):
            if type(doc.get(ikey)) is not int:
                raise ValueError(f"{label} missing integer {ikey!r} metadata")
        if doc["max_tokens"] < 1 or (ref_mode == "logprobs" and doc["top_logprobs"] < 1):
            raise ValueError(f"{label} max_tokens and top_logprobs must be >= 1")
        prompts = doc.get("prompts")
        if not isinstance(prompts, list):
            raise ValueError(f"{label} missing prompts list")
        ids = [r.get("id") for r in prompts]
        expected = {pid for pid, _, _ in OOD15_PROMPTS}
        if len(ids) != len(OOD15_PROMPTS) or set(ids) != expected:
            raise ValueError(
                f"{label} must contain exactly all {len(OOD15_PROMPTS)} unique OOD-15 prompts "
                f"(got {len(ids)} entries, {len(set(ids))} unique)"
            )

    for key in ("thinking", "top_logprobs", "seed", "max_tokens", "prompt_suite_sha256"):
        if ref[key] != cand[key]:
            raise ValueError(f"{key} mismatch: ref={ref[key]!r} vs cand={cand[key]!r}")

    if ref_mode == "token":
        return _compare_ood15_token_mode(
            ref,
            cand,
            min_prefix=min_top1,
            min_code_prefix=min_code_top1,
            min_step0_top1=min_step0_top1,
        )

    ref_items = {r["id"]: r for r in ref["prompts"]}
    cand_items = {r["id"]: r for r in cand["prompts"]}
    min_k = int(ref["top_logprobs"])
    if min_k < 1:
        raise ValueError(f"Invalid top_logprobs: {min_k}")

    per_prompt: List[Dict[str, Any]] = []
    prompt_kls: List[float] = []
    prompt_overlaps: List[float] = []
    prompt_coverages: List[float] = []
    any_infinite_kl = False
    top1_all = 0
    top1_match = 0
    code_all = 0
    code_match = 0
    step0_match = 0

    for pid, cat, _ in OOD15_PROMPTS:
        rs = ref_items[pid]["steps"]
        cs = cand_items[pid]["steps"]
        if not rs or not cs:
            raise ValueError(f"Prompt {pid}: empty steps in ref ({len(rs)}) or cand ({len(cs)})")
        step_kls: List[float] = []
        step_overlaps: List[float] = []
        aligned_tokens = 0
        for idx, (r_st, c_st) in enumerate(zip(rs, cs)):
            m = coarse_grained_kl(r_st["top"], c_st["top"], min_k=min_k)
            if m["infinite_kl"] > 0.0:
                any_infinite_kl = True
            step_kls.append(m["kl"])
            step_overlaps.append(m["support_overlap"])
            r_top1 = _validate_top_list(r_st["top"], min_k=min_k)[0][0]
            c_top1 = _validate_top_list(c_st["top"], min_k=min_k)[0][0]
            aligned_tokens += 1
            top1_all += 1
            if r_top1 == c_top1:
                top1_match += 1
                if idx == 0:
                    step0_match += 1
            if cat == "code":
                code_all += 1
                if r_top1 == c_top1:
                    code_match += 1
            # Stop after the first position where generated tokens diverge (shared-prefix alignment)
            if r_st["token"] != c_st["token"]:
                break
        mean_p = float("inf") if any(not math.isfinite(x) for x in step_kls) else statistics.mean(step_kls)
        max_p = float("inf") if any(not math.isfinite(x) for x in step_kls) else max(step_kls)
        mean_ov = statistics.mean(step_overlaps)
        cov = aligned_tokens / float(len(rs))
        prompt_kls.append(mean_p)
        prompt_overlaps.append(mean_ov)
        prompt_coverages.append(cov)
        per_prompt.append({
            "id": pid,
            "category": cat,
            "aligned_steps": aligned_tokens,
            "ref_steps": len(rs),
            "aligned_coverage": round(cov, 4),
            "mean_coarse_kl": round(mean_p, 6) if math.isfinite(mean_p) else None,
            "max_coarse_kl": round(max_p, 6) if math.isfinite(max_p) else None,
            "infinite_kl": not math.isfinite(mean_p),
            "mean_support_overlap": round(mean_ov, 4),
        })

    n = len(prompt_kls)
    top1_rate = top1_match / float(top1_all)
    code_top1_rate = code_match / float(code_all)
    step0_rate = step0_match / float(n)
    mean_overlap = statistics.mean(prompt_overlaps)
    mean_cov = statistics.mean(prompt_coverages)

    if any_infinite_kl:
        mean_kl_out: Optional[float] = None
        mean_kl_exact: Optional[float] = None
        ci95_out: Optional[List[float]] = None
        kl_ok = False
    else:
        mean_kl = statistics.mean(prompt_kls)
        sd_kl = statistics.stdev(prompt_kls)
        half_ci = student_t_95(n - 1) * (sd_kl / math.sqrt(n))
        mean_kl_out = round(mean_kl, 6)
        mean_kl_exact = mean_kl
        ci95_out = [round(mean_kl - half_ci, 6), round(mean_kl + half_ci, 6)]
        kl_ok = mean_kl <= max_kl

    # Gate strictly on UNROUNDED values, including step-0 agreement, aligned coverage & support overlap
    passed = (
        kl_ok
        and (top1_rate >= min_top1)
        and (code_top1_rate >= min_code_top1)
        and (step0_rate >= min_step0_top1)
        and (mean_cov >= min_coverage)
        and (mean_overlap >= min_overlap)
    )
    return {
        "schema": SCHEMA,
        "metric": "coarse_grained_kl_lower_bound_shared_prefix",
        "n_prompts": n,
        "infinite_kl": any_infinite_kl,
        "mean_aligned_kl": mean_kl_out,
        "mean_aligned_kl_exact": mean_kl_exact,
        "ci95_aligned_kl": ci95_out,
        "mean_support_overlap": round(mean_overlap, 4),
        "mean_aligned_coverage": round(mean_cov, 4),
        "top1_agreement": round(top1_rate, 4),
        "code_top1_agreement": round(code_top1_rate, 4),
        "step0_top1_agreement": round(step0_rate, 4),
        "aligned_steps_total": top1_all,
        "thresholds": {
            "max_kl": max_kl,
            "min_top1": min_top1,
            "min_code_top1": min_code_top1,
            "min_step0_top1": min_step0_top1,
            "min_coverage": min_coverage,
            "min_overlap": min_overlap,
        },
        "passed": passed,
        "per_prompt": per_prompt,
    }


def compare_topk_steps(
    steps_a: List[Dict[str, Any]],
    steps_b: List[Dict[str, Any]],
    k: int = 5,
) -> Dict[str, Any]:
    """Compare all shared-prefix steps on exact top-K token identity, L_inf, and L1 logprob drift."""
    if k <= 0:
        raise ValueError(f"k must be >= 1, got {k}")
    if not steps_a or not steps_b:
        raise ValueError("Empty step sequences cannot be compared")
    same_len = len(steps_a) == len(steps_b)
    same_tokens_seq = [s["token"] for s in steps_a] == [s["token"] for s in steps_b]
    same_top1_all = True
    same_top5_all = True
    worst_max_d = 0.0
    worst_l1 = 0.0
    checked = 0

    for sa, sb in zip(steps_a, steps_b):
        ta = _validate_top_list(sa["top"], min_k=k)[:k]
        tb = _validate_top_list(sb["top"], min_k=k)[:k]
        toks_a = [t for t, _ in ta]
        toks_b = [t for t, _ in tb]
        if toks_a[0] != toks_b[0]:
            same_top1_all = False
        if toks_a != toks_b:
            same_top5_all = False
        # Pairwise diff over aligned ranks when tokens match; otherwise compare by union/aligned rank
        diffs = [abs(pa - pb) for (_, pa), (_, pb) in zip(ta, tb)]
        step_max = max(diffs)
        step_l1 = math.fsum(diffs)
        worst_max_d = max(worst_max_d, step_max)
        worst_l1 = max(worst_l1, step_l1)
        checked += 1
        if sa["token"] != sb["token"]:
            break

    return {
        "steps_checked": checked,
        "same_length": same_len,
        "same_generated_tokens": same_tokens_seq,
        "same_top1": same_top1_all,
        "same_topk": same_top5_all,
        "max_abs_delta": worst_max_d,
        "l1_delta": worst_l1,
    }


def run_parity_suite(
    url: str,
    model: str,
    streams: int = 4,
    tol: float = 0.05,
    l1_tol: float = 0.20,
    seed: int = 7777,
    allow_cache_skip: bool = False,
    mode: str = "auto",
) -> Dict[str, Any]:
    if streams < 2:
        raise ValueError(f"Concurrency parity requires streams >= 2, got {streams}")
    if not (math.isfinite(tol) and tol >= 0.0 and math.isfinite(l1_tol) and l1_tol >= 0.0):
        raise ValueError("Tolerances must be finite and >= 0")

    resolved_mode = resolve_mode(url, model, mode)
    gates: Dict[str, Any] = {}

    def _call(prompt: str, max_tokens: int, call_seed: int) -> Dict[str, Any]:
        if resolved_mode == "logprobs":
            return chat_with_logprobs(url, model, prompt, max_tokens=max_tokens, top_logprobs=5, seed=call_seed)
        return chat_greedy(url, model, prompt, max_tokens=max_tokens, seed=call_seed)

    # Gate A: Repeatability
    p_a = f"[nonce:{uuid.uuid4().hex}] Write the first 10 Fibonacci numbers separated by commas."
    r_a1 = _call(p_a, max_tokens=16 if resolved_mode == "token" else 8, call_seed=seed)
    r_a2 = _call(p_a, max_tokens=16 if resolved_mode == "token" else 8, call_seed=seed)
    if resolved_mode == "logprobs":
        cmp_a = compare_topk_steps(extract_token_steps(r_a1, min_k=5), extract_token_steps(r_a2, min_k=5), k=5)
        ok_a = (
            cmp_a["same_length"]
            and cmp_a["same_generated_tokens"]
            and cmp_a["same_topk"]
            and cmp_a["max_abs_delta"] <= tol
            and cmp_a["l1_delta"] <= l1_tol
        )
        gates["A_repeatability"] = {
            "status": "PASS" if ok_a else "FAIL",
            **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in cmp_a.items()},
        }
    else:
        ta1 = extract_token_trace(r_a1)
        ta2 = extract_token_trace(r_a2)
        ok_a = (
            ta1["token_sha256"] == ta2["token_sha256"]
            and ta1["content"] == ta2["content"]
            and ta1["reasoning_content"] == ta2["reasoning_content"]
            and ta1["completion_tokens"] == ta2["completion_tokens"]
        )
        gates["A_repeatability"] = {
            "status": "PASS" if ok_a else "FAIL",
            "mode": "token",
            "same_token_sha256": ta1["token_sha256"] == ta2["token_sha256"],
            "sha_source": ta1["sha_source"],
            "completion_tokens": ta1["completion_tokens"],
            "sha1": ta1["token_sha256"][:12],
            "sha2": ta2["token_sha256"][:12],
        }

    # Gate B: Solo vs Concurrent C=streams (distinct fresh-nonce prompts)
    base_prompts = [
        f"[nonce:{uuid.uuid4().hex}] Explain quicksort partitioning in one sentence.",
        f"[nonce:{uuid.uuid4().hex}] List the 4 HTTP idempotent methods.",
        f"[nonce:{uuid.uuid4().hex}] Compute 37 * 41 step by step.",
        f"[nonce:{uuid.uuid4().hex}] Define virtual memory page fault concisely.",
        f"[nonce:{uuid.uuid4().hex}] State Bayes theorem in symbols.",
        f"[nonce:{uuid.uuid4().hex}] Summarize TCP three-way handshake.",
    ]
    prompts_b = [base_prompts[i % len(base_prompts)] + f" [lane:{i}]" for i in range(streams)]
    b_max_tokens = 24 if resolved_mode == "token" else 8
    solo_raw = [_call(p, max_tokens=b_max_tokens, call_seed=seed + i) for i, p in enumerate(prompts_b)]

    barrier = threading.Barrier(streams, timeout=60.0)
    conc_res: List[Optional[Dict[str, Any]]] = [None] * streams
    conc_times: List[Tuple[float, float]] = [(0.0, 0.0)] * streams

    def _run_one(idx: int) -> None:
        barrier.wait()
        t0 = time.monotonic()
        res = _call(prompts_b[idx], max_tokens=b_max_tokens, call_seed=seed + idx)
        t1 = time.monotonic()
        conc_res[idx] = res
        conc_times[idx] = (t0, t1)

    with concurrent.futures.ThreadPoolExecutor(max_workers=streams) as ex:
        list(ex.map(_run_one, range(streams)))

    # Verify client-side wall-clock overlap (earliest end > latest start)
    overlapped = min(t1 for _, t1 in conc_times) > max(t0 for t0, _ in conc_times)
    if resolved_mode == "logprobs":
        solo_steps = [extract_token_steps(r, min_k=5) for r in solo_raw]
        b_max_d = 0.0
        b_max_l1 = 0.0
        b_same_top1 = True
        b_same_top5 = True
        b_same_seq = True
        for i in range(streams):
            assert conc_res[i] is not None
            cs = extract_token_steps(conc_res[i], min_k=5)
            cmp_b = compare_topk_steps(solo_steps[i], cs, k=5)
            b_max_d = max(b_max_d, cmp_b["max_abs_delta"])
            b_max_l1 = max(b_max_l1, cmp_b["l1_delta"])
            b_same_top1 = b_same_top1 and cmp_b["same_top1"]
            b_same_top5 = b_same_top5 and cmp_b["same_topk"]
            b_same_seq = b_same_seq and cmp_b["same_length"] and cmp_b["same_generated_tokens"]

        ok_b = overlapped and b_same_seq and b_same_top5 and (b_max_d <= tol) and (b_max_l1 <= l1_tol)
        gates["B_solo_vs_concurrent"] = {
            "status": "PASS" if ok_b else "FAIL",
            "streams": streams,
            "client_window_overlapped": overlapped,
            "same_generated_tokens": b_same_seq,
            "same_top1": b_same_top1,
            "same_top5": b_same_top5,
            "max_abs_delta": round(b_max_d, 6),
            "max_l1_delta": round(b_max_l1, 6),
            "max_abs_tol": tol,
            "l1_tol": l1_tol,
        }
    else:
        lane_matches = 0
        lane_details = []
        for i in range(streams):
            assert conc_res[i] is not None
            ts = extract_token_trace(solo_raw[i])
            tc = extract_token_trace(conc_res[i])
            eq = (
                ts["token_sha256"] == tc["token_sha256"]
                and ts["content"] == tc["content"]
                and ts["reasoning_content"] == tc["reasoning_content"]
                and ts["completion_tokens"] == tc["completion_tokens"]
            )
            if eq:
                lane_matches += 1
            lane_details.append({
                "lane": i,
                "exact_match": eq,
                "solo_sha": ts["token_sha256"][:12],
                "conc_sha": tc["token_sha256"][:12],
                "tokens": ts["completion_tokens"],
            })
        ok_b = overlapped and (lane_matches == streams)
        gates["B_solo_vs_concurrent"] = {
            "status": "PASS" if ok_b else "FAIL",
            "mode": "token",
            "streams": streams,
            "client_window_overlapped": overlapped,
            "exact_lane_matches": f"{lane_matches}/{streams}",
            "lanes": lane_details,
        }

    # Gate C: Prefix-cache hit & cross-prefix isolation with fresh full-UUID nonces
    long_body = (" ".join([f"segment_{i}_alpha_beta_gamma_delta" for i in range(280)]))
    nonce1 = uuid.uuid4().hex
    nonce2 = uuid.uuid4().hex
    prefix_1 = f"[isolation_nonce:{nonce1}]\n{long_body}\n"
    prefix_2 = f"[isolation_nonce:{nonce2}]\n{long_body}\n"

    r_cold = _call(prefix_1 + "Question: Reply with the single word: alpha", max_tokens=4, call_seed=seed)
    r_warm = _call(prefix_1 + "Question: Reply with the single word: beta", max_tokens=4, call_seed=seed)
    r_iso = _call(prefix_2 + "Question: Reply with the single word: beta", max_tokens=4, call_seed=seed)

    pt_cold, c_cold = prompt_counts(r_cold.get("usage") or {}, r_cold.get("tensorfold"))
    pt_warm, c_warm = prompt_counts(r_warm.get("usage") or {}, r_warm.get("tensorfold"))
    pt_iso, c_iso = prompt_counts(r_iso.get("usage") or {}, r_iso.get("tensorfold"))

    if c_cold is None or c_warm is None or c_iso is None:
        gates["C_prefix_cache_isolation"] = {
            "status": "SKIP" if allow_cache_skip else "FAIL",
            "reason": "server did not report cached_tokens in usage",
            "allow_cache_skip": allow_cache_skip,
        }
    else:
        # Template prefix allowance (system/chat header before user nonce) <= 64 tokens;
        # warm must achieve a real block hit (>= +128 tokens over cold) and disjoint nonce must NOT hit body.
        template_allow = 64
        min_warm_gain = min(256, max(128, pt_warm // 4))
        bounds_ok = (
            (0 <= c_cold <= pt_cold)
            and (0 <= c_warm <= pt_warm)
            and (0 <= c_iso <= pt_iso)
        )
        ok_c = (
            bounds_ok
            and (c_cold <= template_allow)
            and (c_iso <= template_allow)
            and (c_warm >= c_cold + min_warm_gain)
        )
        gates["C_prefix_cache_isolation"] = {
            "status": "PASS" if ok_c else "FAIL",
            "prompt_tokens_warm": pt_warm,
            "cold_cached_tokens": c_cold,
            "warm_cached_tokens": c_warm,
            "disjoint_cached_tokens": c_iso,
            "template_allowance": template_allow,
            "min_warm_gain": min_warm_gain,
        }

    passed = all(
        g["status"] == "PASS" or (allow_cache_skip and g["status"] == "SKIP")
        for g in gates.values()
    )
    return {
        "schema": SCHEMA,
        "suite": "parity",
        "mode": resolved_mode,
        "model": model,
        "passed": passed,
        "gates": gates,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="OOD-15 coarse-grained KL & concurrency/cache parity verifier")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_rec = sub.add_parser("ood15-record", help="Record OOD-15 greedy logprobs or token traces to JSON")
    p_rec.add_argument("--url", default=_default_url())
    p_rec.add_argument("--model", default=default_model())
    p_rec.add_argument("--max-tokens", type=int, default=16)
    p_rec.add_argument("--top-logprobs", type=int, default=20)
    p_rec.add_argument("--seed", type=int, default=12345)
    p_rec.add_argument("--thinking", action="store_true")
    p_rec.add_argument("--mode", choices=["auto", "logprobs", "token"], default="auto")
    p_rec.add_argument("--out", required=True)

    p_cmp = sub.add_parser("ood15-compare", help="Compare candidate OOD-15 JSON against reference JSON")
    p_cmp.add_argument("--ref", required=True)
    p_cmp.add_argument("--cand", required=True)
    p_cmp.add_argument("--max-kl", type=float, default=0.03)
    p_cmp.add_argument("--min-top1", type=float, default=0.90)
    p_cmp.add_argument("--min-code-top1", type=float, default=0.85)
    p_cmp.add_argument("--out", default=None)

    p_par = sub.add_parser("parity", help="Run solo-vs-concurrent parity & prefix-cache isolation gates")
    p_par.add_argument("--url", default=_default_url())
    p_par.add_argument("--model", default=default_model())
    p_par.add_argument("--streams", type=int, default=4)
    p_par.add_argument("--tol", type=float, default=0.05)
    p_par.add_argument("--l1-tol", type=float, default=0.20)
    p_par.add_argument("--seed", type=int, default=7777)
    p_par.add_argument("--mode", choices=["auto", "logprobs", "token"], default="auto")
    p_par.add_argument("--allow-cache-skip", action="store_true")
    p_par.add_argument("--out", default=None)

    args = ap.parse_args(argv)

    if args.cmd == "ood15-record":
        doc = record_ood15(
            url=args.url,
            model=args.model,
            max_tokens=args.max_tokens,
            top_logprobs=args.top_logprobs,
            seed=args.seed,
            thinking=args.thinking,
            mode=args.mode,
        )
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2, allow_nan=False)
        print(f"Recorded {len(doc['prompts'])} OOD-15 prompts (mode={doc['mode']}) -> {args.out}")
        return 0

    if args.cmd == "ood15-compare":
        with open(args.ref, "r", encoding="utf-8") as f:
            ref = json.load(f)
        with open(args.cand, "r", encoding="utf-8") as f:
            cand = json.load(f)
        res = compare_ood15(
            ref,
            cand,
            max_kl=args.max_kl,
            min_top1=args.min_top1,
            min_code_top1=args.min_code_top1,
        )
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2, allow_nan=False)
        if res.get("mode") == "token":
            acc_str = f" acc_delta={res['mean_acceptance_rate_delta']:+.4f}" if res["mean_acceptance_rate_delta"] is not None else ""
            print(
                f"OOD-15 [token mode] ({res['n_prompts']} prompts): "
                f"exact_sha={res['exact_matches']}/{res['n_prompts']} ({res['exact_sha_match_rate']*100:.1f}%) "
                f"first_tok={res['first_token_match_rate']*100:.1f}% "
                f"prefix={res['mean_prefix_agreement']*100:.1f}% "
                f"code_prefix={res['code_prefix_agreement']*100:.1f}%{acc_str} "
                f"-> {'PASS' if res['passed'] else 'FAIL'}"
            )
        else:
            kl_str = f"{res['mean_aligned_kl']:.6f}" if res["mean_aligned_kl"] is not None else "inf"
            print(
                f"OOD-15 ({res['n_prompts']} prompts, {res['aligned_steps_total']} aligned steps, "
                f"cov={res['mean_aligned_coverage']*100:.1f}%, overlap={res['mean_support_overlap']*100:.1f}%): "
                f"coarse_KL={kl_str} 95%CI={res['ci95_aligned_kl']} "
                f"Top1={res['top1_agreement']*100:.1f}% CodeTop1={res['code_top1_agreement']*100:.1f}% "
                f"Step0={res['step0_top1_agreement']*100:.1f}% "
                f"-> {'PASS' if res['passed'] else 'FAIL'}"
            )
        return 0 if res["passed"] else 1

    if args.cmd == "parity":
        res = run_parity_suite(
            url=args.url,
            model=args.model,
            streams=args.streams,
            tol=args.tol,
            l1_tol=args.l1_tol,
            seed=args.seed,
            allow_cache_skip=args.allow_cache_skip,
            mode=args.mode,
        )
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2, allow_nan=False)
        for name, g in res["gates"].items():
            print(f"  {name}: {g['status']} {json.dumps({k: v for k, v in g.items() if k != 'status'})}")
        print(f"Parity Suite (mode={res['mode']}) -> {'PASS' if res['passed'] else 'FAIL'}")
        return 0 if res["passed"] else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
