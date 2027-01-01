#!/usr/bin/env python3
"""Deterministic unit & adversarial false-pass tests for parity_ood_check.py."""
import http.server
import json
import math
import os
import tempfile
import threading
import unittest

import parity_ood_check as poc


def _softmax_logprobs(logits):
    m = max(logits.values())
    z = math.fsum(math.exp(v - m) for v in logits.values())
    lz = m + math.log(z)
    out = sorted(((k, v - lz) for k, v in logits.items()), key=lambda kv: (-kv[1], kv[0]))
    return out


class _MockServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True


class _MockHandler(http.server.BaseHTTPRequestHandler):
    seen_prefixes = set()
    lock = threading.Lock()
    shift = 0.0
    report_cache = True

    def log_message(self, format, *args):
        return

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode("utf-8"))
        prompt = body["messages"][0]["content"]
        max_toks = int(body.get("max_tokens", 4))
        k = int(body.get("top_logprobs", 5))
        lines = prompt.splitlines()
        prefix_key = "\n".join(lines[:-1]) if len(lines) > 1 else ""
        pt = max(8, len(prompt.split()))
        with self.lock:
            hit = prefix_key in self.seen_prefixes and len(prefix_key) > 50
            if len(prefix_key) > 50:
                self.seen_prefixes.add(prefix_key)
        cached = (pt - 8) if hit else 0

        # Properly normalized, sorted distribution from logits
        logits = {"def": 4.0 - self.shift, "class": 1.6, "return": 0.4, "import": -0.5, "for": -1.2, "if": -2.0}
        lps = _softmax_logprobs(logits)[:k]
        top_entries = [{"token": t, "logprob": lp} for t, lp in lps]
        steps = [{"token": lps[0][0], "logprob": lps[0][1], "top_logprobs": top_entries} for _ in range(max_toks)]
        usage = {"prompt_tokens": pt, "completion_tokens": max_toks}
        if self.report_cache:
            usage["prompt_tokens_details"] = {"cached_tokens": cached}
        resp = {
            "id": "mock",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": lps[0][0]}, "logprobs": {"content": steps}}],
            "usage": usage,
        }
        raw = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class TestParityOodCheck(unittest.TestCase):
    def test_coarse_kl_catches_tail_leakage_counterexample(self):
        # Codex counterexample: P=(0.6, 0.3, 0.1_R) vs Q=(0.4, 0.2, 0.4_R)
        ref = [["a", math.log(0.6)], ["b", math.log(0.3)]]
        cand = [["a", math.log(0.4)], ["b", math.log(0.2)]]
        m = poc.coarse_grained_kl(ref, cand, min_k=2)
        expected = 0.9 * math.log(1.5) + 0.1 * math.log(0.25)
        self.assertAlmostEqual(m["kl"], expected, places=6)
        self.assertGreater(m["kl"], 0.22)

    def test_coarse_kl_rejects_impossible_mass_and_nan(self):
        with self.assertRaises(ValueError):
            poc.coarse_grained_kl([["a", -0.1], ["b", -0.1]], [["a", -0.1], ["b", -0.1]], min_k=2)
        with self.assertRaises(ValueError):
            poc.coarse_grained_kl([["a", float("nan")]], [["a", -0.1]], min_k=1)

    def test_concurrent_top5_mismatch_and_l1_fail_closed(self):
        # Same top-1 and identical scores, but ranks 2..5 tokens differ -> MUST FAIL same_topk
        s_a = [{"token": "A", "logprob": -0.2, "top": [["A", -0.2], ["B", -2.5], ["C", -3.5], ["D", -4.5], ["E", -5.5]]}]
        s_b = [{"token": "A", "logprob": -0.2, "top": [["A", -0.2], ["X", -2.5], ["Y", -3.5], ["Z", -4.5], ["W", -5.5]]}]
        c = poc.compare_topk_steps(s_a, s_b, k=5)
        self.assertTrue(c["same_top1"])
        self.assertFalse(c["same_topk"])
        # Fewer than k=5 entries MUST raise ValueError
        with self.assertRaises(ValueError):
            poc.compare_topk_steps([{"token": "A", "logprob": -0.1, "top": [["A", -0.1]]}],
                                   [{"token": "A", "logprob": -0.1, "top": [["A", -0.1]]}], k=5)

    def test_incomplete_ood15_dataset_rejected(self):
        one = {
            "schema": poc.SCHEMA, "suite": "ood15", "thinking": False, "top_logprobs": 5,
            "prompts": [{"id": "code_py_dp", "category": "code", "steps": []}],
        }
        with self.assertRaises(ValueError):
            poc.compare_ood15(one, one)

    def test_catastrophic_6match_9diverge_counterexample_fails(self):
        # Codex P0 counterexample: 6 prompts match 16 steps, 9 diverge at step 0 with disjoint support
        sha = poc.prompt_suite_sha256()
        top_a = [["a1", math.log(0.5)], ["a2", math.log(0.2)], ["a3", math.log(0.1)], ["a4", math.log(0.1)], ["a5", math.log(0.05)]]
        top_b = [["b1", math.log(0.5)], ["b2", math.log(0.2)], ["b3", math.log(0.1)], ["b4", math.log(0.1)], ["b5", math.log(0.05)]]
        step_a = {"token": "a1", "logprob": top_a[0][1], "top": top_a}
        step_b = {"token": "b1", "logprob": top_b[0][1], "top": top_b}
        ref_prompts, cand_prompts = [], []
        for idx, (pid, cat, _) in enumerate(poc.OOD15_PROMPTS):
            ref_prompts.append({"id": pid, "category": cat, "steps": [step_a] * 16})
            cand_prompts.append({"id": pid, "category": cat, "steps": ([step_a] * 16 if idx < 6 else [step_b] * 16)})
        base = {"schema": poc.SCHEMA, "suite": "ood15", "prompt_suite_sha256": sha, "thinking": False, "top_logprobs": 5, "seed": 1, "max_tokens": 16}
        res = poc.compare_ood15({**base, "prompts": ref_prompts}, {**base, "prompts": cand_prompts})
        self.assertFalse(res["passed"])
        self.assertLess(res["step0_top1_agreement"], 0.90)
        self.assertLess(res["mean_aligned_coverage"], 0.70)

    def test_infinite_kl_when_q_residual_is_zero(self):
        # P has residual mass 0.1; Q puts 1.0 on common support (q_res == 0) -> infinite KL
        ref = [["a", math.log(0.5)], ["b", math.log(0.4)]]
        cand = [["a", math.log(0.5)], ["b", math.log(0.5)]]
        m = poc.coarse_grained_kl(ref, cand, min_k=2)
        self.assertEqual(m["infinite_kl"], 1.0)
        self.assertTrue(math.isinf(m["kl"]))

    def test_end_to_end_ood15_and_parity_including_cache_fail_closed(self):
        _MockHandler.seen_prefixes.clear()
        _MockHandler.shift = 0.0
        _MockHandler.report_cache = True
        srv = _MockServer(("127.0.0.1", 0), _MockHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://127.0.0.1:{port}"
            ref = poc.record_ood15(url, "mock-model", max_tokens=4, top_logprobs=5)
            cand_same = poc.record_ood15(url, "mock-model", max_tokens=4, top_logprobs=5)
            cmp_ok = poc.compare_ood15(ref, cand_same)
            self.assertTrue(cmp_ok["passed"], cmp_ok)
            self.assertEqual(cmp_ok["n_prompts"], 15)
            self.assertAlmostEqual(cmp_ok["mean_aligned_kl"], 0.0, places=6)

            # Significant logit shift -> high KL & Top-1 drop -> FAIL
            _MockHandler.shift = 3.0
            cand_bad = poc.record_ood15(url, "mock-model", max_tokens=4, top_logprobs=5)
            cmp_bad = poc.compare_ood15(ref, cand_bad)
            self.assertFalse(cmp_bad["passed"])
            self.assertGreater(cmp_bad["mean_aligned_kl"], 0.03)

            # Parity suite passes when cache telemetry is reported
            _MockHandler.shift = 0.0
            par_ok = poc.run_parity_suite(url, "mock-model", streams=4, tol=0.05)
            self.assertTrue(par_ok["passed"], par_ok)
            self.assertEqual(par_ok["gates"]["C_prefix_cache_isolation"]["status"], "PASS")

            # Missing cache telemetry MUST FAIL closed unless allow_cache_skip=True
            _MockHandler.report_cache = False
            par_fail = poc.run_parity_suite(url, "mock-model", streams=4, tol=0.05, allow_cache_skip=False)
            self.assertFalse(par_fail["passed"])
            self.assertEqual(par_fail["gates"]["C_prefix_cache_isolation"]["status"], "FAIL")

            # CLI roundtrip
            _MockHandler.report_cache = True
            with tempfile.TemporaryDirectory() as td:
                p_ref = os.path.join(td, "ref.json")
                p_cand = os.path.join(td, "cand.json")
                self.assertEqual(poc.main(["ood15-record", "--url", url, "--model", "mock", "--max-tokens", "2", "--top-logprobs", "5", "--out", p_ref]), 0)
                self.assertEqual(poc.main(["ood15-record", "--url", url, "--model", "mock", "--max-tokens", "2", "--top-logprobs", "5", "--out", p_cand]), 0)
                self.assertEqual(poc.main(["ood15-compare", "--ref", p_ref, "--cand", p_cand]), 0)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_token_mode_compare_and_mode_mismatch(self):
        def _mk_token_doc(text_fn):
            return {
                "schema": poc.SCHEMA,
                "suite": "ood15",
                "mode": "token",
                "prompt_suite_sha256": poc.prompt_suite_sha256(),
                "model": "m",
                "seed": 1,
                "max_tokens": 16,
                "top_logprobs": 0,
                "thinking": False,
                "prompts": [
                    {
                        "id": pid,
                        "category": cat,
                        "trace": {
                            "content": text_fn(pid),
                            "reasoning_content": "",
                            "finish_reason": "stop",
                            "completion_tokens": 8,
                            "token_sha256": poc.hashlib.sha256(text_fn(pid).encode()).hexdigest(),
                            "sha_source": "tensorfold_token_sha256",
                            "acceptance_rate": 0.75,
                            "tokens_per_round": 2.5,
                        },
                    }
                    for pid, cat, _ in poc.OOD15_PROMPTS
                ],
            }

        ref = _mk_token_doc(lambda pid: f"alpha beta gamma {pid}")
        same = _mk_token_doc(lambda pid: f"alpha beta gamma {pid}")
        r_ok = poc.compare_ood15(ref, same)
        self.assertTrue(r_ok["passed"])
        self.assertEqual(r_ok["exact_matches"], len(poc.OOD15_PROMPTS))
        self.assertEqual(r_ok["mean_prefix_agreement"], 1.0)

        diverged = _mk_token_doc(lambda pid: f"zeta omega {pid}")
        r_bad = poc.compare_ood15(ref, diverged)
        self.assertFalse(r_bad["passed"])
        self.assertEqual(r_bad["exact_matches"], 0)

        # Mode mismatch must raise ValueError (fail-closed)
        lp_doc = dict(ref)
        lp_doc["mode"] = "logprobs"
        lp_doc["top_logprobs"] = 5
        with self.assertRaises(ValueError):
            poc.compare_ood15(ref, lp_doc)


if __name__ == "__main__":
    unittest.main()
