#!/usr/bin/env python3
"""Offline regression tests for One-DGX-Spark TP=1 recipe scripts (config.sh, start.sh, memguard.sh)."""
import os
import stat
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_bash(script: str, env: dict | None = None, timeout: float = 20.0) -> subprocess.CompletedProcess:
    full_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
        "LC_ALL": "C",
    }
    if env:
        full_env.update(env)
    return subprocess.run(
        ["bash", "-euo", "pipefail", "-c", script],
        cwd=str(ROOT),
        env=full_env,
        text=True,
        capture_output=True,
        timeout=timeout,
    )


class ConfigTests(unittest.TestCase):
    def engine_env(self, extra_env: dict | None = None) -> dict[str, str]:
        script = (
            "source ./scripts/config.sh\n"
            "dsv41_engine_env E\n"
            "printf '%s\\n' \"${E[@]}\"\n"
        )
        res = run_bash(script, env=extra_env)
        self.assertEqual(res.returncode, 0, res.stderr)
        out: dict[str, str] = {}
        for line in res.stdout.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                out[k] = v
        return out

    def test_tp1_defaults_and_zero_rebuild_memory_reclaim(self):
        env = self.engine_env({"TP": "1"})
        # Zero-rebuild memory reclaim defaults
        self.assertEqual(env.get("MALLOC_ARENA_MAX"), "2")
        self.assertEqual(env.get("MALLOC_MMAP_THRESHOLD_"), "131072")
        self.assertEqual(env.get("MALLOC_TRIM_THRESHOLD_"), "131072")
        self.assertEqual(env.get("TF_DSV41_STREAM_LAZY"), "1")
        # Core TP=1 R1-R6 defaults preserved
        self.assertEqual(env.get("TF_TP_WORLD"), "1")
        self.assertEqual(env.get("TF_DSV41_CONTEXT"), "1048576")
        self.assertEqual(env.get("TF_DSV41_POOL_TOKENS"), "1048576")
        self.assertEqual(env.get("TF_DSV41_PREFILL_ROWS"), "2048")
        self.assertEqual(env.get("TF_DSV41_GRAPHS_MAX"), "24")
        self.assertEqual(env.get("TF_DSV41_DRAFT_GRAPHS_MAX"), "16")
        self.assertEqual(env.get("TF_DSV41_ENGRAM_CACHE"), "262144")
        self.assertEqual(env.get("TF_DSV41_RG_TC"), "1")
        self.assertEqual(env.get("TF_DSV41_DENSE_W4"), "15")
        self.assertEqual(env.get("TF_DSV41_X3LD_EPI_PD"), "4")
        self.assertEqual(env.get("TF_DSV41_X3LD_EPI_SK"), "1")
        self.assertEqual(env.get("TF_DSV41_PAGED_ROPE"), "1")
        self.assertEqual(env.get("TF_DSV41_PAGED_ROPE_MIB"), "64")
        self.assertEqual(env.get("TF_DSV41_STREAM_BUDGET_MIB"), "64")
        self.assertEqual(env.get("TF_DSV41_ARENA"), "pack")
        self.assertEqual(env.get("TF_DSV41_EX_STACKS"), "1")
        self.assertEqual(env.get("TF_DSV41_PREPARED_WRITE"), "1")
        self.assertNotIn("TF_DSV41_PREPARED_ONLY", env)
        self.assertEqual(env.get("TF_DSV41_PREFILL_OWE_ALONE"), "0")
        self.assertEqual(env.get("TENSORFOLD_TOOL_GRAMMAR"), "0")
        self.assertEqual(env.get("TENSORFOLD_TOOL_NONE_GRAMMAR"), "0")
        self.assertEqual(env.get("TENSORFOLD_TOOL_NAME_ALIAS"), "0")
        self.assertNotIn("TF_DSV41_KV_FP4", env)
        self.assertNotIn("TF_DSV41_PF_IX", env)
        self.assertNotIn("TF_DSV41_PF_TOPP", env)

    def test_ported_knobs_wiring(self):
        env = self.engine_env({
            "TP": "1",
            "ENGINE_MALLOC_TUNING": "0",
            "STREAM_LAZY": "0",
            "SESSION_DISK": "0",
            "SESSION_ASYNC": "0",
            "PREFILL_OLDEST_PCT": "25",
            "PREPARED_ONLY": "1",
            "PREPARED_KEY": "a" * 64,
            "PREPARED_READERS": "4",
            "ENGRAM_ASYNC": "1",
            "ENGRAM_IO_LANES": "2",
            "ENGRAM_IO_DEPTH": "1024",
            "ENGRAM_TRACE": "1",
            "TOOL_GRAMMAR": "1",
            "TOOL_NONE_GRAMMAR": "1",
            "TOOL_NAME_ALIAS": "1",
            "KV_FP4": "1",
            "PREFILL_FAST": "2",
            "CED_FOLD": "1",
            "DS_COMPACT_ADAPT": "1",
            "Q_DECAY": "1",
            "DRAFT_TEMP_FLOOR": "0.70",
            "DRAFT_TEMP_SCALE_TOPK": "1.0",
            "COPY_MAX_ROWS": "64",
            "COPY_R32": "1",
            "L39_PRUNE": "1",
            "DRAFT_TOPK": "1",
            "STOP_MODEL": "/assets/stop_model.json",
            "DEPTH_PROBE_PCT": "10",
        })
        self.assertNotIn("MALLOC_ARENA_MAX", env)
        self.assertNotIn("TF_DSV41_STREAM_LAZY", env)
        self.assertNotIn("TF_DSV41_SESSION_DISK", env)
        self.assertEqual(env.get("TF_DSV41_SESSION_ASYNC"), "0")
        self.assertEqual(env.get("TF_DSV41_PREFILL_OLDEST_PCT"), "25")
        self.assertEqual(env.get("TF_DSV41_PREPARED_ONLY"), "1")
        self.assertNotIn("TF_DSV41_PREPARED_WRITE", env)
        self.assertEqual(env.get("TF_DSV41_PREPARED_KEY"), "a" * 64)
        self.assertEqual(env.get("TF_DSV41_PREPARED_READERS"), "4")
        self.assertEqual(env.get("TF_DSV41_ENGRAM_ASYNC"), "1")
        self.assertEqual(env.get("TF_DSV41_ENGRAM_IO_LANES"), "2")
        self.assertEqual(env.get("TF_DSV41_ENGRAM_IO_DEPTH"), "1024")
        self.assertEqual(env.get("TF_DSV41_ENGRAM_TRACE"), "1")
        self.assertEqual(env.get("TENSORFOLD_TOOL_GRAMMAR"), "1")
        self.assertEqual(env.get("TENSORFOLD_TOOL_NONE_GRAMMAR"), "1")
        self.assertEqual(env.get("TENSORFOLD_TOOL_NAME_ALIAS"), "1")
        self.assertEqual(env.get("TF_DSV41_KV_FP4"), "1")
        self.assertEqual(env.get("TF_DSV41_PF_IX"), "1")
        self.assertEqual(env.get("TF_DSV41_PF_TOPP"), "0.85")
        self.assertEqual(env.get("TF_DSV41_CED_FOLD"), "1")
        self.assertEqual(env.get("TF_DSV41_DS_COMPACT_ADAPT"), "1")
        self.assertEqual(env.get("TF_DSV41_Q_DECAY"), "1")
        self.assertEqual(env.get("TF_DSV41_DRAFT_TEMP_FLOOR"), "0.70")
        self.assertEqual(env.get("TF_DSV41_DRAFT_TEMP_SCALE_TOPK"), "1.0")
        self.assertEqual(env.get("TF_DSV41_COPY_MAX_ROWS"), "64")
        self.assertEqual(env.get("TF_DSV41_COPY_R32"), "1")
        self.assertEqual(env.get("TF_DSV41_L39_PRUNE"), "1")
        self.assertEqual(env.get("TF_DSV41_DRAFT_TOPK"), "1")
        self.assertEqual(env.get("TF_DSV41_STOP_MODEL"), "/assets/stop_model.json")
        self.assertEqual(env.get("TF_DSV41_DEPTH_PROBE_PCT"), "10")

    def test_prefill_fast_level_1_is_bit_exact(self):
        env = self.engine_env({"TP": "1", "PREFILL_FAST": "1"})
        self.assertEqual(env.get("TF_DSV41_PF_IX"), "1")
        self.assertNotIn("TF_DSV41_PF_TOPP", env)

    def test_kv_pool_estimator_fp8_and_fp4(self):
        res_fp8 = run_bash(
            "source ./scripts/config.sh; echo \"$(kv_bytes_per_token) $(kv_pool_gib)\"",
            env={"TP": "1", "POOL_TOKENS": "1048576"},
        )
        self.assertEqual(res_fp8.returncode, 0, res_fp8.stderr)
        self.assertEqual(res_fp8.stdout.strip(), "1790 1.75")

        res_fp4 = run_bash(
            "source ./scripts/config.sh; echo \"$(kv_bytes_per_token) $(kv_pool_gib)\"",
            env={"TP": "1", "POOL_TOKENS": "1048576", "KV_FP4": "1"},
        )
        self.assertEqual(res_fp4.returncode, 0, res_fp4.stderr)
        self.assertEqual(res_fp4.stdout.strip(), "1290 1.26")

        res_split = run_bash(
            "source ./scripts/config.sh; kv_bytes_per_token",
            env={"TP": "1", "KV_SPLIT": "1", "KV_FP4": "1"},
        )
        self.assertEqual(res_split.returncode, 0, res_split.stderr)
        self.assertEqual(res_split.stdout.strip(), "645")


class StartDryRunTests(unittest.TestCase):
    def test_dry_run_default_and_cli_flags(self):
        res = run_bash(
            "./start.sh",
            env={
                "DRY_RUN": "1",
                "TEMPERATURE": "0.6",
                "TOP_P": "0.95",
                "TOP_K": "20",
                "MIN_P": "0.05",
                "THINKING_BUDGET_LOW": "1024",
                "THINKING_BUDGET_MEDIUM": "4096",
                "SESSION_DISK": "0",
                "TOOL_NONE_GRAMMAR": "1",
                "TOOL_NAME_ALIAS": "1",
            },
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("--temperature 0.6", res.stdout)
        self.assertIn("--top-p 0.95", res.stdout)
        self.assertIn("--top-k 20", res.stdout)
        self.assertIn("--min-p 0.05", res.stdout)
        self.assertIn("--thinking-budget-low 1024", res.stdout)
        self.assertIn("--thinking-budget-medium 4096", res.stdout)
        self.assertIn("TENSORFOLD_TOOL_NONE_GRAMMAR=1", res.stdout)
        self.assertIn("TENSORFOLD_TOOL_NAME_ALIAS=1", res.stdout)
        self.assertNotIn(":/sessions", res.stdout)
        self.assertIn("MALLOC_ARENA_MAX=2", res.stdout)
        self.assertIn("TF_DSV41_STREAM_LAZY=1", res.stdout)

    def test_invalid_knobs_fail_fast(self):
        for bad_env, msg in [
            ({"DROP_CACHES": "bogus"}, "DROP_CACHES"),
            ({"SESSION_DISK": "2"}, "SESSION_DISK"),
            ({"KV_FP4": "2"}, "KV_FP4"),
            ({"TOP_P": "0"}, "TOP_P"),
            ({"TEMPERATURE": "-1"}, "TEMPERATURE"),
            ({"PREFILL_FAST": "3"}, "PREFILL_FAST"),
            ({"PREFILL_FAST": "1", "STREAM_RB": "1"}, "STREAM_RB=2"),
            ({"COPY_MAX_ROWS": "24"}, "COPY_MAX_ROWS"),
            ({"ENGRAM_IO_LANES": "9"}, "ENGRAM_IO_LANES"),
            ({"ENGRAM_IO_DEPTH": "500"}, "ENGRAM_IO_DEPTH"),
            ({"PREPARED_READERS": "3"}, "PREPARED_READERS"),
            ({"PREPARED_KEY": "not-hex"}, "PREPARED_KEY"),
            ({"TOOL_NAME_ALIAS": "2"}, "TOOL_NAME_ALIAS"),
            ({"TOOL_NONE_GRAMMAR": "2"}, "TOOL_NONE_GRAMMAR"),
            ({"THINKING_BUDGET_LOW": "-5"}, "THINKING_BUDGET_LOW"),
        ]:
            with self.subTest(bad_env=bad_env):
                res = run_bash("./start.sh", env={"DRY_RUN": "1", **bad_env})
                self.assertNotEqual(res.returncode, 0)
                self.assertIn(msg, res.stderr)

    def test_gb10_sysctl_and_postload_headroom_warnings(self):
        # Extract the two pure helper functions from start.sh and verify warn thresholds
        script = (
            "warn() { printf 'WARN: %s\\n' \"$*\" >&2; }\n"
            "eval \"$(awk '/^gb10_warn_sysctl_hygiene\\(\\) \\{/,/^\\}/' ./start.sh)\"\n"
            "eval \"$(awk '/^gb10_warn_postload_headroom\\(\\) \\{/,/^\\}/' ./start.sh)\"\n"
            "gb10_warn_sysctl_hygiene 1 0\n"
            "gb10_warn_postload_headroom 5.4\n"
        )
        clean = run_bash(script)
        self.assertEqual(clean.returncode, 0, clean.stderr)
        self.assertEqual(clean.stderr.strip(), "")

        script_warn = (
            "warn() { printf 'WARN: %s\\n' \"$*\" >&2; }\n"
            "eval \"$(awk '/^gb10_warn_sysctl_hygiene\\(\\) \\{/,/^\\}/' ./start.sh)\"\n"
            "eval \"$(awk '/^gb10_warn_postload_headroom\\(\\) \\{/,/^\\}/' ./start.sh)\"\n"
            "gb10_warn_sysctl_hygiene 60 20\n"
            "gb10_warn_postload_headroom 4.4\n"
        )
        warned = run_bash(script_warn)
        self.assertEqual(warned.returncode, 0)
        self.assertIn("vm.swappiness=60", warned.stderr)
        self.assertIn("vm.compaction_proactiveness=20", warned.stderr)
        self.assertIn("MemAvailable=4.4 GiB", warned.stderr)
        self.assertIn("KV_FP4=1", warned.stderr)
        self.assertIn("POOL_TOKENS=524288", warned.stderr)


class MemguardTests(unittest.TestCase):
    def test_hard_trigger_logs_meminfo_and_retries_failed_kill(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_bin = td_path / "bin"
            fake_bin.mkdir()
            attempts_file = td_path / "attempts"
            docker_sh = fake_bin / "docker"
            docker_sh.write_text(
                "#!/usr/bin/env bash\n"
                f"n=$(cat '{attempts_file}' 2>/dev/null || echo 0)\n"
                "n=$((n + 1))\n"
                f"echo \"$n\" > '{attempts_file}'\n"
                "if (( n == 1 )); then exit 1; fi\n"
                "exit 0\n"
            )
            docker_sh.chmod(docker_sh.stat().st_mode | stat.S_IXUSR)

            meminfo = td_path / "meminfo"
            meminfo.write_text(
                "MemTotal:       125829120 kB\n"
                "MemFree:          262144 kB\n"
                "MemAvailable:     524288 kB\n"
                "SwapFree:        8388608 kB\n"
            )
            log_file = td_path / "memguard.log"
            pid_file = td_path / "memguard.pid"

            env = {
                "PATH": f"{fake_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                "MEMGUARD_MEMINFO": str(meminfo),
                "LC_ALL": "C",
            }
            with subprocess.Popen(
                [str(ROOT / "scripts/memguard.sh"), "run", "fake-ctr", "1.5", str(log_file), str(pid_file), "4", "1.0"],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ) as proc:
                try:
                    deadline = time.monotonic() + 8.0
                    while time.monotonic() < deadline:
                        if log_file.exists() and "killed container fake-ctr" in log_file.read_text():
                            break
                        time.sleep(0.1)
                finally:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()

            text = log_file.read_text()
            self.assertIn("trigger=hard", text)
            self.assertIn("docker kill exited 1 (attempt 1)", text)
            self.assertIn("killed container fake-ctr", text)
            self.assertIn("meminfo: MemTotal=", text)


if __name__ == "__main__":
    unittest.main()
