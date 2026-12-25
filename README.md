<h1 align="center">DeepSeek-V4.1-Flash-1214 EXL3 on One DGX Spark</h1>

<p align="center">
  <img src=".github/hero-one-dgx-spark.webp" alt="DeepSeek-V4.1-Flash-1214 EXL3 on One DGX Spark" width="100%" />
</p>

<p align="center">
  <sub>by <a href="https://x.com/MiaAI_lab">Mia's AI Lab</a></sub>
  <br><br>
  <a href="https://github.com/sponsors/MiaAI-Lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Sponsor%20me%20on%20GitHub-181717?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="Sponsor me on GitHub" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
  <a href="https://x.com/MiaAI_lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Follow%20me%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow Mia on X" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
</p>

Serve **DeepSeek-V4.1-Flash-1214** (`EXL3 1.7.1`, `mul1` codebook) on a **single NVIDIA DGX Spark** (`1.55 bpw + DSpark + Native CUDA Vision`, TP=1, `./start.sh`) through an OpenAI & Anthropic-compatible API, using upstream [TensorFold](https://github.com/ashhart/TensorFold) (`dsv41-serve`) with GB10 optimization, selected 2× fixes, clean-applying fixes, ported One-Spark PRs (#1/#2/#4/#8/#9/#12), and 0rand telemetry (`zig/patches-upstream/0001`–`0135`, clean fixes, `9001`–`9007`, PR ports `9008`–`9016`) and [`spark-attic`](https://github.com/bertholomus/spark-attic) display-carveout support. **Main difference from the standard Mia-AI server:** this recipe also adds a read-only **ATS cold-expert memory-mapped alias** and uses that recovered GPU-room for a traffic-weighted coding upgrade from stock `DERISKED=0` **1.55 bpw** to **~1.74 bpw** using [`jayleaton/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw`](https://huggingface.co/jayleaton/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw) weights — see [coder/README.md](coder/README.md). *(For 2× DGX Spark `2.92 bpw` TP=2, see [DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks).)*

> [!CAUTION]
> **Single DGX Spark (`TP=1`) Users — You MUST Follow Every Host Setup Step!**
>
> Fitting `107.6 GiB` of weights + **DSpark** + **Native CUDA Vision** + **1M KV (4 slots)** inside a single `121.7 GiB` Linux-visible DGX Spark leaves **zero margin for skipped steps**. Before running `./start.sh`, you **MUST** complete every prerequisite in [Single-Spark Host Setup & Quick Start](#single-spark-host-setup--quick-start):
> 1. **Headless mode (`multi-user.target`)** — desktop/Xorg/Wayland/GDM disabled and rebooted.
> 2. **[`spark-attic`](https://github.com/bertholomus/spark-attic) installed & running** (`+2,044 MiB` display carveout) with `kho=off` in `/proc/cmdline`.
> 3. **Nothing else running on the Spark** — no other containers, LLMs, notebooks, browsers, IDEs, or background file transfers.
> 4. **Kernel sysctl & defrag** — `vm.watermark_boost_factor=0` and `compact_memory` before launch.
>
> Skipping any of these steps will cause `PoolDoesNotFit` at boot or OOM/`memguard` kills under load. *(If you cannot dedicate the Spark or still hit OOM, disable Vision with `VISION=0` or DSpark with `DRAFTS=0`.)*

- **API:** OpenAI-compatible & Anthropic Messages at `http://<head>:8888/v1` (thinking on/off, tool calling, HTTP/SSE logprobs, OpenAI `prediction` copy-drafting, 1214 `tokenize_prompt` control-token boundaries, **vision up to 50 images per request / 40,000 visual tokens**, DSpark speculative decoding), plus Prometheus `/metrics` telemetry (request/inter-token latency, session RAM/spill, speculation/prefill progress, native vision bridge operations; `TENSORFOLD_PHASE_METRICS=1`) and additive `/v1/load`/`/v1/memory` snapshots.
- **Engine:** Upstream [ashhart/TensorFold](https://github.com/ashhart/TensorFold) (`83b5b7f1`, Zig 0.17.0, `sm_121`) + **141 CUDA/Zig patches** (`zig/patches-upstream/0001`–`0135` layer including custom `0103` and selected 2× fixes `0100`, `0106`, `0108`, `0117`, `0119`, `0120`, `0122`, `0123`, `0125`, `0133`, `0134`, `0135`; clean-applying fixes `0085`, `0086`, `0094`, `0095`, `0098`, `0105`, `0109`, `0110`, `0112`, `0113`, `0116`; 0rand telemetry `9001`–`9004`, `9006`, `9007`, with `9002`/`9006` rebased for TP=1, `9007` porting TP=1 producer wiring from skipped TP=2 `9005` and TP=2 follower `9005` skipped; ported One-Spark PRs `9008`–`9016`), single container (`./start.sh`) with embedded native CUDA Vision — no Python sidecar required. See [Patch Provenance](#patch-provenance-pr-ports-2-recipe--0rand-telemetry) for origins and modification status.
- **1× DGX Spark (TP=1):** `1.55 bpw + DSpark + Native Streaming BF16 CUDA Vision` (`108.5 GiB`, `98.8%` of 2× Spark benchmark accuracy), **full `1M` (`1,048,576`) default context & shared 5-bit MLA KV pool** (`PARALLEL=4`, `MAX_TOKENS=131072`), **`2,043 / 2,044 MiB` `spark-attic` display carveout**, **`4.80 GiB` post-boot / `4.40 GiB` settled / `3.82 GiB` global-lowest `MemAvailable`** across full 1M stress + live Vision (`0 MiB` idle Vision, no sidecar container).
- **Versions:** This recipe's only upstream branch is `main` at commit `b08c320`; upstream publishes **no git tags or releases**. The published recipe targets the **1214** checkpoint (`EXL3 1.7.1`, `mul1`; latest CHANGELOG heading `v1214`); the older 1017 recipe is retained only as historical CHANGELOG material.
- **One command:** `./start.sh` starts cleanly; `./start.sh restart` restarts; `./stop.sh` stops cleanly.

---

## Main Difference vs the Standard Mia-AI Server

The stock Mia-AI One-Spark server serves the base **1.55 bpw** checkpoint (`DERISKED=0`) directly on-device. This recipe keeps that base available, but adds the **coder** configuration as its differentiating path:

- **Cold-expert alias is a memory-mapped side file.** `~/.cache/dsv41-tf/alias-coder12g-24g/experts.bin` is a **24.000 GiB**, 64-byte-aligned read-only file holding **12,987 `.trellis` tensors** from **4,329 cold routed experts** across all 40 layers. Patch `0103` maps it with `mmap(MAP_SHARED|PROT_READ)` on GB10 ATS, `start.sh` mounts it read-only at `/ats`, and `TF_DSV41_ATS_ALIAS=/ats` points per-expert tables at the mapped host addresses. Cold trellis bytes therefore stay out of GPU-resident memory instead of consuming device arena; scales, k2, shared experts, and MTP remain resident. The alias manifest digest is part of the prepared-cache key.
- **The freed space funds the precision upgrade: 1.55 → ~1.74 bpw.** The default `coder12g` pack adds a **12.000 GiB logical upgrade** in `upgrade-00001.safetensors` (30.07 GiB physical side shard) containing selected higher-precision tensors from the **2.25 bpw** [`jayleaton/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw`](https://huggingface.co/jayleaton/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw) model (revision `41c972505348cffc34892f03d19af5aa9225d496`). This upgrades **2,640 expert groups / 31,112 tensors** across all 40 layers, raising routed bpw from **1.5499 trellis-only / 1.5600 incl. scales** to **1.7395 trellis-only / 1.7496 incl. `.suh`/`.svh`** (~**1.74 bpw**). The resulting pairing uses **98.54 GiB device arena** with **16.1 GiB available after load** (versus 106.54 GiB for coder12g + 16 GiB alias).
- **Upgrades are selected for coding traffic, and cold experts are excluded.** `coder/route_stats/route_stats.json` records the routed-expert histogram from coding traffic; `select_upgrade.py` spends the 12 GiB budget on the most-routed expert groups first (`score = p_e × Σ(2^-bits_base − 2^-bits_source)`), while `ats_build_cold.py` selects the least-touched experts (`q_e = 1 − (1 − p_e)^7`) for the 24 GiB mmap alias and excludes upgraded groups so the two sets have **0 overlap**. The selection is not fixed — `coder/README.md` documents how to capture your own route stats and build your own upgrade/cold pair.

Measured quality: **MMLU-Pro 56.77% (285/502)** for coder12g + 24 GiB, versus **54.98% (276/502)** for coder8192 + 16 GiB. The coder12g + 24 GiB default uses **98.54 GiB device arena**, **178.40 s / 1,610.5 tok/s** on the 300K prefill, and **288.2 s** on MC50; see the full table, caveats, and build/custom-selection instructions in **[coder/README.md](coder/README.md)**.

Quick start:

```bash
bash coder/init.sh     # downloads/prebuilds base + Jayleaton source + coder12g pack + 24 GiB alias; skips anything already complete
bash coder/serve.sh    # serves coder12g + 24 GiB cold alias (Vision + DSpark on)
```

---

## Performance (1× DGX Spark · Official SparkDash)

Measured on a **single NVIDIA DGX Spark** (`1.55 bpw + DSpark + Native CUDA Vision`, `CONTEXT=1048576`, `POOL_TOKENS=1048576`, `EXPERT_TOPP=0.85`, DSpark drafts on, `0001`–`0102`):

### Decode — SparkDash Prose (`temp 1`, thinking on, `top_k 20`)

| Concurrency | Aggregate (tok/s) | Per-Stream (tok/s) | TTFT |
| --- | ---: | ---: | ---: |
| **×1** | **34.0** | **34.0** | `322 ms` |
| **×2** | **49.0** | **25.5** | `555 ms` |
| **×3** | **56.7** | **19.5** | `677 ms` |
| **×4** | **59.8** | **16.2** | `1.05 s` |

### Prefill — SparkDash (4K → 256K)

| Context | Prompt Tokens | Prefill (tok/s) | TTFT |
| --- | ---: | ---: | ---: |
| **4K** | `4,115` | **2,058.2** | `2.28 s` |
| **8K** | `8,209` | **2,145.2** | `4.11 s` |
| **16K** | `16,406` | **2,140.0** | `7.95 s` |
| **32K** | `32,791` | **2,118.0** | `15.76 s` |
| **64K** | `65,556` | **2,052.1** | `32.23 s` |
| **128K** | `131,090` | **1,931.5** | `68.15 s` |
| **256K** | `262,170` | **1,749.9** | `150.11 s` |

*(For 2× DGX Spark TP=2 reference numbers with `2.92 bpw`: SparkDash Prose `×1 64.5 / ×2 91.8 / ×3 102.7 / ×4 117.9 agg tok/s`, Prefill `2,375.6–3,021.9 tok/s` across 2K–256K.)*

---

## Single DGX Spark (TP=1 · 1.55 bpw + DSpark + Native CUDA Vision)

Run the full **DeepSeek-V4.1-Flash-1214** model with **DSpark speculative decoding**, **embedded native streaming BF16 CUDA Vision (`0 MiB` idle, no sidecar container)**, and **full 1M (`1,048,576`) default context & shared 5-bit MLA KV pool (4 concurrent slots)** on a **single 128 GB DGX Spark** (`./start.sh`) — keeping **98.8% of 2× Spark benchmark accuracy** at **46% smaller weight size** (`108.5 GiB` on disk, `107.6 GiB` loaded into `dsv41-serve`, `0.90 GiB` ViT+Aligner streamed on demand through a transient `~175 MiB` GPU buffer freed immediately after encode).

> [!CAUTION]
> **Strict Single-Spark Requirements — You MUST Follow Every Step Below for DSpark + Vision + 1M KV to Fit**
>
> Fitting `107.6 GiB` of weights + **DSpark** + **Native CUDA Vision** + full **1M KV** on a single `121.7 GiB` Linux-visible GB10 leaves **zero room for wasted RAM**. This recipe **WILL NOT FIT** unless **all** of the following conditions are met:
>
> 1. **[`bertholomus/spark-attic`](https://github.com/bertholomus/spark-attic) is REQUIRED (not optional):** `spark-attic` lends `+2,044 MiB` of unused GB10 display carveout, and TP=1 fills **`2,043 / 2,044 MiB`** of it (`1,790 MiB` 1M KV pool + `253 MiB` extra static buffers via patch `0080`). Without `spark-attic`, the full `1M` KV + DSpark + Vision setup will not fit.
> 2. **Dedicated, headless Spark — NOTHING else running on the box:**
>    - **No desktop / Xorg / Wayland / GDM** (`sudo systemctl set-default multi-user.target` + reboot). Required both to reclaim `~1–2 GiB` of RAM and because `spark-attic` requires no active display.
>    - **No other LLM servers, Docker containers, Jupyter notebooks, browsers, IDEs, or local AI coding agents** sharing the machine. Even an extra `300–500 MiB` process eats directly into your safety margin.
>    - **No large file copies, `rsync`, `hf download`, or `hf upload` while serving.** Large transfers buffer `2–4 GiB` in Xet/page cache (tripping `memguard`) and fragment Linux `zone Normal`. Always run `./stop.sh` first before copying or uploading large files.
> 3. **Kernel & memory setup:**
>    - `kho=off` MUST be present in `/proc/cmdline`.
>    - Run `echo 0 | sudo tee /proc/sys/vm/watermark_boost_factor` (prevents spurious `~550 MiB` transient watermark drops) and `echo 1 | sudo tee /proc/sys/vm/compact_memory` **before** `./start.sh` (or reboot) after any large disk transfer so `zone Normal` has free 2 MiB (`order-9`) blocks.
>    - Stop unused Ubuntu desktop/printer daemons (`cups`, `cups-browsed`, `fwupd`, `snapd`, `ModemManager`, `colord`, `gnome-remote-desktop`) if you want an extra `~120–180 MiB` of baseline headroom.
> 4. **Local NVMe disk budget (`~600 GiB` recommended):** `~109 GiB` for the 1.55 bpw checkpoint + `~189 GiB` for original Engram shards 47 & 48 + `~189 GiB` for packed TP=1 Engram shards (`r0of1`) + `~108 GiB` for the `/prepared` fast-load cache. *(Original shards 47 & 48 can be deleted after packing if NVMe space is tight.)*
> 5. **Per-chat image limit (`VISION_MAX_IMAGES=50`, `VISION_MAX_ROWS=40000`):** supports **up to 50 images per chat request** and **40,000 total visual tokens** (`<= 1,024` tokens per image — ~40 max-resolution images or 50 medium-resolution images per request; configurable in `scripts/local.sh`). Images encode serially so peak GPU scratch stays `~175 MiB` regardless of image count, with `~10 MiB/image` temporary host staging during prefill (~500 MiB peak for 50 max-res images) and KV prefix reuse across follow-up turns.
> 6. **If you ever hit OOM or `memguard` kills — disable Vision first (`VISION=0`):** running `VISION=0 ./start.sh restart` disables image encoding completely (`TF_DSV41_IMAGES=0`), eliminating the transient `~175 MiB` GPU encode spike (or `~1.0–1.5 GiB` if running the legacy Python sidecar `VISION_NATIVE=0`). Other escape hatches: lower KV to `512K` (`CONTEXT=524288 POOL_TOKENS=524288`, `+0.9 GiB`), offload Vision to another LAN machine (`VISION_ADDR=<ip>:18950`), or disable DSpark (`DRAFTS=0`, `+3.0 GiB`, decode drops `34 → 29 tok/s`).

### Head-to-Head Quality & Speed (1× Spark 1.55 bpw vs 2× Spark 2.9 bpw)

Evaluated across **619 standardized problems** (`lm-eval 0.4.12` + `EvalScope BFCL v4`, 17 local categories × 15 samples) plus a **53-task custom hard suite** (AIME/Olympiad math, LeetCode-Hard coding, JSON/tool schemas, 45K/90K multi-needle, and 96K 5-hop reasoning):

| Benchmark / Metric | **1× DGX Spark (1.55 bpw, TP=1)** | 2× DGX Spark (2.9 bpw, TP=2) | Delta |
| --- | ---: | ---: | ---: |
| **4-Suite Macro Average (619)** | **76.28%** | 77.20% | `−0.92 pts` (**98.8% retained**) |
| **BFCL v4 Tool Use (255 · 17 cats)** | **66.67%** | 66.28% | **`+0.39 pts`** (4W · 9T · 4L) |
| **GSM8K Math (100 · flex)** | **94.00%** | 96.00% | `−2.00 pts` |
| **HumanEval Code (164 · pass@1)** | **66.46%** | 69.51% | `−3.05 pts` |
| **MBPP Code (100 · pass@1)** | **78.00%** | 77.00% | **`+1.00 pt`** |
| **Hard Math, Code & 96K Suite (53)** | **53 / 53 (100%)** | 53 / 53 (100%) | `0.00 pts` (tie) |
| **Thinking Tokens (15 Hard Tasks)** | **5,621 tok (1.12×)** | 5,017 tok (1.00×) | `+12%` |
| **SparkDash Decode Prose (×1 / ×2 / ×3 / ×4)** | **34.0 / 49.0 / 56.7 / 59.8 agg tok/s** | 64.5 / 91.8 / 102.7 / 117.9 agg tok/s | `T=1.0`, thinking on, `top_k 20` |
| **SparkDash Prefill (8K / 64K / 128K / 256K)** | **2,145 / 2,052 / 1,932 / 1,750 tok/s** | 2,920 / 2,915 / 2,713 / 2,376 tok/s | `4K–256K` (`2.28s–150.11s` TTFT) |
| **Loaded Weights · Active KV Pool** | **107.6 GiB · 1M KV (`spark-attic`)** | 198.0 GiB · 1.5M KV | `−46%` weights, `−50%` hardware |

### Quality Evaluation vs Source Weights (`DERISKED=0` & `DERISKED=1`)

<p align="center">
  <img src=".github/quality-1.55bpw.webp" alt="DeepSeek-V4.1-Flash-1214 EXL3 1.55 bpw Quality Evaluation" width="100%" />
</p>

Full-vocabulary (`129,280`) teacher-forced next-token evaluation against the source FP8/MXFP4 weights (external FP8 Engram active, zero calibration overlap):

**1. Held-Out 123-Conversation Panel (`268,575` tokens / `128,774` scored assistant tokens, `stride=4`):**

| Build | Variant | Payload | Mode | KL (nats) | Top-1 Agreement | Quant PPL | PPL Drift |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| **`1.55 bpw` (One DGX Spark)** | Stock (`DERISKED=0`) | **`108.5 GiB`** | **INT8 (default)** | **`0.05035`** | **`93.43%`** | **`2.3486`** *(src `2.3318`)* | **`+0.72%`** |
| **`1.55 bpw` (One DGX Spark)** | Stock (`DERISKED=0`) | **`108.5 GiB`** | **FP16** | **`0.04994`** | **`93.45%`** | **`2.3493`** | **`+0.75%`** |
| **`1.55 bpw` (One DGX Spark)** | `DERISKED=1` | **`108.5 GiB`** | **INT8 (default)** | **`0.04909`** | **`93.38%`** | **`2.3441`** *(src `2.3278`)* | **`+0.70%`** |
| **`1.55 bpw` (One DGX Spark)** | `DERISKED=1` | **`108.5 GiB`** | **FP16** | **`0.04908`** | **`93.42%`** | **`2.3421`** | **`+0.62%`** |
| `2.5 bpw` (2× RTX PRO 6000) | Stock / DERISKED | `172 GiB` | INT8 | `0.01529` / `0.01488` | `96.40%` / `96.37%` | `2.3237` / `2.3199` | `−0.35%` / `−0.34%` |
| `2.9 bpw` (2× DGX Spark) | Stock / DERISKED | `199 GiB` | INT8 | `0.01014` / `0.01042` | `97.13%` / `97.12%` | `2.3252` / `2.3160` | `−0.28%` / `−0.51%` |

<details>
<summary><strong>11-Domain Breakdown &amp; Context Position Fidelity (123-Row Panel, Zero Long-Context Decay)</strong></summary>

| Domain (`DERISKED=0` Stock) | Scored Tokens | INT8 KL | FP16 KL | INT8 Top-1 | FP16 Top-1 | Quant PPL (INT8) | Drift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Code Generation** | 22,724 | `0.01685` | `0.01720` | 95.24% | **95.34%** | `2.5708` | **−0.50%** |
| **Single Tool Calls** | 5,610 | `0.02069` | `0.01983` | **97.72%** | 97.65% | `1.4799` | +0.64% |
| **Parallel Tool Calls** | 6,797 | `0.02152` | `0.01952` | **98.04%** | 98.01% | `1.4525` | +0.30% |
| **Mathematics** | 25,883 | `0.02297` | `0.02291` | 95.93% | **95.94%** | `1.9079` | +0.94% |
| **Agentic Coding** | 5,602 | `0.02590` | `0.02396` | 97.50% | **97.57%** | `1.6471` | +1.23% |
| **Code Editing** | 2,703 | `0.03178` | `0.03318` | **97.56%** | 97.41% | `1.4234` | +1.33% |
| **Multi-Step Tools** | 14,387 | `0.07088` | `0.07121` | 89.84% | **89.90%** | `2.8510` | +0.25% |
| **General Chat** | 10,943 | `0.07231` | `0.07280` | **91.20%** | 91.19% | `3.0771` | +1.75% |
| **Short-Form Chat** | 6,690 | `0.08474` | `0.08299` | **91.08%** | 91.05% | `3.0260` | +2.32% |
| **Tool Abstention** | 18,475 | `0.08994` | `0.08894` | 89.74% | **89.77%** | `2.6620` | +0.70% |
| **Multi-Turn Chat** | 8,960 | `0.10859` | `0.10701` | **89.50%** | 89.40% | `3.1985` | +1.42% |
| **Overall (11 Domains)** | **128,774** | **`0.05035`** | **`0.04994`** | **`93.43%`** | **`93.45%`** | **`2.3486`** | **`+0.72%`** |

**Position-Bucket Fidelity (`DERISKED=0` / `DERISKED=1` INT8):**

| Token Position Range | Scored Tokens | Stock INT8 KL / Top-1 / Drift | DERISKED INT8 KL / Top-1 / Drift |
| --- | ---: | ---: | ---: |
| `1 – 512` | 17,389 | `0.08472` · `91.72%` · `+1.09%` | `0.07980` · `91.64%` · `+0.72%` |
| `513 – 2,048` | 61,754 | `0.04670` · `93.74%` · `+0.83%` | `0.04543` · `93.75%` · `+0.74%` |
| **`2,049 – 4,096`** | **49,631** | **`0.04282` · `93.65%` · `+0.45%`** | **`0.04286` · `93.53%` · `+0.65%`** |

</details>

**2. Full 1,066-Row Held-Out Text Sweep (`2,636,323` Targets, Full-Vocab FP32 Log-Softmax KL):**

| Target Slice (INT8) | Tokens | Stock KL / Top-1 / Top-5 / PPL Drift | DERISKED KL / Top-1 / Top-5 / PPL Drift |
| --- | ---: | ---: | ---: |
| **All targets** | 2,636,323 | `0.43346` · `82.08%` · `95.61%` · `+2.59%` | `0.42063` · `82.03%` · `95.71%` · `+1.57%` |
| **Assistant content** | 954,472 | **`0.06013` · `92.17%` · `99.72%` · `+0.15%`** | **`0.05997` · `92.13%` · `99.73%` · `+0.48%`** |
| **Assistant ≥ 2048** | 494,566 | **`0.06433` · `91.82%` · `99.65%` · `−0.02%`** | **`0.06367` · `91.80%` · `99.67%` · `+0.38%`** |

### DSpark (`1.50 bpw`) & Vision Parity Verification

<p align="center">
  <img src=".github/dspark-1.50bpw-parity.webp" alt="Adaptive 1.50 bpw DSpark and Vision Parity" width="100%" />
</p>

Both checkpoints include three freshly fitted **Adaptive `1.50 bpw` DSpark** MTP layers (`2.86 GiB`, **61% smaller** than native FP8/FP4 DSpark at `7.39 GiB`) that **outperform a `3-bit` EXL3 drafter (`5.10 GiB`)** and match native FP8/FP4 within `0.06–0.33 pts` against the frozen `1.55 bpw` target (`89` rows / `15,250` windows + `20`-trace `w=5` greedy replay):

| Drafter | Stock (`DERISKED=0`): First-Match / Overlap / KL / Greedy `w=5` | `DERISKED=1`: First-Match / Overlap / KL / Greedy `w=5` |
| --- | ---: | ---: |
| Native FP8/FP4 DSpark (`7.39 GiB`, ref) | `85.15%` · `85.07%` · `0.4186` · `86.27%` / `3.64` tok/rd | `84.79%` · `85.06%` · `0.4189` · `85.90%` / `3.53` tok/rd |
| **`Adaptive 1.50 bpw` (Included, `2.86 GiB`)** | **`84.82%` · `84.82%` · `0.4303` · `84.55%` / `3.43` tok/rd** | **`84.73%` · `84.83%` · `0.4266` · `84.39%` / `3.32` tok/rd** |
| Uniform `1.50 bpw` (`2.86 GiB`) | `84.61%` · `84.59%` · `0.4393` · `84.87%` / `3.46` tok/rd | `84.61%` · `84.57%` · `0.4365` · `83.96%` / `3.29` tok/rd |
| `3-bit` EXL3 reference (`5.10 GiB`) | `84.31%` · `84.31%` · `0.4518` · `84.66%` / `3.39` tok/rd | `84.23%` · `84.34%` · `0.4525` · `84.07%` / `3.28` tok/rd |

- **BF16 Vision Encoder Parity (Quantized Checkpoint):** Deterministic `448 × 672` image (`32 × 48` patch grid, `176` embeddings / `189` span tokens) achieved **`0.999985` mean cosine similarity** vs float32 reference (`1.52%` max relative error), and passed integrated runtime verification (target + packed DSpark + native BF16 vision + external Engram + all 40 target image routing biases + visual prompts + exact 16-token greedy text regression).
- **Embedded Native Streaming BF16 CUDA Vision (`0086`, GB10):** Verified **`cos = 0.99998`** parity vs the PyTorch reference encoder on `2640 × 1720` (`8,625`-patch) images with **`0 MiB` idle** RAM/VRAM and `~175 MiB` transient scratch freed immediately after every encode.

### Single-Spark Memory Architecture & Patches (`0077`–`0086`)

Fitting `107.6 GiB` of weights + DSpark + Native Vision + **full `1M` (`1,048,576`) KV** + 4 slots with **`4.4–4.8 GiB` idle / `3.82 GiB` stress-minimum `MemAvailable`** inside `121.7 GiB` Linux-visible unified RAM (far above the `1.5 GiB` `memguard` floor) relies on ten targeted engine patches and TP=1 runtime tuning:

- **`0077-dsv41-aot-needs-tp1-wo-a-groups.patch`** — populates `wo_a` width groups `4..7` in `aot_needs.zig` for `world=1`.
- **`0078-dsv41-x3gm-1bit-k2-2-prefill.patch`** — enables 1-bit (`K2=2`) routed experts in `x3gm2.cuh`, `gm2pf.zig`, and `block_prefill.zig` for native prefill on 1.55 bpw mixed-width checkpoints.
- **`0079-dsv41-bound-host-program-caches.patch`** — ported from `v1.4.1` (PR #215); bounds DeepSeek-V4.1 row and decode host program caches (`TF_DSV41_PROGRAMS_MAX=24`) so CUDA graph evictions no longer leak `4–6 MiB` host arenas over long sessions.
- **`0080-dsv41-carveout-extra-and-expert-rows.patch`** — right-sizes decode `expert_rows` (`1024 → 64`) when `OWN_PREFILL=1` (`−653 MiB` dead scratch) and greedily places large persistent buffers (`s.rope.*`, `s.ex.*`), workspace `arena`, and `64 MiB` runner scratch into spare [`spark-attic`](https://github.com/bertholomus/spark-attic) display carveout (`2,043 / 2,044 MiB` utilized = `1,790 MiB` 1M KV + `253 MiB` extra buffers, `0 MiB` wasted).
- **`0081-dsv41-temp-plan-arenas-and-boot-trim.patch`** — uses temporary planning arenas in `Batch.plan`, `GpuPass.plan`, and `SlotPass.plan`, releases the `64 MiB` pinned boot upload stage after forms/RoPE upload, and runs `malloc_trim(0)` unconditionally on Linux at end of boot.
- **`0082-dsv41-stream-budget-mib.patch`** — makes `longpf` stream top-k selection scratch configurable via `TF_DSV41_STREAM_BUDGET_MIB=64` (down from hardcoded `256 MiB`), reclaiming **`+192.0 MiB`** of permanent GPU RAM (`layer` scratch `925.6 → 733.6 MiB` at 1M) with identical streaming top-k math.
- **`0083-dsv41-lazy-markov-host-mirror.patch`** — defers allocating/downloading the `126 MiB` host-RAM mirror of `dspark.markov.w1`/`w2` when GPU draft mode is active, fetching lazily only for the first-8-rounds parity check or CPU fallback and immediately freeing + `malloc_trim(0)` afterward (**`+126 MiB`** host RAM).
- **`0084-dsv41-alias-stream-scores.patch`** — aliases mutually exclusive index scratch pairs (`L.ix.stream` / `L.ix.scores` and `L.pf.ix.stream` / `L.pf.ix.scores`) to a single shared region in `Runner.bind()` (**`+64 MiB`** permanent GPU RAM).
- **`0085-dsv41-vmm-paged-rope.patch`** — backs `s.rope.main` and `s.rope.comp` (`513 MiB` virtual at 1M) with CUDA VMM (`cuMemAddressReserve` + 32 × `2 MiB` physical chunks = `64 MiB` default via `TF_DSV41_PAGED_ROPE=1`, `TF_DSV41_PAGED_ROPE_MIB=64`), LRU-paging active position ranges from `rope.bin` with `POSIX_FADV_DONTNEED` while preserving fixed virtual addresses for captured CUDA graphs (**`+449 MiB`** permanent GPU RAM).
- **`0086-dsv41-native-cuda-vision.patch`** — native embedded Streaming BF16 CUDA Vision encoder (`TF_DSV41_VISION_NATIVE=1`, `vision_native.zig` + 7 CUDA kernels in `glue.cu` including an 8-warp `uint4`-coalesced shared-memory FlashAttention kernel + cuBLASLt + `core.picture` PNG/JPEG/WebP). Completely eliminates the separate Python/PyTorch `dsv41-vision` sidecar container on TP=1: **`0 MiB` idle GPU & `<1 MiB` idle host RAM**, transient `~173–175 MiB` GPU buffer freed immediately after every encode with `cos = 0.99998` parity vs PyTorch (`8.9–9.2s` GPU encode on 2640×1720 / 8,625 patches, **`+532–1,220 MiB`** reclaimed over the PyTorch sidecar). *(Legacy Python sidecar remains available via `VISION_NATIVE=0` if you need `video_url` video frame extraction.)*
- **Zero-code TP=1 knobs (`scripts/config.sh`):** `CONTEXT=1048576`, `POOL_TOKENS=1048576`, `MAX_TOKENS=131072`, `PAGED_ROPE=1`, `PAGED_ROPE_MIB=64`, `VISION_NATIVE=1`, `EX_STACKS=1` (`−0.65 GiB`), `ARENA=pack` (`1` contiguous mapping), `ROWS_CAP=24`, `PREFILL_ROWS=1024`, `STREAM_BUDGET_MIB=64`, `GRAPHS_MAX=6`, `GRAPH_FLOOR_GIB=2.0`, `DRAFT_GRAPHS_MAX=4`, `PROGRAMS_MAX=24`, `SESSION_RAM_MIB=32`, `SESSION_STAGING_MIB=16`, `L2PF=1`, `L2PF_PACE_GBPS=220`, `X3LD_EPI_PD=2`, `ENGRAM_CACHE=65536`.

| Memory Metric (1× DGX Spark, DSpark + Vision) | Before Patches (512K) | Patches `0077`–`0082` (1M + PyTorch Sidecar) | **Patches `0077`–`0086` (1M Default + Native Vision)** |
| --- | ---: | ---: | ---: |
| Post-boot / Warm-idle `MemAvailable` | `2.20 GiB` | `3.78 GiB` (`2.59 GiB` warm) | **`4.80 GiB` boot / `4.40 GiB` settled** |
| Global lowest `MemAvailable` under full 1M + Vision stress | OOM | `1.57–2.10 GiB` | **`3.817 GiB`** (`+2.32 GiB` above `memguard`) |
| Device arena (`tensorfold-dsv41`) | `114,616 MiB` | `109.09 GiB` | **`108.53 GiB`** (`2.1 MiB` slack) |
| `spark-attic` carveout utilized | `895 / 2,044 MiB` | `2,043 / 2,044 MiB` | **`2,043 / 2,044 MiB`** (`1,790` KV + `253` extra) |
| Running Docker containers | 2 (`serve` + `vision`) | 2 (`serve` + `vision`) | **1 (`dsv41-1017-exl3-tf` only — zero sidecar)** |
| Vision idle RAM / active transient | `~1,000+ MiB` / `−1,840 MiB` spike | `~532 MiB` / `−360 MiB` spike | **`0 MiB` idle / `175 MiB` transient freed** |

### Verified Single-Spark Stress Tests (500 ms `MemAvailable` Sampling)

All runs below completed with **zero crashes, zero OOMs, and zero `memguard` triggers** (`1.50 GiB` floor):

**1. Full 1M Context / 1M KV + DSpark + Native CUDA Vision + VMM Paged RoPE Stress Test (`./start.sh` defaults, Patches `0001`–`0086`, Single Container, 100% PASS):**

| Phase | Workload | Elapsed | Min `MemAvailable` | End `MemAvailable` | Result |
| --- | --- | ---: | ---: | ---: | --- |
| **1** | **3× Live Native CUDA Vision OCR** (`2640×1720` PNGs, `977–1,002` visual tok, `0 MiB` idle) | `10.6–10.7s` (`8.9–9.2s` GPU) | **`3.840 GiB`** | `4.318 GiB` | **PASS** — exact OCR, `173–175 MiB` transient freed, 0 leak |
| **2** | **4× Concurrent Thinking Streams** (also triggers round-8 `126 MiB` Markov mirror release) | `15.7s` | **`4.312 GiB`** | `4.495 GiB` | **PASS** — **`80.8 agg tok/s`** (`1,266 tok`) |
| **3 (Cold)** | **`852,986`-Token Single-Stream Needle** (VMM Paged RoPE across `>200` chunks + evictions) | `724.2s` | **`3.893 GiB`** | `4.525 GiB` | **PASS** — exact match (`COBALT-FALCON-9417`), **`1,178 tok/s`** |
| **4 (Cold)** | **4× Concurrent ~256K (`1,023,935` live KV = 97.7% of 1M pool!)** | `618.1s` | **`3.817 GiB`** | `4.244 GiB` | **PASS** — **4/4 exact match**, **`1,657 agg tok/s`** |
| **5** | **12× Alternating Buckets (`c=1..4`) + Final Native Vision OCR** | `10.5s` Vision | **`4.043 GiB`** | **`4.399 GiB`** | **PASS** — **12/12 text + Vision**, **`3.817 GiB` global min** |

*Global lowest `MemAvailable` across the entire 24-minute torture test (including `1,023,935` concurrent live KV tokens and 7 high-res Native Vision encodes): **`3.817 GiB`**, settling back at **`4.399 GiB`** with zero crashes, zero leaks, and zero `memguard` kills.*

**2. Legacy 512K KV Reference Stress Tests (25/25 PASS):**
- **802K-token text torture (512K KV):** 4× thinking (`85.3 agg tok/s`), 241K needle (`1,741 tok/s`), 4× ~73K (`290.5K` live KV, `1,969 agg tok/s`), 16× alternating buckets — `4.55 GiB` global min `MemAvailable`.

> [!TIP]
> **Running into OOM or `memguard` kills?** Disable Vision with `VISION=0 ./start.sh restart` (or put `VISION=0` in `scripts/local.sh`). If you also need video (`video_url`) support via the legacy Python sidecar (`VISION_NATIVE=0`), make sure nothing else runs on the Spark or offload it with `VISION_ADDR=<lan-ip>:18950`.

### Single-Spark Host Setup & Quick Start

1. **Make the Spark strictly headless (disable desktop / Xorg / GDM) and reboot:**
   ```bash
   sudo systemctl set-default multi-user.target
   sudo reboot
   ```
   Verify nothing else is running (no browsers, no other containers, no desktop session — `free -h` should show `~117–118 GiB` available before starting).
2. **Install and start [`bertholomus/spark-attic`](https://github.com/bertholomus/spark-attic) (REQUIRED):**
   Ensure `/run/spark-attic/attic.sock` and `/etc/spark-attic/key` are active (`+2,044 MiB` display carveout, auto-detected by `ATTIC=auto`; use `ATTIC=1` to fail fast if the daemon is missing). Confirm `kho=off` is in `/proc/cmdline`.
3. **Configure kernel watermark and defragment RAM BEFORE starting (especially after downloading weights):**
   ```bash
   echo "vm.watermark_boost_factor=0" | sudo tee /etc/sysctl.d/90-watermark-boost.conf
   sudo sysctl --system
   echo 1 | sudo tee /proc/sys/vm/compact_memory
   ```
4. **Prepare & start (auto-downloads the matching checkpoint, packs TP=1 Engram, builds AOT assets, and launches):**
   ```bash
   # Default (DERISKED=0) — auto-downloads Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark if missing:
   ./start.sh

   # Or serve the DERISKED 1-Spark variant — auto-downloads Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-One-DGX-Spark
   # and reuses the same packed TP=1 Engram shards:
   DERISKED=1 ./start.sh
   ```
   *(On the first run after downloading `~109 GiB` of weights + Engram, running `echo 1 | sudo tee /proc/sys/vm/compact_memory` before launching or rebooting keeps Linux `zone Normal` defragmented; set `AUTO_DOWNLOAD=0` if you want to disable automatic Hugging Face checkpoint downloads.)*

5. **Optional — disable Vision, DSpark, or switch Vision backend / context size:**
   ```bash
   VISION=0 ./start.sh restart                       # text-only: disables Vision completely
   VISION_NATIVE=0 ./start.sh restart                # use legacy Python dsv41-vision sidecar (adds video_url)
   CONTEXT=524288 POOL_TOKENS=524288 ./start.sh restart   # 512K KV (+~0.9 GiB extra RAM)
   DRAFTS=0 ./start.sh restart                       # disable DSpark MTP weights (+~3.0 GiB RAM, ~29 tok/s C=1)
   VISION=0 DRAFTS=0 ./start.sh restart              # maximum headroom
   ```
   You can also persist any of these (`VISION=0`, `VISION_NATIVE=0`, `DRAFTS=0`, `CONTEXT=524288`, `PAGED_ROPE_MIB=64`) in `scripts/local.sh`. For remote Vision with zero GPU/RAM impact on the serving Spark, set `VISION_ADDR=<lan-ip>:18950`.

---

## Requirements

- **One NVIDIA DGX Spark** (GB10, 128 GB unified memory / `121.7 GiB` Linux `MemTotal`): `107.6 GiB` loaded EXL3 weights + `1M` 5-bit KV pool (`~4.4 GiB` settled free RAM after load).
- **Headless Ubuntu (`multi-user.target`)** with desktop/Xorg/GDM disabled, **`spark-attic`** running (`+2,044 MiB` display carveout, `kho=off`), and no other GPU/memory-heavy services running.
- **Docker with NVIDIA Container Toolkit** and local NVMe storage: `~109 GiB` for the EXL3 checkpoint + `~189 GiB` Engram shards 47 & 48 + `~189 GiB` packed TP=1 Engram shards (`~500 GiB` free recommended during initial pack; raw Engram shards can be removed once packed).
- **Hugging Face CLI** (`hf`): `pip install -U huggingface_hub` (or `uv tool install huggingface_hub`).
- *(Looking for the **2× DGX Spark** `2.92 bpw` TP=2 recipe? See [MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks).)*

---

## Common Operations

```bash
git clone https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark.git
cd DeepSeek-V4.1-Flash-1214-One-DGX-Spark

./start.sh                                         # start (auto-runs scripts/prepare-tp1.sh if needed)
./start.sh restart                                 # restart the server
./stop.sh                                          # stop container and free GPU memory
docker logs -f dsv41-1017-exl3-tf                  # stream server logs
python3 tools/bench.py --suite decode,multi --streams 4
```

---

## Main Settings

Settings load in order: environment → `scripts/local.sh` → `.env` → defaults in [`scripts/config.sh`](scripts/config.sh).

| Setting | Default | Description |
| --- | --- | --- |
| `WORKER`, `FABRIC_PEER` | *(set in `local.sh`)* | Worker SSH target and ConnectX-7 IPv4 address |
| `DERISKED` | `0` | TP=1: `0` → [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark), `1` → [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-One-DGX-Spark`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-One-DGX-Spark) (auto-downloaded by `./start.sh` when missing/incomplete unless `AUTO_DOWNLOAD=0`; isolated caches + `SERVED_NAME=...-DERISKED`, reuses packed Engram shards) |
| `MODEL_DIR`, `WORKER_MODEL_DIR` | TP=1: `~/models/hf/DeepSeek-V4.1-Flash-1214-One-DGX-Spark` | Local EXL3 `mul1` checkpoint directory (auto-selected from `TP` and `DERISKED`; `...-DERISKED-One-DGX-Spark` when `TP=1 DERISKED=1`) |
| `ATS_ALIAS_DIR` | unset | Optional TensorFold ATS cold-expert alias directory (`manifest.json` + `experts.bin`), mounted read-only at `/ats` and passed as `TF_DSV41_ATS_ALIAS`; `coder/serve.sh` sets it to `~/.cache/dsv41-tf/alias-coder12g-24g` by default |
| `CONTEXT` | `1048576` | Max context window per stream (**native 1M**) |
| `POOL_TOKENS` | `1572864` | **Total shared FP8 MLA KV pool (1.5M tokens**, `1,790 B/token`, `2.62 GiB/rank`, `KV_SPLIT=0`) |
| `PARALLEL` | `4` | Concurrent streams sharing the 1.5M KV pool |
| `SESSIONS`, `SESSION_SLOTS`, `SESSION_DISK` | `1`, `1`, `1` | Prefix KV caching across all `PARALLEL` live slots (`TF_DSV41_SESSION_SLOTS=1`, `32 MiB` TP=1 RAM + `64 GiB` NVMe `/sessions`; set `SESSION_DISK=0` for RAM-only sessions with no `/sessions` mount or disk writes; `SESSION_DISK_MIN=1024` and `SESSION_DELTA=0` are forwarded; `TF_SESSIONS_DISK_URING` is passed through when set, default `1`) |
| `VISION`, `VISION_ON_WORKER`, `VISION_MAX_IMAGES` | `1`, `0`, `50` | GPU vision/video sidecar (`dsv41-vision`, up to 50 images/video frames, 40K visual tokens; set `VISION_ON_WORKER=1` to run on the worker over CX7 and balance head/worker RAM) |
| `KV_SPLIT` | `0` | Replicated compressed MLA KV (`0` eliminates 8 KV exchanges/round) |
| `DRAFTS` | `1` | DSpark speculative decoding (`DSPARK_WIDTH=5`, `DSPARK_NARROW=3`, `DS_COMPACT=1`, `MARKOV_FP8=1`) |
| `COPY_DRAFTER`, `COPY_FIRST`, `PREDICTION` | `1`, `1`, `1` | Priced suffix copy-drafting, DSpark skip on copy hits, and OpenAI `prediction` support (`PREDICTION_MAX=65536`) |
| `EXPERT_TOPP` | `0.85` | MoE top-p expert pruning |
| `PF_DENSE_FP8` | `1` | Native `sm_121` FP8 Tensor Core (`QMMA.16832`) EXL3 `mul1` prefill |
| `L2PF`, `L2PF_PACE_GBPS`, `X3LD_EPI_PD` | TP=1: `1`, `220`, `2` | PR #8 TP=1 decode defaults: L2 weight prefetch at 220 GB/s and two `x3ld_epi` trellis loads in flight (`TF_DSV41_X3LD_EPI_PD=2`); greedy bits unchanged. Set `L2PF=0` or `X3LD_EPI_PD=1` to revert; TP=2 retains `L2PF=1` and pace `150` |
| `THINKING`, `REASONING_EFFORT` | `1`, `high` | Default reasoning mode |
| `THINKING_BUDGET_LOW`, `THINKING_BUDGET_MEDIUM` | `0`, `0` | Opt-in per-effort reasoning token caps (`--thinking-budget-low` / `--thinking-budget-medium`) when a request omits `thinking_budget` (`0` disables) |
| `LOOP_GUARD` | `0` | `1` adds the engine's `--loop-guard` to close an open think block that repeats itself verbatim |
| `ATTIC`, `ATTIC_MIB` | `auto`, `2044` | [`spark-attic`](https://github.com/bertholomus/spark-attic) display-carveout integration (`auto` enables when `/run/spark-attic/attic.sock` + `/etc/spark-attic/key` exist; holds KV + extra static buffers via patch `0080`) |
| `VISION_NATIVE`, `VISION_STREAM`, `VISION_IDLE_UNLOAD_S` | TP=1: `1`, `1`, `60` | `VISION_NATIVE=1` runs the embedded streaming BF16 CUDA Vision encoder inside `dsv41-serve` (`0 MiB` idle, `175 MiB` transient freed, zero sidecar container); set `VISION_NATIVE=0` for the legacy Python `dsv41-vision` sidecar (needed for `video_url`), or `VISION=0` to disable Vision |
| `PAGED_ROPE`, `PAGED_ROPE_MIB`, `EX_STACKS`, `ARENA`, `STREAM_LAZY`, `PREFILL_ROWS`, `STREAM_BUDGET_MIB`, `ROWS_CAP`, `GRAPHS_MAX`, `GRAPH_FLOOR_GIB`, `PROGRAMS_MAX` | TP=1: `1`, `64`, `1`, `pack`, `1`, `1024`, `64`, `24`, `6`, `2.0`, `24` | Single-Spark memory optimization defaults in `scripts/config.sh` (automatically forwarded to both AOT prep and serving; `CONTEXT=1048576`, `POOL_TOKENS=1048576`, `MAX_TOKENS=131072`, `SESSION_RAM_MIB=32`, `SESSION_STAGING_MIB=16`) |
| `ENGINE_MALLOC_TUNING` | `1` | Passes glibc `MALLOC_ARENA_MAX=2`, `MALLOC_MMAP_THRESHOLD_=131072`, and `MALLOC_TRIM_THRESHOLD_=131072` to the engine (`0` disables) |
| `TENSORFOLD_PHASE_METRICS` | `1` | Enables the queue-phase histogram families in `/metrics` (`0` leaves the prior metric families unchanged) |
| `FLOOR_GIB`, `FLOOR_HARD_GIB`, `SERVE_DIP_GIB`, `MEMGUARD_GIB` | TP=2: `3.5`/`2.0`/`2.0`/`2.0`; TP=1: `3.5`/`1.5`/`1.0`/`1.5` | Memory admission floors, serve-dip reserve, and `memguard` watchdog |
| `HOST`, `PORT`, `SERVED_NAME` | `0.0.0.0`, `8888`, `DeepSeek-V4.1-Flash-1214` | API bind address and served model name |

---

## Patch Provenance (PR ports, 2× recipe & 0rand telemetry)

### Recipe and fork versions
- **One-Spark recipe origin:** [MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark) has only the public `main` branch at commit `b08c320`; there are **no upstream git tags or releases**. Its latest CHANGELOG heading is `v1214` (checkpoint **1214**, EXL3 `mul1`); the older 1017 recipe appears only as archived CHANGELOG material.
- **MiaAI 2× recipe reviewed:** [MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) `main` tag **`v1.6.1`** at commit `1035d44` (134 patch files, `0001`–`0135`; includes integrated #313 and #314 as `0134`–`0135`). Open 2× PRs reviewed on 2026-12-25 (#315–#334) plus v1.6.1 provide **no equivalent replacement for PR #13**; PR #13 (`0107` load acceleration/direct no-cache-write route) remains **deferred**. 2× `0107` is unrelated (short-shared-prefix fallback in `kv/marks.zig`). Candidate 2× patches absent from the local numeric layer and not ported yet: `0104`, `0107`, `0111`, `0114`, `0115`, `0118`, `0121`, `0124`, `0126`–`0132`; TP=2/vision-sidecar-only candidates (`0111`, `0118`, `0128`) are least relevant to this TP=1 native-Vision recipe.
- **0rand fork telemetry:** [0rand/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks `main-0rand`](https://github.com/0rand/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/tree/main-0rand), HEAD `192a23e`, fork CHANGELOG version **`v1.5.2`** (2026-12-20). Telemetry layer `9001`–`9007` is ported from this fork: `9001`, `9003`, `9004` from the fork layer; `9002`/`9006` rebased for TP=1/local sync; TP=2 follower/metrics listener `9005` skipped; `9007` carries TP=1 producer wiring from skipped TP=2 `9005`, including native/sidecar vision telemetry.
- **Other 0rand fork changes reviewed/adopted:** `SESSION_DISK=0|1` RAM-only NVMe toggle (also upstream 2× v1.6.1 #310), `SESSION_DISK_MIN`/`SESSION_DELTA`, `THINKING_BUDGET_LOW`/`THINKING_BUDGET_MEDIUM`, `LOOP_GUARD=1` config/launch wiring, separate `TF_METRICS_HOST/PORT` and `VISION_METRICS_HOST/PORT` listeners/keys, vision sidecar metrics listener, `VISION_ON_WORKER`/`VISION_IDLE_UNLOAD_S` defaults, and `eff_images`/`eff_bias_vl` vision-off gating. `THINKING_BUDGET_LOW`/`THINKING_BUDGET_MEDIUM` are also part of upstream MiaAI 2× v1.6.1 (engine patch `0106-server-0106-effort-budgets.patch`, PR #220), and `LOOP_GUARD` recipe wiring is likewise in upstream v1.6.1's Config & Tools batch (PRs #171/#182/#184/#204/#212/#233/#235); 0rand CREDITS credits `laidick` for `LOOP_GUARD=1` configuration. Current v1.6.1/0rand config wires only the low/medium budget pair; no separate single `THINKING_BUDGET` variable is wired. This TP=1 recipe adopts `SESSION_DISK`, `SESSION_DISK_MIN`, `SESSION_DELTA`, `THINKING_BUDGET_LOW`/`THINKING_BUDGET_MEDIUM`, `LOOP_GUARD`, plus existing `VISION_ON_WORKER`; separate metrics-listener/key wiring and sidecar-only vision metrics are not ported here.

### Ported PR and recipe changes

| Patch / change | Origin / PR | Modified? | Port note |
| --- | --- | --- | --- |
| `9008-dsv41-pr2-native-image-routing.patch` | MiaAI 1× PR #2 (`fix/tp1-native-vision-routing`, FelineStateMachine; `routing.patch`; backports MiaAI 2× `0081`) | Engine diff unmodified; non-image coverage adapted in `9016` | Clean apply; preserves PR #2 conditional `bias_vl` routing and prepared-key bias separation. |
| `9009-dsv41-pr9-vision-finish-bind-and-spans.patch` | MiaAI 1× PR #9 (crescit), `0103` (`75d0f7f8…`) | Modified | Manual `lane_rounds.Ask.images` addition due local `Progress` layout; includes PR #9 host tests. |
| `9010-dsv41-pr9-vision-routing-and-session-snapshots.patch` | MiaAI 1× PR #9, `0104` | Modified/rebased | Conflicts with PR #2 resolved in favor of conditional `bias_vl` and existing serve-knob duplicates; accepts KV snapshot/text-prefix routing and `imagesNative`. |
| `9011-dsv41-pr9-kv-release-before-admission.patch` | MiaAI 1× PR #9, `0105` | Unmodified | Clean apply (KV release before admission). |
| `9012-dsv41-pr9-kv-partial-page-reclaim.patch` | MiaAI 1× PR #9, `0106` | Modified | Restored `store.zig` `restoreRamSteal` export after reject conflict; accepts partial-tail reclaim/session changes. |
| `9013-dsv41-pr4-multimodal-prefix-kv-and-nvme-vision-cache.patch` | MiaAI 1× PR #4 (elliotxin), `multimodal.patch` / `0103-dsv41-multimodal-prefix-cache.patch` | Modified/rebased | Rebased on PR #9: optional `SlotVision.vrows`, cache ids/spans, probe ids, prefill/finish/tail bindings, telemetry `setRestoring` preserved, vision-native cache store wired. |
| `9014-dsv41-pr8-x3ld-epi-pd-knob.patch` | MiaAI 1× PR #8 (mayisme), engine `0105-dsv41-x3ld-epi-pd-knob.patch` (`a1312534…`) | Engine diff unmodified; recipe defaults adapted in `scripts/config.sh` | TP=1 recipe sets `L2PF=1`, `L2PF_PACE_GBPS=220`, `X3LD_EPI_PD=2`, forwards `TF_DSV41_X3LD_EPI_PD`; TP=2 pace fallback remains 150. |
| `9015-core-pr12-single-slot-graph-fingerprint-and-engram-send.patch` | MiaAI 1× PR #12 (Yearly1825), `keep-graph.patch` (`11a7b014…`) | Unmodified | Clean apply; streaming Wyhash graph fingerprint (beyond old 64-word cap), Engram send width, host regression. |
| `9016-dsv41-port-adaptations.patch` | Local adaptation (not an external PR) | New local patch | `plan.zig` skips unused `.ffn.gate.bias_vl` names when `image_bias=false`; updates PR #9 source test for PR #4 optional-vrows `t.f.vision = vr` binding. |
| `scripts/prefill_dtopk.py`, `scripts/test_prefill_dtopk.py`, `scripts/generate_assets.sh`, `scripts/config.sh` | MiaAI 1× PR #1 (`fix/long-prefill-dtopk`, amartinrojarvis) | Adapted/wired (not an engine patch file) | Adds unbounded `_dtopk` pairing after `aot-needs`; adds `index_bound` to `prepared_state`; unit tests pass 3/3. |
| `THINKING_BUDGET_LOW`, `THINKING_BUDGET_MEDIUM` recipe wiring | MiaAI 2× `v1.6.1` engine patch `0106-server-0106-effort-budgets.patch` (PR #220, NiloLemos); same recipe wiring in 0rand fork | Engine patch unmodified; recipe wiring adapted | `scripts/config.sh` defaults both to `0`; `start.sh` validates u32 (`0`–`4294967295`) and forwards `--thinking-budget-low`/`--thinking-budget-medium` only when non-zero. |
| `LOOP_GUARD` recipe wiring | MiaAI 2× `v1.6.1` Config & Tools batch (PRs #171/#182/#184/#204/#212/#233/#235); also 0rand fork (`laidick` credited for `LOOP_GUARD=1`) | Recipe wiring adapted | `scripts/config.sh` defaults `0`; `start.sh` validates `0|1` and forwards `--loop-guard` only for `1`. Engine flag wiring is present in `0106`; this is recipe wiring, not a standalone 0rand telemetry patch. |

Application order note: `9008`–`9016` are numbered after telemetry `9001`–`9007` so Docker's lexical glob applies all telemetry changes first, then these PR ports; all 141 patches were checked sequentially on a clean `83b5b7f1` checkout. PR #13 is intentionally not applied.

---

## Troubleshooting

- **`prepare.sh`: `MODEL_DIR does not exist`** — the EXL3 checkpoint is not downloaded by `prepare.sh`. Fetch it with the `hf download` line in [Quick Start](#quick-start) (or point `MODEL_DIR` at where it already is), then re-run `./scripts/prepare.sh`; finished steps are skipped.
- **Engram download: `PermissionError` under `~/.cache/huggingface/hub/.locks`** — an earlier container wrote that cache as root. Set `HF_CACHE` in `scripts/local.sh` to a directory you own (for example `HF_CACHE=$HOME/.cache/dsv41-hf`) and re-run `./scripts/prepare.sh`.
- **`start.sh`: `PoolDoesNotFit` after the weights load** — each rank checks `MemAvailable - pool - measured boot growth - SERVE_DIP_GIB >= FLOOR_HARD_GIB` and both ranks exit (code 70) when either fails; the failing rank's `error: kv:` line shows the numbers. First stop anything else holding memory on either Spark (another model server, also one with a Docker restart policy). If it still does not fit (for example with a desktop session on the head), lower `POOL_TOKENS` (e.g. `1048576`) or set `VISION_ON_WORKER=1` in `scripts/local.sh`. You can also cap graph memory growth with `GRAPH_FLOOR_GIB=3.5` and `GRAPHS_MAX=24`. Boot growth varies by about a GiB between launches, so treat the "largest that does" hint as approximate.
- **Single Spark (`TP=1`): OOM or `memguard` kills (`MemAvailable < 1.5 GiB`)** — first disable Vision with `VISION=0 ./start.sh restart` (reclaims `~1.0–1.5 GiB` immediately and removes all Vision spikes). If running `CONTEXT=1048576 POOL_TOKENS=1048576`, you can also fall back to `512K` (`+1.2 GiB` device RAM), verify no desktop/other containers are running, or set `DRAFTS=0` (`+~3.0 GiB`).
- **Single Spark (`TP=1`): `CUDA error: out of memory` in `dsv41-vision` (`cuDevicePrimaryCtxRetain`) with `3–5 GiB` free** — large sequential disk reads/uploads (e.g., `hf upload` or copying `100+ GiB` weights) can fragment Linux `zone Normal` so `0` order-9 (`2 MiB`) contiguous pages remain in `/proc/buddyinfo`. Because the `108–109 GiB` CUDA allocation is pinned, run `echo 1 | sudo tee /proc/sys/vm/compact_memory` **before** `./start.sh` (or reboot after big file transfers), and keep the default `VISION_PROXY=0` so `dsv41-vision` initializes cleanly alongside boot.
- **Single Spark (`TP=1`): `PREFILL_ROWS` AOT mismatch** — always change `PREFILL_ROWS` via `scripts/config.sh` / `scripts/local.sh` and let `./scripts/prepare-tp1.sh` rebuild the matching `assets-...-pf<N>` cubins; serving with a different `PREFILL_ROWS` than AOT preparation will fail `_kv_store` on long/vision prompts.

---

## Repository Layout

```text
start.sh, stop.sh                 start single-Spark TP=1 server and stop cleanly
scripts/config.sh                 all settings and defaults (TP=2 and TP=1 + spark-attic)
scripts/nodes.sh                  SSH worker helpers, CX7 dual-rail RoCE detection
scripts/prepare.sh, prepare-tp1.sh Docker build, weight sync, Engram packing, sm_121 AOT assets
scripts/generate_assets.sh        engram-token-map.bin, rope.bin, and Triton AOT cubin builder
scripts/prefill_dtopk.py          unbounded prefilled _dtopk twin generation (PR #1)
scripts/memguard.sh               OOM memory watchdog
zig/Dockerfile                    reproducible Zig 0.17.0 + CUDA sm_121 build
zig/patches-upstream/             141 patches (0001-0135 layer + selected clean fixes + 0rand telemetry 9001-9007 + PR ports 9008-9016) applied onto ashhart/TensorFold @ 83b5b7f1
coder/                            coding-oriented 1.74 bpw upgrade + 24 GiB ATS cold-alias path (init.sh, serve.sh, tools, README.md)
tools/vision/                     DeepSeek-V4.1 ViT+Aligner, video frames, and on-demand vision_proxy.py
tools/                            bench.py, validate.py, smoke.py, exact.py, needle.py
```

---

## License & Credits

- Recipe scripts and patches: Apache-2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
- Built on **[DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai)** (MIT), **[ExLlamaV3](https://github.com/turboderp-org/exllamav3)** by turboderp (MIT), **[TensorFold](https://github.com/ashhart/TensorFold)** by Ash Hart and contributors (Apache-2.0), and **[spark-attic](https://github.com/bertholomus/spark-attic)** by bertholomus. Full contributor list in [`CREDITS.md`](CREDITS.md).
