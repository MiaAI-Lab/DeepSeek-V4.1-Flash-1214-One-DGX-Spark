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

Serve **DeepSeek-V4.1-Flash-1214** (`EXL3 1.7.1`, `mul1` codebook) on a **single NVIDIA DGX Spark** (`1.55 bpw + DSpark + Native CUDA Vision`, TP=1, `./start.sh`) through an OpenAI & Anthropic-compatible API, using upstream [TensorFold](https://github.com/ashhart/TensorFold) (`dsv41-serve`) with GB10 optimization, memory, vision, tool-calling, and stability patches (`zig/patches-upstream/`) and [`spark-attic`](https://github.com/bertholomus/spark-attic) display-carveout support. *(For 2× DGX Spark `2.92 bpw` TP=2, see [DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks).)*

> [!CAUTION]
> **Single DGX Spark (`TP=1`) Users — You MUST Follow Every Host Setup Step!**
>
> Fitting `107.6 GiB` of weights + **DSpark** + **Native CUDA Vision** + **1M KV (4 slots)** inside a single `121.7 GiB` Linux-visible DGX Spark leaves **zero margin for skipped steps**. Before running `./start.sh`, you **MUST** complete every prerequisite in [Single-Spark Host Setup & Quick Start](#single-spark-host-setup--quick-start-for-new-users--fresh-install):
> 1. **Headless mode (`multi-user.target`)** — desktop/Xorg/Wayland/GDM disabled and rebooted.
> 2. **[`spark-attic`](https://github.com/bertholomus/spark-attic) installed & running** (`+2,044 MiB` display carveout) with `kho=off` in `/proc/cmdline`.
> 3. **Nothing else running on the Spark** — no other containers, LLMs, notebooks, browsers, IDEs, or background file transfers.
> 4. **One-time host tuning & memory compaction (`sudo ./scripts/setup-host-gb10.sh`)** — persists `vm.watermark_boost_factor=0`, `vm.swappiness=1`, `vm.compaction_proactiveness=0` and runs `drop_caches` + `compact_memory` (keeps post-boot `MemAvailable >= 5.0 GiB`, ensures clean `order-9+` 2 MiB pages, and prevents `kcompactd0` prefill stalls). On every launch, `./start.sh` also runs `DROP_CACHES=auto` and `COMPACT_MEMORY=auto` automatically when permitted.
>
> Skipping any of these steps will cause `PoolDoesNotFit` at boot, half-speed cold prefill, or OOM/`memguard` kills under load. **If you hit any memory, stability, or vision issues, disable Vision first with `VISION=0 ./start.sh restart` (or set `VISION=0` in `scripts/local.sh`);** you can also disable DSpark with `DRAFTS=0`.

- **API:** OpenAI-compatible & Anthropic Messages at `http://<head>:8888/v1` (thinking on/off, tool calling, HTTP/SSE logprobs, OpenAI `prediction` copy-drafting, 1214 `tokenize_prompt` control-token boundaries, **vision up to 50 images per request / 40,000 visual tokens**, DSpark speculative decoding).
- **Engine:** Upstream [ashhart/TensorFold](https://github.com/ashhart/TensorFold) (`83b5b7f1`, Zig 0.17.0, `sm_121`) + GB10 CUDA/Zig patches (`zig/patches-upstream/0001`–`0168`), multi-stage BuildKit image (`1ae9b1367760`), single container (`./start.sh`) with embedded native CUDA Vision — no Python sidecar required.
- **1× DGX Spark (TP=1):** `1.55 bpw + DSpark + Native Streaming BF16 CUDA Vision` (`108.5 GiB`, `98.8%` of 2× Spark benchmark accuracy), **full `1M` (`1,048,576`) default context & shared 5-bit MLA KV pool** (`PARALLEL=4`, `MAX_TOKENS=131072`; opt-in `KV_FP4=1` saves another `0.49 GiB`), **`2,043 / 2,044 MiB` `spark-attic` display carveout**, **`5.07 GiB` post-boot `MemAvailable` (`RssAnon 0.11 GiB` with `ENGINE_MALLOC_TUNING=1`)** and `0 MiB` idle Vision (no sidecar container).
- **Version:** Recipe **`v2.0.0`** ([`VERSION`](VERSION), [`CHANGELOG.md`](CHANGELOG.md)) on `main` / tag `v1214` serves **DeepSeek-V4.1-Flash-1214** (`mul1` EXL3); for the older **1017** checkpoint (`mcg` EXL3), use `git checkout v1017` (or branch `1017`).
- **One command:** `./start.sh` starts cleanly; `./start.sh restart` restarts; `./stop.sh` stops cleanly.

---

## Performance (1× DGX Spark · Out-of-the-Box Defaults · Patches `0001`–`0168`)

**All speeds below are achieved straight out of the box with `./start.sh` — zero custom flags or `scripts/local.sh` overrides required.**

Measured live on a clean solo **single NVIDIA DGX Spark** running pure default `./start.sh` (`tensorfold-dsv41:dsv41-mul1-tp1-1ae9b1367760`, `1.55 bpw + DSpark + Native CUDA Vision`, patches `0001`–`0168`, lossless FP8 1M KV `CONTEXT=1048576`, `POOL_TOKENS=1048576`, `KV_FP4=0`, `PREFILL_ROWS=2048`, `PREFILL_FAST=0`, `VISION=1`, `VISION_NATIVE=1`, `DRAFTS=1`, `EXPERT_TOPP=0.85`, `ENGRAM_CACHE=262144`, `GRAPHS_MAX=24`, `DRAFT_GRAPHS_MAX=16`, `ENGINE_MALLOC_TUNING=1`, `STREAM_LAZY=1`, `DROP_CACHES=auto`, `COMPACT_MEMORY=auto`, `ATTIC=auto` `spark-attic`):

### Decode — `DeepSeek-V4.1-Flash-1214` (Prose, `temp 1` · thinking on · `top_k 20`)

| Concurrency | Aggregate (tok/s) | Per-Stream (tok/s) | TTFT |
| ---: | ---: | ---: | ---: |
| **×1** | **55.5** | **55.5** | `386 ms` |
| **×2** | **71.1** | **37.9** | `548 ms` |
| **×3** | **88.8** | **30.4** | `494 ms` |
| **×4** | **103.8** | **28.6** | `1.01 s` |

### Cold Prefill — `DeepSeek-V4.1-Flash-1214` (`PREFILL_ROWS=2048`, lossless FP8 1M KV)

| Context | Prompt Tokens | Prefill (tok/s) | TTFT |
| ---: | ---: | ---: | ---: |
| **4k** | `4,115` | **2,319.7** | `2.09 s` |
| **8k** | `8,214` | **2,150.9** | `4.13 s` |
| **16k** | `16,399` | **2,663.2** | `6.47 s` |
| **32k** | `32,789` | **2,653.1** | `12.67 s` |
| **64k** | `65,555` | **2,499.3** | `26.54 s` |
| **128k** | `131,090` | **2,342.5** | `56.27 s` |
| **256k** | `262,164` | **2,057.2** | `127.75 s` |

*(Earlier `0001`–`0102` single-Spark baseline was `34.0 / 49.0 / 56.7 / 59.8 agg tok/s` prose decode and `2,058–2,145 tok/s` 4K–64K / `1,750 tok/s` 256K prefill — patches `0103`–`0168` + default GB10 memory hygiene deliver **+63% C=1 / +74% C=4 decode** and up to **+27% long-context prefill** with zero quality or KV loss. For 2× DGX Spark TP=2 reference numbers with `2.92 bpw`: Prose `×1 64.5 / ×2 91.8 / ×3 102.7 / ×4 117.9 agg tok/s`, Prefill `2,375.6–3,021.9 tok/s` across 2K–256K.)*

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
>    - Run `vm.watermark_boost_factor=0`, `vm.swappiness=1`, and `vm.compaction_proactiveness=0` (prevents spurious `~550 MiB` transient watermark drops, swap thrashing, and `kcompactd0` direct-compaction stalls that can cut cold prefill throughput in half when `MemAvailable` dips below `~5.0 GiB`) and `echo 1 | sudo tee /proc/sys/vm/compact_memory` **before** `./start.sh` (or reboot) after any large disk transfer so `zone Normal` has free 2 MiB (`order-9`) blocks.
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
| **Decode Prose (`T=1.0, top_k=20`, ×1 / ×4)** | **55.5 / 103.8 agg tok/s** *(0001–0168)* | 64.5 / 117.9 agg tok/s | `T=1.0`, thinking on, `top_k 20` |
| **Cold Prefill (16K / 64K / 128K / 256K)** | **2,663 / 2,499 / 2,343 / 2,057 tok/s** | 2,920 / 2,915 / 2,713 / 2,376 tok/s | `cached=0`, `PREFILL_ROWS=2048` |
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
- **Zero-code TP=1 knobs (`scripts/config.sh`):** `CONTEXT=1048576`, `POOL_TOKENS=1048576`, `MAX_TOKENS=131072`, `PAGED_ROPE=1`, `PAGED_ROPE_MIB=64`, `VISION_NATIVE=1`, `EX_STACKS=1` (`−0.65 GiB`), `ARENA=pack` (`1` contiguous mapping), `ROWS_CAP=24`, `PREFILL_ROWS=2048`, `STREAM_BUDGET_MIB=64`, `GRAPHS_MAX=24`, `GRAPH_FLOOR_GIB=2.0`, `DRAFT_GRAPHS_MAX=16`, `PROGRAMS_MAX=24`, `SESSION_RAM_MIB=32`, `SESSION_STAGING_MIB=16`, `L2PF=0`, `ENGRAM_CACHE=262144`, `ENGINE_MALLOC_TUNING=1`, `STREAM_LAZY=1`, `DROP_CACHES=auto`, `COMPACT_MEMORY=auto`.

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

### Single-Spark Host Setup & Quick Start (For New Users — Fresh Install)

1. **Make the Spark strictly headless (disable desktop / Xorg / GDM) and reboot:**
   ```bash
   sudo systemctl set-default multi-user.target
   sudo reboot
   ```
   Verify nothing else is running (no browsers, no other containers, no desktop session — `free -h` should show `~117–118 GiB` available before starting).
   *(To revert back to the graphical desktop later: `sudo systemctl set-default graphical.target && sudo systemctl add-wants graphical.target gdm.service && sudo systemctl start gdm`, or reboot after `set-default graphical.target`.)*
2. **Install and start [`bertholomus/spark-attic`](https://github.com/bertholomus/spark-attic) (REQUIRED):**
   Ensure `/run/spark-attic/attic.sock` and `/etc/spark-attic/key` are active (`+2,044 MiB` display carveout, auto-detected by `ATTIC=auto`; use `ATTIC=1` to fail fast if the daemon is missing). Confirm `kho=off` is in `/proc/cmdline`.
3. **Clone, run one-time GB10 host setup, and launch (exact copy-paste sequence):**
   ```bash
   git clone https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark.git
   cd DeepSeek-V4.1-Flash-1214-One-DGX-Spark

   # 1) One-time host tuning: persists GB10 sysctls, drops caches & compacts RAM, runs readiness check
   sudo ./scripts/setup-host-gb10.sh

   # 2) Build, download, pack Engram, compile sm_121 AOT cubins, and start (all automatic):
   ./start.sh
   # (Or for the DERISKED variant: DERISKED=1 ./start.sh)
   ```
   - **What `sudo ./scripts/setup-host-gb10.sh` does:** writes `/etc/sysctl.d/90-gb10-unified-memory.conf` (`vm.watermark_boost_factor=0`, `vm.swappiness=1`, `vm.compaction_proactiveness=0`), runs `sysctl --system`, drops page caches & compacts RAM when the server is stopped, and prints a readiness check (`multi-user.target`, `spark-attic`, `kho=off`, `MemAvailable`, `zone Normal order-9+`).
   - **What `./start.sh` does automatically on first run:** builds the multi-stage BuildKit Docker image (`tensorfold-dsv41:dsv41-mul1-tp1-1ae9b1367760`, `0001`–`0168`), auto-downloads `Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark` (`~109 GiB`, set `AUTO_DOWNLOAD=0` to disable), packs TP=1 Engram shards (`r0of1`), generates `engram-token-map.bin`, `rope.bin`, and `sm_121` Triton AOT cubins for `PREFILL_ROWS=2048`, runs pre-launch `DROP_CACHES=auto` + `COMPACT_MEMORY=auto`, launches the single container with `spark-attic`, and runs a live smoke test.
   - *(After downloading `~109 GiB` of weights + `~189 GiB` of Engram on a brand-new box, running `./stop.sh && sudo ./scripts/setup-host-gb10.sh && ./start.sh` or rebooting once ensures Linux `zone Normal` stays defragmented for full `2,057–2,663 tok/s` cold prefill immediately.)*
4. **Verify host health and server readiness:**
   ```bash
   ./scripts/setup-host-gb10.sh --check   # read-only GB10 readiness check (no sudo required)
   python3 tools/gb10_health.py           # MemAvailable, swappiness, compaction, order-9+, Xid/NVRM check
   ```

> [!IMPORTANT]
> **Having memory, stability, prefill-stall, or vision problems? Disable Vision first:**
> ```bash
> VISION=0 ./start.sh restart
> ```
> To make it persistent across restarts, add `VISION=0` to `scripts/local.sh`. This disables image encoding completely (`TF_DSV41_IMAGES=0`), removing transient encode spikes and giving extra unified-memory headroom.

5. **Optional — disable Vision, DSpark, or switch Vision backend / context size:**
   ```bash
   VISION=0 ./start.sh restart                       # text-only: disables Vision completely (recommended if hitting memory/stability/vision issues)
   VISION_NATIVE=0 ./start.sh restart                # use legacy Python dsv41-vision sidecar (adds video_url)
   KV_FP4=1 ./start.sh restart                       # 4-bit E2M1 MLA KV (+~0.49 GiB extra headroom at 1M)
   CONTEXT=524288 POOL_TOKENS=524288 ./start.sh restart   # 512K KV (+~0.9 GiB extra RAM)
   DRAFTS=0 ./start.sh restart                       # disable DSpark MTP weights (+~3.0 GiB RAM, ~29 tok/s C=1)
   VISION=0 DRAFTS=0 ./start.sh restart              # maximum headroom
   ```
   You can also persist any of these (`VISION=0`, `VISION_NATIVE=0`, `KV_FP4=1`, `DRAFTS=0`, `CONTEXT=524288`, `PAGED_ROPE_MIB=64`) in `scripts/local.sh`. For remote Vision with zero GPU/RAM impact on the serving Spark, set `VISION_ADDR=<lan-ip>:18950`.

---

## For Existing Users Updating to `v2.0.0` (`git pull`)

Every winning TP=1 speed & memory optimization from patches `0001`–`0168` (`PREFILL_ROWS=2048`, `ENGRAM_CACHE=262144`, `GRAPHS_MAX=24`, `DRAFT_GRAPHS_MAX=16`, `RG_TC=1`, `DENSE_W4=15`, `X3LD_EPI_PD=4`, `X3LD_EPI_SK=1`, `DRAFT_TOPK=1`, `COPY_R32=1`, `L39_PRUNE=1`, `SESSION_ASYNC=1`, `ENGINE_MALLOC_TUNING=1`, `STREAM_LAZY=1`, `DROP_CACHES=auto`, `COMPACT_MEMORY=auto`) is **already the out-of-the-box default** in `scripts/config.sh` while keeping 100% lossless FP8 1M KV and Native CUDA Vision defaults.

To upgrade an existing Spark and immediately get the full speeds (`2,057–2,663 tok/s` cold prefill across 4K–256K, `55.5 / 71.1 / 88.8 / 103.8 agg tok/s` decode):

```bash
./stop.sh
git pull
sudo ./scripts/setup-host-gb10.sh          # persists GB10 sysctls & compacts RAM while server is stopped
./start.sh                                 # (or ./start.sh restart) auto-rebuilds Docker image + AOT cubins & starts
```

Then verify your upgraded host:

```bash
./scripts/setup-host-gb10.sh --check
python3 tools/gb10_health.py
```

- **When does the Docker image rebuild automatically?** Both `./start.sh` and `./start.sh restart` hash `zig/patches-upstream/*.patch`, `zig/Dockerfile`, and `PREFILL_ROWS` via `image_hash()` / `prepared_state()`. Whenever `git pull` brings new patches or Dockerfile updates, `./start.sh` (when stopped) or `./start.sh restart` (when running) **automatically rebuilds the BuildKit image (`tensorfold-dsv41:dsv41-mul1-tp1-<hash>`) and refreshes any missing `sm_121` Triton AOT cubins** while reusing your existing EXL3 weights and packed Engram shards. *(You do NOT need a separate build command; if you normally set `PREPARE=0`, omit it on your first launch after `git pull`.)*
- **Check `scripts/local.sh` for stale overrides:** If you previously pinned `IMAGE=...`, `PREFILL_ROWS=1024`, `GRAPHS_MAX=6`, `DRAFT_GRAPHS_MAX=4`, `ENGRAM_CACHE=65536`, `ENGINE_MALLOC_TUNING=0`, or `STREAM_LAZY=0` in `scripts/local.sh`, remove those lines so the new defaults and automatic Docker rebuilds take effect (`start.sh` also emits a warning on launch if any of those limiting overrides are still set in `scripts/local.sh`).
- **Reset stale calibration cache if upgrading from an older or fragmented host:** The container writes calibration files as `root` under `~/.cache/dsv41-tensorfold/cache-*/calib/`. If you previously calibrated on a busy or fragmented host, clear them once while stopped so DSpark re-calibrates cleanly on the compacted host:
  ```bash
  sudo rm -f ~/.cache/dsv41-tensorfold/cache-*/calib/calib-zig-*.json
  ```
- **If you hit any memory pressure, stability, or vision problems after updating:** disable Vision first with `VISION=0 ./start.sh restart` (or add `VISION=0` to `scripts/local.sh`).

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
| `DERISKED` | `0` | `0` → [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark), `1` → [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-One-DGX-Spark`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-One-DGX-Spark) (auto-downloaded by `./start.sh` when missing/incomplete unless `AUTO_DOWNLOAD=0`; isolated caches + `SERVED_NAME=...-DERISKED`, reuses packed Engram shards) |
| `MODEL_DIR` | `~/models/hf/DeepSeek-V4.1-Flash-1214-One-DGX-Spark` | Local EXL3 `mul1` checkpoint directory (auto-selected from `DERISKED`; `...-DERISKED-One-DGX-Spark` when `DERISKED=1`) |
| `CONTEXT` | `1048576` | Max context window per stream (**native 1M**) |
| `POOL_TOKENS`, `KV_FP4` | `1048576`, `0` | **Total shared MLA KV pool (1M tokens)**: FP8 default (`1,790 B/tok`, `1.75 GiB`, `KV_SPLIT=0`); opt-in `KV_FP4=1` uses 4-bit E2M1 compressed MLA KV (`1,290 B/tok`, `1.26 GiB` at 1M; SWA stays FP8) |
| `PARALLEL` | `4` | Concurrent streams sharing the 1M KV pool |
| `SESSIONS`, `SESSION_SLOTS`, `SESSION_DISK`, `SESSION_ASYNC` | `1`, `1`, `1`, `1` | Prefix KV caching across all `PARALLEL` live slots (`32 MiB` RAM + `64 GiB` NVMe `/sessions`, async background NVMe writes with restore priority, multimodal prefixes past images); set `SESSION_DISK=0` for RAM-only sessions |
| `ENGINE_MALLOC_TUNING`, `STREAM_LAZY`, `DROP_CACHES`, `COMPACT_MEMORY` | `1`, `1`, `auto`, `auto` | Zero-rebuild GB10 memory reclaim & hygiene: glibc `MALLOC_ARENA_MAX=2`/128 KiB thresholds (`~1.0–1.4 GiB` host RAM reclaimed), lazy stream top-k scratch, best-effort pre-launch page-cache flush + `compact_memory` defrag (warns with copy-paste command if `order-9+ < 64`), and `vm.swappiness`/`vm.compaction_proactiveness` checks |
| `PREPARED_ONLY`, `PREPARED_READERS` | `0`, `1` | Fast warm-boot prepared digest cache; `PREPARED_ONLY=1` boots from verified `/prepared` images without raw shards; `PREPARED_READERS=4` enables multi-reader direct-IO loading |
| `ENGRAM_ASYNC`, `ENGRAM_IO_LANES`, `ENGRAM_IO_DEPTH` | `0`, `1`, `1024` | Opt-in persistent parked multi-lane `io_uring` Engram worker pool (`ENGRAM_ASYNC=1`) |
| `PREFILL_FAST` | `0` | Opt-in TP=1 prefill accelerator: `1` (bit-exact CUDA streaming index top-k `PF_IX=1`), `2` (adds `PF_TOPP=0.85` prefill expert pruning) |
| `VISION`, `VISION_NATIVE`, `VISION_MAX_IMAGES` | `1`, `1`, `50` | `VISION_NATIVE=1` runs the embedded streaming BF16 CUDA Vision encoder inside `dsv41-serve` (`0 MiB` idle, `175 MiB` transient freed, NVMe embedding cache in `/cache/vision`, up to 50 images / 40K visual tokens); set `VISION_NATIVE=0` for the legacy Python `dsv41-vision` sidecar (needed for `video_url`), or `VISION=0` to disable Vision |
| `DRAFTS` | `1` | DSpark speculative decoding (`DSPARK_WIDTH=5`, `DSPARK_NARROW=3`, `DS_COMPACT=1`, `MARKOV_FP8=1`, `MARKOV_FP4=1`, GPU device drafting with `top_k > 0`; opt-in `DS_COMPACT_ADAPT`, `Q_DECAY`, `DRAFT_TEMP_FLOOR`, `CED_FOLD`) |
| `COPY_DRAFTER`, `COPY_FIRST`, `PREDICTION`, `COPY_MAX_ROWS` | `1`, `1`, `1`, `48` | Priced suffix copy-drafting with lazy JSON-escaped shadow index, DSpark skip on copy hits, and adaptive OpenAI `prediction` support (`PREDICTION_MAX=65536`, `COPY_MAX_ROWS` up to 64 clamped to `ROWS_CAP`) |
| `EXPERT_TOPP` | `0.85` | MoE top-p expert pruning |
| `PF_DENSE_FP8` | `1` | Native `sm_121` FP8 Tensor Core (`QMMA.16832`) EXL3 `mul1` prefill |
| `THINKING`, `REASONING_EFFORT`, `THINKING_BUDGET_LOW`, `THINKING_BUDGET_MEDIUM` | `1`, `high`, `0`, `0` | Default reasoning mode and optional per-effort reasoning token caps (`0` = disabled) |
| `TEMPERATURE`, `TOP_P`, `TOP_K`, `MIN_P` | unset | Optional default sampling CLI flags forwarded to `tensorfold-dsv41 serve` |
| `TOOL_GRAMMAR`, `TOOL_NONE_GRAMMAR`, `TOOL_NAME_ALIAS` | `0`, `0`, `0` | Opt-in `tool_choice="auto"` grammar (`TOOL_GRAMMAR=1`), decode-time `tool_choice="none"` DSML suppression (`TOOL_NONE_GRAMMAR=1`), and unambiguous unoffered DSML tool-name aliasing (`TOOL_NAME_ALIAS=1`) |
| `LOOP_GUARD`, `LOOP_GUARD_STOP` | `0`, `0` | Built-in reasoning loop detector (`LOOP_GUARD=1` forces `</think>` to break loops; `LOOP_GUARD_STOP=1` ends the request immediately with a `reasoning_loop` error) |
| `ATTIC`, `ATTIC_MIB` | `auto`, `2044` | [`spark-attic`](https://github.com/bertholomus/spark-attic) display-carveout integration (`auto` enables when `/run/spark-attic/attic.sock` + `/etc/spark-attic/key` exist; holds KV + extra static buffers via patch `0080`) |
| `PAGED_ROPE`, `PAGED_ROPE_MIB`, `EX_STACKS`, `ARENA`, `PREFILL_ROWS`, `STREAM_BUDGET_MIB`, `ROWS_CAP`, `GRAPHS_MAX`, `GRAPH_FLOOR_GIB`, `DRAFT_GRAPHS_MAX`, `PROGRAMS_MAX`, `ENGRAM_CACHE` | `1`, `64`, `1`, `pack`, `2048`, `64`, `24`, `24`, `2.0`, `16`, `24`, `262144` | Single-Spark memory and performance defaults in `scripts/config.sh` (forwarded to both AOT prep and serving; `MAX_TOKENS=131072`, `SESSION_RAM_MIB=32`, `SESSION_STAGING_MIB=16`) |
| `FLOOR_GIB`, `FLOOR_HARD_GIB`, `SERVE_DIP_GIB`, `MEMGUARD_GIB` | `3.5`, `1.5`, `1.0`, `1.5` | Memory admission floors, serve-dip reserve, and hardened `memguard` watchdog (`LC_ALL=C`, pre-kill `/proc/meminfo` + top-RSS diagnostics, kill retry) |
| `HOST`, `PORT`, `SERVED_NAME`, `BUILD_JOBS` | `0.0.0.0`, `8888`, `DeepSeek-V4.1-Flash-1214`, `4` | API bind address, served model name, and native Docker build parallelism |

---

## Troubleshooting

- **Memory pressure, stability, or vision issues — disable Vision first (`VISION=0`)** — run `VISION=0 ./start.sh restart` (or add `VISION=0` to `scripts/local.sh`). This disables image encoding completely (`TF_DSV41_IMAGES=0`), eliminates transient Vision GPU/host spikes (or `~1.0–1.5 GiB` if using the legacy Python sidecar `VISION_NATIVE=0`), and is the fastest way to isolate memory or stability issues.
- **Slow cold prefill (`~1,000–1,400 tok/s` instead of `2,057–2,663 tok/s`) or `MemAvailable < 5.0 GiB`** — Linux `zone Normal` fragmentation (`order-9+ < 64` in `/proc/buddyinfo`) or default `vm.swappiness`/`vm.compaction_proactiveness` causes `kcompactd0` and `NVRM _memdescAllocInternal` stalls. Stop other containers/services, run `./stop.sh && sudo ./scripts/setup-host-gb10.sh && ./start.sh` (or reboot once), check `./scripts/setup-host-gb10.sh --check` and `python3 tools/gb10_health.py`, and clear any stale calibration files (`sudo rm -f ~/.cache/dsv41-tensorfold/cache-*/calib/calib-zig-*.json`) before restarting. If background services must stay running on the Spark, free headroom with `VISION=0 ./start.sh restart`, `KV_FP4=1`, or `POOL_TOKENS=524288`.
- **`prepare-tp1.sh`: `MODEL_DIR does not exist`** — by default `./start.sh` auto-downloads the checkpoint via `hf download`; if you set `AUTO_DOWNLOAD=0`, download it manually or point `MODEL_DIR` at an existing directory, then re-run `./scripts/prepare-tp1.sh` (finished steps are skipped).
- **Engram download: `PermissionError` under `~/.cache/huggingface/hub/.locks`** — an earlier container wrote that cache as root. Set `HF_CACHE` in `scripts/local.sh` to a directory you own (for example `HF_CACHE=$HOME/.cache/dsv41-hf`) and re-run `./scripts/prepare-tp1.sh`.
- **`start.sh`: `PoolDoesNotFit` after the weights load** — the engine checks `MemAvailable - pool - measured boot growth - SERVE_DIP_GIB >= FLOOR_HARD_GIB` and exits (code 70) when it fails; the `error: kv:` line shows the numbers. First stop anything else holding memory on the Spark (desktop/GDM, another model server, or Docker containers with restart policies). If it still does not fit, disable Vision (`VISION=0`), lower `POOL_TOKENS` (e.g. `524288`), enable `KV_FP4=1`, or cap graph memory growth with `GRAPH_FLOOR_GIB=3.5` and `GRAPHS_MAX=6`.
- **OOM or `memguard` kills (`MemAvailable < 1.5 GiB`)** — first disable Vision with `VISION=0 ./start.sh restart` (or set `VISION=0` in `scripts/local.sh`). If running `CONTEXT=1048576 POOL_TOKENS=1048576`, you can also enable `KV_FP4=1` (`+0.49 GiB`), fall back to `512K` (`+0.9 GiB`), verify no desktop/other containers are running, or set `DRAFTS=0` (`+~3.0 GiB`).
- **`CUDA error: out of memory` in `dsv41-vision` (`cuDevicePrimaryCtxRetain`) with `3–5 GiB` free** — large sequential disk reads/uploads (e.g., `hf upload` or copying `100+ GiB` weights) can fragment Linux `zone Normal` so `0` order-9 (`2 MiB`) contiguous pages remain in `/proc/buddyinfo`. Because the `108–109 GiB` CUDA allocation is pinned, run `./stop.sh && sudo ./scripts/setup-host-gb10.sh && ./start.sh` (or reboot after big file transfers), keep the default `VISION_NATIVE=1`, or disable Vision (`VISION=0`).
- **`MissingTritonVariant` for `_dtopk` on long prompts** — a short final prefill segment may use `_dtopk` even with bounded decode (`INDEX_BOUND=1`). After updating, run `./start.sh restart` with your usual settings; automatic preparation refreshes the Triton assets once and reuses existing cubins (use `PREPARE=1` for this restart if you normally set `PREPARE=0`).
- **`PREFILL_ROWS` AOT mismatch** — always change `PREFILL_ROWS` via `scripts/config.sh` / `scripts/local.sh` and let `./scripts/prepare-tp1.sh` rebuild the matching `assets-...-pf<N>` cubins; serving with a different `PREFILL_ROWS` than AOT preparation will fail `_kv_store` on long/vision prompts.

---

## Repository Layout

```text
VERSION                           current recipe semver (printed in start.sh banner)
start.sh, stop.sh                 start single-Spark TP=1 server and stop cleanly
scripts/config.sh                 all settings and defaults (TP=1 + spark-attic)
scripts/setup-host-gb10.sh        idempotent GB10 sysctl/defrag host setup & --check readiness probe
scripts/prepare-tp1.sh            Docker build, weight sync, Engram packing, sm_121 AOT assets
scripts/generate_assets.sh        engram-token-map.bin, rope.bin, and Triton AOT cubin builder
scripts/prefill_dtopk.py          completes missing _dtopk AOT variants under INDEX_BOUND=1
scripts/memguard.sh               hardened OOM memory watchdog (LC_ALL=C, pre-kill meminfo + RSS, retry)
zig/Dockerfile                    multi-stage BuildKit Zig 0.17.0 + CUDA sm_121 build (cached rebuilds)
zig/patches-upstream/             engine patches applied onto ashhart/TensorFold @ 83b5b7f1
tools/vision/                     DeepSeek-V4.1 ViT+Aligner, video frames, and on-demand vision_proxy.py
tools/                            bench.py, validate.py, vision_order.py, gb10_health.py, parity_ood_check.py, dsml_guard.py, prefix_lanes.py, concurrent_check.py, smoke.py, exact.py, needle.py
```

---

## License & Credits

- Recipe scripts and patches: Apache-2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
- **Core Upstream Foundations:** Built on **[DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai)** (MIT), **[ExLlamaV3](https://github.com/turboderp-org/exllamav3)** by **turboderp ([`@turboderp`](https://github.com/turboderp))** (MIT), **[TensorFold](https://github.com/ashhart/TensorFold)** by **Ash Hart ([`@ashhart`](https://github.com/ashhart))** and TensorFold contributors (Apache-2.0), **[`spark-attic`](https://github.com/bertholomus/spark-attic)** by **[`@bertholomus`](https://github.com/bertholomus)** (GB10 display-carveout lending daemon making 1M KV + DSpark + Vision fit on one Spark), and **[`@jayleaton`](https://github.com/jayleaton)** (EXL3 Triton AOT / RoPE asset tooling).
- **One-DGX-Spark Community PRs & Issue Reports (`v2.0.0`):**
  - **[`@amartinrojarvis`](https://github.com/amartinrojarvis)** (PR `#1`: `scripts/prefill_dtopk.py` long-prefill `_dtopk` AOT completion), **[`@FelineStateMachine`](https://github.com/FelineStateMachine)** (PR `#2`: native CUDA image routing backport `0122` & `validate.py --vision-order`), **[`@elliotxin`](https://github.com/elliotxin)** (PR `#4`: multimodal prefix KV caching past images & zero-RAM NVMe vision cache `0126`), **[`@crescit`](https://github.com/crescit)** (PR `#9`: stepped-prefill CUDA vision span preservation `0123` & long-context KV pool admission / partial-page reclaim `0124`–`0125`), and **[`@Yearly1825`](https://github.com/Yearly1825)** (Issue `#6` & PR `#12`: single-slot CUDA decode graph Xid 31 / `f.send` relocation fix `0121`).
  - Issue reports & verification: **[`@sausin`](https://github.com/sausin)** (`#3` single-Spark docs cleanup), **[`@larryliu985`](https://github.com/larryliu985)** (`#7` thinking-loop report → `LOOP_GUARD` / `LOOP_GUARD_STOP`), **[`@mlau-rgb`](https://github.com/mlau-rgb)** (`#10` long connector tool names `0130`), **[`@CG-8663`](https://github.com/CG-8663)** (`#11` independent single-Spark reproduction logs & benchmark feedback), **[`@markxmayer`](https://github.com/markxmayer)** (`#14` DSML recovery port verification `0127`–`0129`), and **[`@ecommuter`](https://github.com/ecommuter)** (`#16` desktop reversal docs).
- **Ported `2x-DGX-Sparks` (`v1.4.1`–`v1.7.2`) Engine, BuildKit & Tooling Contributors (`0079`, `0122`, `0127`–`0129`, `0132`–`0168`):**
  - **[`@lxman`](https://github.com/lxman)** (`tool_choice="none"` KV reuse & DSML stripping `0132`/`0135`, nested DSML `0129`, forced tool grammar `$defs`/order `0134`, XML `<` preservation `0140`, `auto` + `response_format` `0142`, `TOOL_NAME_ALIAS` `0143`, `deliverReady` `0151`, `forgetDamaged` `0152`, `PREPARED_ONLY` `0155`, `TOOL_GRAMMAR` & `SESSION_DISK=0`), **colum ([`@volfco`](https://github.com/volfco))** (chat role memo & opener cache `0138`, `prompt_memo` with vision `0139`, `PREFILL_OWE_ALONE=0` `0151`, full-disk & async NVMe sessions `0154`, `prediction` capability `0157`, GPU `top_k` drafting `0159`, JSON-escaped copy shadow index `0160`, bit-exact `lin2` `M=17..64` `0161`), **[`@npushkarev`](https://github.com/npushkarev)** (`TOOL_NONE_GRAMMAR` `0141`, DSML auto-grammar & ASCII recovery `0144`, per-stream `PfdFp8Scratch` `0147`, bounded Engram `io_uring` waits `0150`, `C=1` decode turbo `0159`, `LOOP_GUARD_STOP`), **Matias ([`@matias-casal`](https://github.com/matias-casal))** (bounded host program caches `0079`, native CUDA image routing `0122`, `tools/prefix_lanes.py`, `tools/cache_usage.py`, `vision_order.py --reuse`, and `bench.py` / `prefill_yield_check.py` / `prefix_fanout.py` fixes), **[`@totallyareaa`](https://github.com/totallyareaa)** (TP=1-safe opt-in `PREFILL_FAST=1|2` CUDA streaming `ix_pf` `0166` & `PF_TOPP` `0167`), **[`@krunkosaurus`](https://github.com/krunkosaurus)** (`0128`, SSE pacing burst/boundary preservation `0133`, idle chat LRU recency `0148`, `PREFILL_OLDEST_PCT` `0157`, `memguard.sh` `LC_ALL=C`, `tools/vision_order.py`, `tools/concurrent_check.py`), **[`@hackenschere`](https://github.com/hackenschere)** (prefill GPU billing `0151`, graph-capture failure backoff `0153`), **Robert Wojciechowski ([`@wojo`](https://github.com/wojo) / [`@rwojo`](https://x.com/rwojo))** (`PlainBlas` per-stream workspaces & deferred mHC await `0145`), **Maciej Kowalik ([`@koniaik`](https://github.com/koniaik))** (top-k `MAXEPT` `0149`, rotated `dense3` LIN2 guard `0158`, `anthropiccheck.py` auth fix), **[`@NiloLemos`](https://github.com/NiloLemos)** (`--thinking-budget-low`/`-medium` `0144`), **[`@m4rcde`](https://github.com/m4rcde)** (`engramSource()` fix `0146`), **[`@olivierzach`](https://github.com/olivierzach)** (replay disconnect cancel `0151`), **[`@alessio-ds`](https://github.com/alessio-ds)** (`600 s` body deadline `0133`), **[`@plotarmordev`](https://github.com/plotarmordev)** (unoffered DSML parsing `0137`), **PLI Labs ([`@ProprietaryLegal`](https://github.com/ProprietaryLegal))** (`PREPARED_READERS` `0155`), **[`@christiantakle`](https://github.com/christiantakle)** & **Glen Workman ([`@sgtworkman`](https://github.com/sgtworkman))** (multi-stage BuildKit `zig/Dockerfile` & `BUILD_JOBS`), **[`@jensenloke`](https://github.com/jensenloke)** (`tools/dsml_guard.py`), **[`@laidick`](https://github.com/laidick)** (`LOOP_GUARD=1` & v1017 vision/cut-in lineage), and **Mykhailo Tamarin ([`@MykhailoTamarin`](https://github.com/MykhailoTamarin))** (foundational v1017/2× lineage: RDMA idle back-off & EAQ v1.1).
- **Clean-Room Inspirations & Sister-Recipe Ports:**
  - **[WARMIND](https://github.com/jcartu/WARMIND)** by **Joshua Cartu ([`@jcartu`](https://github.com/jcartu))** (MIT): clean-room TensorFold implementations of `tools/gb10_health.py` (`--gb10-health`, `DROP_CACHES` / `vm.swappiness`), `tools/parity_ood_check.py` (`OOD-15`), and opt-in `KV_FP4=1` 4-bit E2M1 MLA compressed KV (`0165`).
  - **[`aliasocracy`](https://huggingface.co/aliasocracy/WARMIND-1214-BVT33-PAIR8K-DUO-v4.0-Flare-GB10-TP2)**, **[`NVIDIA/hyperflare-inference#1351`](https://github.com/NVIDIA/hyperflare-inference)** (Ted / `Backroads4Me` & `el8`), and **[`local-inference-lab/hyperflare-recipes#839`](https://github.com/local-inference-lab/hyperflare-recipes)** (`Aspect05`): clean-room design inspiration for opt-in `ENGRAM_ASYNC=1` persistent parked multi-lane `io_uring` Engram workers (`0156`) and exact FP4/FP8 KV pool sizing guardrails.
  - **[`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4)** by **Pico (Patrick Moorhead, [`@Picom-code`](https://github.com/Picom-code))** and **[`blaesus/dsgx10`](https://github.com/blaesus/dsgx10)** by **Andy Shu ([`@blaesus`](https://github.com/blaesus))** (MIT), **[`@Suoriks`](https://github.com/Suoriks)** (`tools/vision/jpeg_recovery.py`, MIT), and **Christopher Owen ([`@christopherowen`](https://github.com/christopherowen))** (`scripts/fleet-doctor.py` concepts inspired by [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f)).
- Full contributor and tool breakdown in [`CREDITS.md`](CREDITS.md).
