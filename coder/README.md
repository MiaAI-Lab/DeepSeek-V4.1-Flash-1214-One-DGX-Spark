# coder12g — coding-oriented 1.74 bpw upgrade + 24 GiB ATS cold-expert alias

This directory changes the stock Mia-AI One-Spark server in two linked ways:

- **ATS cold-expert alias (memory-mapped file):** `~/.cache/dsv41-tf/alias-coder12g-24g`
  holds `experts.bin`, a 24.000 GiB read-only side file of cold routed-expert
  `.trellis` tensors. Patch `0103` maps it with
  `mmap(MAP_SHARED|PROT_READ)` on GB10 ATS (`TF_DSV41_ATS_ALIAS=/ats`); cold
  experts therefore stay in the mapped host/ATS file instead of the GPU arena.
  Scales, k2, shared experts, and MTP remain resident.
- **Precision upgrade 1.55 → ~1.74 bpw:** the reclaimed room is paired with a
  **12 GiB side shard** of higher-precision experts from
  [`jayleaton/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw`](https://huggingface.co/jayleaton/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw)
  (revision `41c972505348cffc34892f03d19af5aa9225d496`). Starting from the stock
  `DERISKED=0` 1.55 bpw base pack, routed bpw rises from **1.5499 trellis-only /
  1.5600 incl. scales** to **1.7395 trellis-only / 1.7496 incl. scales** (~**1.74 bpw**).
- **Coding-oriented selection:** the shipped selection is traffic-weighted for
  coding traffic — route statistics choose the hottest expert groups first, and
  cold experts are excluded so the upgrade and alias sets do not overlap. You can
  also build your own selection from your own traffic (see below).

## Quick start

Prerequisites: `hf` CLI (`curl -LsSf https://hf.co/cli/install.sh | bash -s` or
`pip install -U huggingface_hub`), `python3`, and `numpy`.

From the repository root:

```bash
bash coder/init.sh       # idempotent: downloads/prebuilds only what is missing
bash coder/serve.sh      # default: coder12g + 24 GiB alias (Vision + DSpark on)
```

`coder/init.sh`:

1. **Base pack** (`$HOME/models/hf/DeepSeek-V4.1-Flash-1214-One-DGX-Spark`) — checks
   `config.json`, `tokenizer.json`, `model.safetensors.index.json`, and every
   indexed shard; downloads from `Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark`
   (~109 GiB) only if incomplete; otherwise skips the download.
2. **Jayleaton source model** (`$HOME/.cache/huggingface/hub/models--jayleaton--DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw/snapshots/41c972505348cffc34892f03d19af5aa9225d496`)
   — checks the local copy and skips the download when complete. If missing, it
   downloads the **whole model** (~155 GiB, resumable) rather than trying to pick
   individual shards: the default selection needs all 40 layer shards (~144.9 GiB),
   so the shard-only saving is only ~10 GiB and the full model also supports custom
   selections.
3. **`coder12g` pack** (`$HOME/models/hf/DeepSeek-V4.1-Flash-1214-One-DGX-Spark-coder12g`)
   — builds the base pack plus `upgrade-00001.safetensors` if the pack is absent;
   skips if complete. If an incomplete pack directory already exists, it stops with
   a message to remove it before rebuilding.
4. **24 GiB cold alias** (`$HOME/.cache/dsv41-tf/alias-coder12g-24g`) — builds
   `experts.bin` + `manifest.json` if absent; skips if complete. If an incomplete
   alias directory exists, it stops with a message to remove it before rebuilding.
5. Prints the ready message; run `bash coder/serve.sh`.

Useful overrides: `BASE_PACK`, `SOURCE_DIR`, `CODER_PACK`, `ALIAS_DIR`,
`SELECTION`, `STATS`, `BUDGET_GIB`, `ROWS`. `coder/init.sh` builds the default
`coder12g` + 24 GiB pair only; build the `coder8192` fallback separately if needed.

## What is built

- **Default upgrade pack:** `~/models/hf/DeepSeek-V4.1-Flash-1214-One-DGX-Spark-coder12g`
  - base `1.55 bpw` 1214 pack + `upgrade-00001.safetensors` side shard
  - 2,640 expert groups, 31,112 tensors, logical routed-trellis **+12.000 GiB**
    (side shard 30,796.3 MiB / 30.07 GiB physical), all 40 layers covered
  - **routed bpw:** **1.7395 trellis-only (1.7496 incl. `.suh`/`.svh`)**
    vs base **1.5499 / 1.5600** (+0.1896 bpw)
  - selection: `coder/bench/coder12g_selection.json` (excludes the 16 GiB cold set)
  - alternate pack: `...-coder8192` (+8 GiB, 1.6763/1.6864 bpw, 16 GiB alias;
    **fastest short prompts**)
  - DSpark/MTP, dense/attention, vision and embedding are unchanged/resident
- **Default cold alias:** `~/.cache/dsv41-tf/alias-coder12g-24g`
  - `experts.bin` **24.000 GiB**, **12,987** `.trellis` tensors, **4,329** cold
    experts, 64-byte aligned, all 40 layers, **0 overlap** with coder12g upgrades
  - resident main experts: 11,031 / 15,360 (71.8 %), plus 384 MTP + 40 shared
  - **compatible 16 GiB alias:** `~/.cache/dsv41-tf/alias-coder8192`
    (2,968 experts, 8,904 tensors, resident 12,392 / 15,360; used by
    coder8192/coder12g/base and available via `--alias16`)
- **TensorFold patch:** `zig/patches-upstream/0103-dsv41-ats-cold-alias-and-route-stats.patch`
  - `TF_DSV41_ATS_ALIAS=<dir>` maps cold `.trellis` tensors with
    `mmap(MAP_SHARED|PROT_READ)` and points per-expert tables at host addresses
    on GB10 ATS; hot trellis bytes stay packed on device. Scales/k2/shared stay
    resident. Alias manifest digest is part of the prepared-cache key.
  - `TF_DSV41_ROUTE_STATS=<file>` captures per-layer routed-expert counts/token
    counts in eager mode (`GRAPHS=0 DRAFTS=0`, stop cleanly to flush).

## How the selections were made

The shipped selection is for the **coding workload**. `coder/route_stats/route_stats.json`
records the routing histogram captured with patch `0103` (45 sequences, 309,802
feed tokens, 313,199 tokens/layer L0–19 and 9,157 for L20–39, 38,556,605 routed
picks). Let `p_e(layer, expert) = counts[layer][expert] / tokens[layer]`.

### 1. Upgrade selection (`select_upgrade.py`)

For each expert group, with trellis bit widths `ka = base trellis_shape[-1] / 16`
and `kb = source trellis_shape[-1] / 16`:

```text
score(group) = p_e(layer, expert) * Σ_proj (2^-ka - 2^-kb)
cost(group)  = Σ(bytes_source - bytes_base) over upgraded trellis tensors
```

- Candidate projections are `w1`, `w2`, `w3` with `ka < kb <= max_bits` (`5.0`).
- One best-scoring group per layer is chosen first for 40/40 coverage, then the
  remaining global score order fills the budget (`--budget-gib 12`).
- Whole expert groups (`w1+w2+w3`) and their companions (`.trellis`, `.suh`,
  `.svh`, `.mul1`) are upgraded together; cold experts are excluded so the
  16 GiB cold set stays compatible.
- Result: **2,640 groups / 31,112 tensors / 12.000 GiB spent**, raising routed
  trellis-only bpw from **1.5499 → 1.7395** (1.7496 incl. scales).

If no route stats are supplied, `select_upgrade.py` falls back to per-layer
router-row L2 norm as an importance prior; route statistics are recommended for
a coding-focused selection.

### 2. Cold-expert selection (`ats_build_cold.py`)

For each routed expert, the probability it is touched within `rows = 7` decode
steps is:

```text
q_e = 1 - (1 - p_e)^rows
```

- Candidates are sorted coldest-first by `q_e` (then probability, layer, expert),
  and cold experts' `.trellis` tensors are selected into the side file until the
  24 GiB budget is reached (64-byte aligned).
- The build excludes experts already upgraded in `coder12g_selection.json`, so
  the default sets have **0 overlap**.
- Result: **4,329 cold experts / 12,987 tensors / 24.000 GiB**, leaving
  **11,031 / 15,360 (71.8 %)** resident main experts; MTP (384) and shared (40)
  experts stay resident. The 16 GiB alias selects 2,968 experts (19.3 %) /
  8,904 tensors and is compatible with `coder8192`, `coder12g`, and base.
- The alias file is read-only and memory-mapped (`MAP_SHARED|PROT_READ`), so cold
  trellis bytes come from the mapped host/ATS file rather than GPU-resident
  copies; hot upgrades stay resident.

### Make your own selection

Use your own coding traffic, source bits, or budgets:

```bash
# 1. Capture route stats for your workload (eager mode; stop cleanly to flush)
ROUTE_STATS_DIR=$PWD/coder/route_stats GRAPHS=0 DRAFTS=0 \
  MODEL_DIR=$HOME/models/hf/DeepSeek-V4.1-Flash-1214-One-DGX-Spark \
  ./start.sh restart
CORPUS=/path/to/your/code.jsonl python3 coder/tools/feed_route_stats.py
./stop.sh

# 2. Choose upgrades with your stats/source/budget (pass --cold to exclude a cold set)
python3 coder/tools/select_upgrade.py \
  --base "$HOME/models/hf/DeepSeek-V4.1-Flash-1214-One-DGX-Spark" \
  --source "$HOME/.cache/huggingface/hub/models--jayleaton--DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw/snapshots/41c972505348cffc34892f03d19af5aa9225d496" \
  --stats coder/route_stats/route_stats.json --budget-gib 12 \
  --out coder/bench/my_selection.json
python3 coder/tools/build_upgrade.py coder/bench/my_selection.json \
  "$HOME/models/hf/DeepSeek-V4.1-Flash-1214-One-DGX-Spark-mycoder"

# 3. Build the matching cold alias, excluding upgraded experts
python3 coder/tools/ats_build_cold.py \
  --model-dir "$HOME/models/hf/DeepSeek-V4.1-Flash-1214-One-DGX-Spark-mycoder" \
  --out "$HOME/.cache/dsv41-tf/alias-mycoder-24g" \
  --select-stats coder/route_stats/route_stats.json --budget-gib 24 --rows 7 \
  --exclude-upgrades coder/bench/my_selection.json

# 4. Serve your pair
MODEL_DIR=$HOME/models/hf/DeepSeek-V4.1-Flash-1214-One-DGX-Spark-mycoder \
ATS_ALIAS_DIR=$HOME/.cache/dsv41-tf/alias-mycoder-24g \
bash coder/serve.sh
```

To change the cold-offload budget, use a different `--budget-gib` (e.g. 16 or
24). `coder/tools/ats_build_cold.py` also supports `--norm-fallback` when route
stats are unavailable, and `--experts-json` for an explicit expert list.

## Serving

```bash
bash coder/serve.sh                 # default: coder12g + 24 GiB alias (Vision+DSpark on)
bash coder/serve.sh --coder8192     # 8 GiB upgrade + 16 GiB alias (fastest short prompts)
bash coder/serve.sh --base          # base pack + 16 GiB alias
bash coder/serve.sh --alias24       # force 24 GiB alias
bash coder/serve.sh --alias16       # force 16 GiB alias
NO_ALIAS=1 bash coder/serve.sh --base  # alias disabled
DRY_RUN=1 bash coder/serve.sh        # print launch
```

`coder/serve.sh` sets `MODEL_DIR` and `ATS_ALIAS_DIR`; `start.sh` mounts the alias
read-only at `/ats` and passes `TF_DSV41_ATS_ALIAS=/ats`. The prepared-cache key
includes the alias manifest digest, so each alias prepares its own hot-expert
cache on first launch.

## Key results (single DGX Spark, TP=1, default DSpark+Vision+alias)

| config | device arena | 300K prefill | MC50 both shifts | MMLU-Pro full mean |
|---|---:|---:|---:|---:|
| coder8192 + 16 GiB | 102.54 GiB | 167.29 s, 1,717.6 tok/s | 132.4 s | 54.98 % (276/502) |
| **coder12g + 24 GiB** | **98.54 GiB** | **178.40 s, 1,610.5 tok/s** | **288.2 s** | **56.77 % (285/502)** |

- At 12 GiB, 24 GiB is the best of the 16/20/24/28 GiB aliases on short prompts
  (~11 % faster MC50 than 16 GiB; ~2.5 % slower prefill). Larger aliases hurt
  once the page cache already holds most of the working set.
- Full details and sweep caveats: `coder/bench/CODER.md`.
- The intermediate 10 GiB and 14 GiB packs from the sweep were removed (10 GiB
  did not beat 8 GiB on full-pair quality; 14 GiB was much slower for +0.4
  shift0 points). Old ds41 directory is 4.1-1017 (different model), untouched.

## Build from scratch (reference)

```bash
# 12 GiB total logical upgrade from 2.25 bpw, excluding an existing 16 GiB cold set
python3 coder/tools/select_upgrade.py --stats coder/route_stats/route_stats.json \
  --cold "$HOME/.cache/dsv41-tf/alias-coder8192/selection.json" \
  --budget-gib 12 --out coder/bench/coder12g_selection.json
python3 coder/tools/build_upgrade.py coder/bench/coder12g_selection.json \
  "$HOME/models/hf/DeepSeek-V4.1-Flash-1214-One-DGX-Spark-coder12g"

# matching 24 GiB cold alias, excluding coder12g upgraded groups
python3 coder/tools/ats_build_cold.py \
  --model-dir "$HOME/models/hf/DeepSeek-V4.1-Flash-1214-One-DGX-Spark-coder12g" \
  --out "$HOME/.cache/dsv41-tf/alias-coder12g-24g" \
  --select-stats coder/route_stats/route_stats.json --budget-gib 24 --rows 7 \
  --exclude-upgrades coder/bench/coder12g_selection.json
```

To recapture routing stats and rebuild the 16 GiB cold set:

```bash
# 1. serve base with route stats capture (eager windows only)
ROUTE_STATS_DIR=$PWD/coder/route_stats GRAPHS=0 DRAFTS=0 \
  MODEL_DIR=$HOME/models/hf/DeepSeek-V4.1-Flash-1214-One-DGX-Spark \
  ./start.sh restart
# 2. replay representative coding traffic
CORPUS=/path/to/your/code.jsonl python3 coder/tools/feed_route_stats.py
./stop.sh
# 3. build 16 GiB cold alias (exclude upgrades)
python3 coder/tools/ats_build_cold.py \
  --model-dir "$HOME/models/hf/DeepSeek-V4.1-Flash-1214-One-DGX-Spark-coder12g" \
  --out "$HOME/.cache/dsv41-tf/alias-coder8192" \
  --select-stats coder/route_stats/route_stats.json --budget-gib 16 --rows 7 \
  --exclude-upgrades coder/bench/coder12g_selection.json
```

`feed_route_stats.py` uses `CORPUS` (comma-separated JSONL files) when set;
without it, it falls back to the original ds41 ref/long corpora.

## Verification done

- Host tests (patched tree + 0103): `test-dsv41-cuda-host` 550/550 pass; full
  `compile-dsv41-server` succeeds.
- Route stats: 45 sequences, 309,802 feed tokens (313,199 tokens/layer L0–19,
  9,157 L20–39); 38,556,605 routed picks.
- Pack/manifest checks: 192,506 index tensors; coder12g selection 2,640 groups,
  0 cold/upgrade overlap; alias24 4,329 experts / 12,987 tensors match coder12g
  dtype/shape/length, 64-byte aligned.
- Full MMLU-Pro (251×2, logprob MC): coder8192 54.98 %, coder12g 56.77 %.
- Pending: token-exact parity with alias on vs off on the same pack (routing
  precision is unchanged; alias only changes storage location).
