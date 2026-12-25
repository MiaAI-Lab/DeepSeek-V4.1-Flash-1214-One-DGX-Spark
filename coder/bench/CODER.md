# 1214 traffic-weighted upgrades + ATS cold alias

Default now: **12 GiB upgrade (`coder12g`) + 24 GiB cold alias**
(`alias-coder12g-24g`), base `1.55 bpw`
`DeepSeek-V4.1-Flash-1214-One-DGX-Spark`, upgrade source `2.25 bpw`
`jayleaton/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw` (`41c97250...`).
`coder8192` (+8 GiB, 16 GiB alias) is the fastest fallback.

## Routing histogram

`TF_DSV41_ROUTE_STATS=/route_stats/route_stats.json` (patch `0103`) on the base
pack, eager (`DRAFTS=0 VISION=0 GRAPHS=0`), replaying `ds41` ref + long corpora
(45 sequences, 309,802 feed tokens; 313,199 tokens/layer for L0-19 and 9,157 for
L20-39 due CED replay; 38,556,605 routed picks). File:
`coder/route_stats/route_stats.json`. `p_e = counts[layer][e] / tokens[layer]`.

## Upgrade selection

Score = `p_e * sum(2^-bits_base - 2^-bits_source)`; one best group per layer
first, then global score fill. Cold experts (16 GiB set) are excluded so the
16 GiB alias stays valid; `coder12g` is paired with its own 24 GiB alias.
Whole expert groups (`w1+w2+w3`) and companions (`trellis`, `suh`, `svh`,
`mul1`) are upgraded.

| pack | budget | groups | tensors | spent | side shard | trellis-only bpw | incl scales bpw |
|---|---:|---:|---:|---:|---:|---:|---:|
| base 1.55 | — | — | — | — | — | 1.5499 | 1.5600 |
| coder8192 | 8 GiB | 1,675 | 19,824 | 7.999 GiB | 20.97 GB | 1.6763 | 1.6864 |
| **coder12g (default)** | **12 GiB** | **2,640** | **31,112** | **12.000 GiB** | **30,796.3 MiB** | **1.7395** | **1.7496** |

All packs cover 40/40 layers; no overlap with the 2,968-expert 16 GiB cold set.
Per-GiB routed bpw is 0.01580; base trellis-only = 98.080 GiB. The intermediate
10 GiB and 14 GiB packs from the sweep were removed (10 GiB did not beat 8 GiB
on full-pair quality; 14 GiB was much slower for +0.4 shift0 points).

## Cold aliases / resident experts

Main routed experts = `40 × 384 = 15,360`, route-ranked `q_e = 1-(1-p_e)^7`,
coldest first, upgrades excluded.

| alias | experts | tensors | bytes | resident main | notes |
|---|---:|---:|---:|---:|---|
| `alias-coder8192` (16 GiB) | 2,968 (19.3 %) | 8,904 | 16.000 GiB | 12,392 (80.7 %) | compatible with coder8192/coder12g/base, 0 upgrade overlap |
| **`alias-coder12g-24g` (24 GiB)** | **4,329 (28.2 %)** | **12,987** | **24.000 GiB** | **11,031 (71.8 %)** | paired with coder12g, 0 upgrade overlap |

MTP (384) and shared (40) experts stay resident. Old router-norm fallback
selection and `alias-coder8192-norm` were removed. Old ds41 directory is
4.1-1017 (different model), left untouched.

## Hardware measurements (single DGX Spark, TP=1, default DSpark + Vision + alias)

All quality runs use the same 251-item MMLU-Pro MC harness (shift0 + shift3,
logprob grading). `MC50` is the 50-item subset measured concurrently at 4
streams; its timing also serves as the short-prompt page-cache stress test.

| config | device arena | avail after load | 300K prefill | MC50 both shifts | MMLU-Pro full mean (shift0 / shift3) | alias cache after 300K / after MC |
|---|---:|---:|---:|---:|---:|---:|
| coder8192 + 16 GiB | 102.54 GiB | 12.1 GiB | 167.29 s, 1,717.6 tok/s | 132.4 s (76.7 + 55.7) | **54.98 %** (55.78 / 54.18) | — / 12.2 GiB |
| coder12g + 16 GiB | 106.54 GiB | 9.2 GiB | 174.01 s, 1,651.6 tok/s | 322.9 s (160.8 + 162.1) | same pack precision | 6.9 GiB / — |
| **coder12g + 24 GiB (default)** | **98.54 GiB** | **16.1 GiB** | **178.40 s, 1,610.5 tok/s** | **288.2 s (150.2 + 138.0)** | **56.77 %** (57.77 / 55.78) | **7.6 / 15.8 GiB** |

Decode/multi smoke (`tools/bench.py --decode-tokens 128 --streams 1,4`, one rep;
cold-sensitive): coder8192 **16.9 tok/s** decode, 33.1 / 60.6 tok/s aggregate
for x1/x4; coder12g+24 **9.6 tok/s**, 22.7 / 55.1. Warm multi-stream decode
is close; first-token/cold single-stream latency favors 8 GiB.

### Findings

- **Alias size optimum depends on upgrade budget.** At 12 GiB, the 16/20/24/28 GiB
  alias sweep gave MC50 totals 322.9 / 312.6 / **288.2** / 317.4 s: 24 GiB is
  the sweet spot (~11 % faster short prompts than 16 GiB, ~2.5 % slower
  prefill). Larger aliases hurt once the page cache already holds most of the
  working set; temporary 20/28 GiB trial aliases were removed.
- **Quality:** coder8192 scored 276/502 (54.98 % mean) and coder12g scored
  285/502 (56.77 %, +1.79 pts; paired net +9 items, directional/noisy). The
  removed 10 GiB pack scored 276/502 as well; the removed 14 GiB pack scored
  146/251 on shift0 (58.17 %, +0.4 pts over coder12g) but was much slower.
- **Recommendation:** default **coder12g + 24 GiB alias** — best measured mean
  quality in the retained set, best short-prompt throughput at 12 GiB, 300K
  prefill within 6.6 % of 8 GiB. Use `--coder8192` when fast short prompts
  matter most.

## Artifacts

- packs under `~/models/hf/`:
  `DeepSeek-V4.1-Flash-1214-One-DGX-Spark-coder{8192,10g,12g,14g}`
- selections: `coder/bench/coder{8192,10g,12g,14g}_selection.json`
- aliases: `~/.cache/dsv41-tf/alias-coder8192` (16 GiB) and
  `~/.cache/dsv41-tf/alias-coder12g-24g` (24 GiB, coder12g)
- route stats: `coder/route_stats/route_stats.json`
- patch: `zig/patches-upstream/0103-dsv41-ats-cold-alias-and-route-stats.patch`

## Serve

```bash
bash coder/serve.sh                 # default: coder12g + 24 GiB alias
bash coder/serve.sh --coder8192     # 8 GiB upgrade + 16 GiB alias (fastest short prompts)
bash coder/serve.sh --base          # base pack + 16 GiB alias
bash coder/serve.sh --alias16       # force 16 GiB alias
bash coder/serve.sh --alias24       # force 24 GiB alias
DRY_RUN=1 bash coder/serve.sh       # print launch
```

`coder/serve.sh` sets `MODEL_DIR` and `ATS_ALIAS_DIR`; `start.sh` mounts the
alias read-only at `/ats` and passes `TF_DSV41_ATS_ALIAS=/ats`. The prepared
cache key includes the alias manifest digest, so each alias prepares its own
hot-expert cache on first launch.

## Reproduce

```bash
# 12 GiB total upgrades, excluding the 16 GiB cold set
python3 coder/tools/select_upgrade.py --stats coder/route_stats/route_stats.json \
  --cold "$HOME/.cache/dsv41-tf/alias-coder8192/selection.json" \
  --budget-gib 12 --out coder/bench/coder12g_selection.json
python3 coder/tools/build_upgrade.py coder/bench/coder12g_selection.json \
  "$HOME/models/hf/DeepSeek-V4.1-Flash-1214-One-DGX-Spark-coder12g"

# matching 24 GiB cold alias, excluding coder12g upgrades
python3 coder/tools/ats_build_cold.py \
  --model-dir "$HOME/models/hf/DeepSeek-V4.1-Flash-1214-One-DGX-Spark-coder12g" \
  --out "$HOME/.cache/dsv41-tf/alias-coder12g-24g" \
  --select-stats coder/route_stats/route_stats.json --budget-gib 24 --rows 7 \
  --exclude-upgrades coder/bench/coder12g_selection.json

# default serve (Vision + DSpark + 24 GiB alias)
bash coder/serve.sh
```
