# Credits

This repository is a recipe: scripts, a Dockerfile, and a patch series that run **DeepSeek-V4.1-Flash-1214** (`EXL3 1.7.1`, `mul1` codebook) on a **single NVIDIA DGX Spark (GB10, TP=1, 1.55 bpw + DSpark + Native CUDA Vision + 1M KV)** or across **two NVIDIA DGX Sparks (TP=2, 2.92 bpw)**. Its own work is licensed under the Apache License 2.0 ([`LICENSE`](LICENSE)); [`NOTICE`](NOTICE) carries the accompanying notices.

## Model and Weights

- **[DeepSeek](https://huggingface.co/deepseek-ai)**: DeepSeek-V4.1-Flash-1214, its DSpark draft blocks, its reference vision/inference code, and its unquantized Engram n-gram tables (shards 47 and 48 of `deepseek-ai/DeepSeek-V4.1-Flash-1214`, MIT).
- **[Mia's AI Lab](https://huggingface.co/Mia-AiLab)**: the `DeepSeek-V4.1-Flash-1214-One-DGX-Spark` & `DeepSeek-V4.1-Flash-1214-DERISKED-One-DGX-Spark` (1.55 bpw + DSpark + Vision) and `DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` (2.92 bpw) EXL3 1.7.1 (`mul1`) quantizations served by this recipe (MIT).
- **[turboderp](https://github.com/turboderp-org)**: [ExLlamaV3](https://github.com/turboderp-org/exllamav3), the EXL3 quantization format (`mul1` codebook), and its quantizer (MIT).

## Engine, Memory, and Kernels

- **[TensorFold](https://github.com/ashhart/TensorFold)** by **Ash Hart ([ashhart](https://github.com/ashhart))** and the TensorFold contributors (Apache-2.0): the native Zig (`0.17.0`) `dsv41-serve` engine, CUDA kernels, display-carveout client, dual-rail RoCEv2 transport, and OpenAI/Anthropic-compatible server (`83b5b7f1`).
- **[bertholomus](https://github.com/bertholomus)**: [`spark-attic`](https://github.com/bertholomus/spark-attic), the GB10 display-carveout memory-lending daemon (`+2,044 MiB`) that makes fitting 1M KV + DSpark + Vision on a single DGX Spark possible.
- **[jayleaton](https://github.com/jayleaton)**: DeepSeek-V4.1 EXL3 integration and reference Triton AOT / RoPE asset tooling ([`jayleaton/deepseek-v41-tensorfold-spark`](https://github.com/jayleaton/deepseek-v41-tensorfold-spark)).
- **[Mia's AI Lab](https://github.com/MiaAI-Lab)**: the GB10 / DGX Spark CUDA & Zig optimization and single-Spark memory patch series (`zig/patches-upstream/0001`–`0120`) — including FP8 `QMMA.16832` `mul1` prefill, FP8 E4M3 routed experts, BF16 TC router GEMV, full-vocab graphed Markov-Gumbel DSpark drafting + INT4 L2-resident Markov `W2`, `W=3→J=2` draft compaction, `KV_SPLIT=0` replicated compressed MLA KV, Engram WKV sharding & NVMe APST keepalive, `spark-attic` extra-buffer placement, lazy Markov host mirror, stream/scores scratch aliasing, VMM-backed sparse FP32 RoPE tables, native embedded streaming BF16 CUDA Vision, HTTP/SSE logprobs, adaptive prefill chunking, and 5-state unified memory guard.
- **Community patch & tooling contributors (`0121`–`0130` and recipe fixes):**
  - **[Yearly1825](https://github.com/Yearly1825)**: single-slot CUDA decode graph `f.send` relocation fix (`0121`, PR #12 / #6).
  - **[FelineStateMachine](https://github.com/FelineStateMachine)**: native CUDA vision routing backport (`0122`, PR #2) and `tools/validate.py --vision-order`.
  - **[crescit](https://github.com/crescit)**: stepped-prefill CUDA vision span preservation & `finish`/`tail` `SlotVision` binding (`0123`) and KV pool admission deadlock / partial-page reclaim fixes (`0124`–`0125`, PR #9).
  - **[elliotxin](https://github.com/elliotxin)**: multimodal prefix KV caching past images and zero-RAM NVMe vision embedding cache (`0126`, PR #4).
  - **[amartinrojarvis](https://github.com/amartinrojarvis)**: `scripts/prefill_dtopk.py` long-prefill `_dtopk` AOT completion (PR #1).
  - **[markxmayer](https://github.com/markxmayer)**, **[mlau-rgb](https://github.com/mlau-rgb)**, **[larryliu985](https://github.com/larryliu985)**, **[sausin](https://github.com/sausin)**, and **[ecommuter](https://github.com/ecommuter)**: DSML recovery port verification (`0127`–`0129`, #14), long connector tool-name fix (`0130`, #10), loop-guard wiring (#7), and single-Spark docs polish (#3, #16).
- **Ported `2x-DGX-Sparks` (`v1.4.1`–`v1.7.2`) engine, Dockerfile & tooling contributors (`0132`–`0168`):**
  - **Robert Wojciechowski ([`@rwojo`](https://x.com/rwojo) / `wojo`)**: per-stream `PlainBlas` cuBLASLt workspaces and deferred mHC await before `ced_stash`.
  - **[lxman](https://github.com/lxman)**: `tool_choice="none"` prefix cache preservation & DSML stripping, `deliverReady` decode flush before non-join finals, `forgetDamaged` & slot growth fix, forced tool grammar `$ref`/`$defs`/order, prepared digest cache & `PREPARED_ONLY=1`, XML tool string length-bound fix preserving `<` (#332), `tool_choice="auto"` + `response_format` JSON Schema (#385), opt-in `TOOL_NAME_ALIAS` (#297), `TOOL_GRAMMAR`/sampling knobs, and `SESSION_DISK=0` toggle.
  - **[hackenschere](https://github.com/hackenschere)**: piece GPU time prefill billing and CUDA graph capture failure backoff.
  - **[olivierzach](https://github.com/olivierzach)** & **[alessio-ds](https://github.com/alessio-ds)**: whole-prompt replay cancel on client disconnect and bounded `600 s` slow HTTP body upload deadline.
  - **[npushkarev](https://github.com/npushkarev)**: `TOOL_NONE_GRAMMAR` decode suppression & truncated opener stripping (#336), bounded Engram `io_uring`/AIO reap waits & 60s gate wait, and DSML auto-grammar native triggers / spaced-ASCII recovery / wrapper unwrap (#329).
  - **[plotarmordev](https://github.com/plotarmordev)** & **Maciej Kowalik ([`@koniaik`](https://github.com/koniaik))**: unoffered DSML tool-call parsing and rotated `dense3` LIN2 cluster guard.
  - **PLI Labs ([`@ProprietaryLegal`](https://github.com/ProprietaryLegal))**: multi-reader direct-IO prepared weight loading (`PREPARED_READERS`).
  - **colum ([`@volfco`](https://github.com/volfco))**: chat message/opener caching, GPU draft start with `top_k`, lazy JSON-escaped shadow copy index, full-disk session survival, `prompt_memo` under `VISION=1`, `PREFILL_OWE_ALONE`, async NVMe session writes with selective restore waits, and bit-exact `lin2` multi-tile `M=17..64`.
  - **[totallyareaa](https://github.com/totallyareaa)**: TP=1-safe `PREFILL_FAST` CUDA streaming index top-k (`ix_pf`) and opt-in `PF_TOPP` prefill expert pruning.
  - **Joshua Cartu ([`@jcartu`](https://github.com/jcartu)) / [WARMIND](https://github.com/jcartu/WARMIND)** (MIT): clean-room design inspiration for `tools/gb10_health.py` (`--gb10-health`, `DROP_CACHES` / `vm.swappiness`), `tools/parity_ood_check.py` (`OOD-15`), and opt-in `KV_FP4=1` 4-bit E2M1 MLA compressed KV cache.
  - **[`aliasocracy`](https://huggingface.co/aliasocracy/WARMIND-1214-BVT33-PAIR8K-DUO-v4.0-Flare-GB10-TP2)**, **[NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference)** (`hfi#1351`), and **[local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes)** (`recipes#839`): clean-room design inspiration for opt-in `ENGRAM_ASYNC=1` persistent parked multi-lane `io_uring` Engram workers and FP4/FP8 KV pool sizing guardrails.
  - **[christiantakle](https://github.com/christiantakle)** & **Glen Workman**: multi-stage BuildKit `zig/Dockerfile` (#280) and `BUILD_JOBS` build-arg.
  - **[jensenloke](https://github.com/jensenloke)**, **[krunkosaurus](https://github.com/krunkosaurus)**, and **Matias ([`@matias-casal`](https://github.com/matias-casal))**: `tools/dsml_guard.py`, `tools/vision_order.py`, `tools/concurrent_check.py`, `memguard.sh` `LC_ALL=C` timing fix, `tools/prefix_lanes.py`, `tools/cache_usage.py`, and `v1.7.1` fixes to `bench.py`, `prefill_yield_check.py`, and `prefix_fanout.py`.

## Recipe Scripts and Validation Tools

- **[Mia's AI Lab](https://github.com/MiaAI-Lab)**: `start.sh`, `stop.sh`, `scripts/prepare-tp1.sh`, `scripts/config.sh`, `scripts/prepare.sh`, `scripts/generate_assets.sh`, `scripts/memguard.sh`, `scripts/fleet-doctor.py`, `scripts/qualify.sh`, `tools/exact.py`, `tools/compare_quality.py`, `tools/compare_hard.py`, and `tools/vision/vision_encoder.py` (adapted from [DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks), [DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks), and [GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold](https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold)).
- **webzone**: dual PCIe ConnectX-7 twin-rail RoCE detection in `scripts/nodes.sh`.
- **[Alexbob0](https://github.com/Alexbob0)**: SSH hostname worker support and `tools/end_of_turn.py`.
- **john**: per-rank rendezvous addressing.
- **[SvangenStudios](https://github.com/SvangenStudios)**: `stop.sh` exit status handling and `tools/validate.py` checks.
- **[yume-arasaki](https://github.com/yume-arasaki)**: `tools/bench.py` port default resolution.
- **Eduardo Florencio ([eduffd](https://github.com/eduffd))**: `tools/anthropiccheck.py`.

## Hardware and Base Container

- **[NVIDIA](https://www.nvidia.com)**: DGX Spark / GB10 hardware and the `nvcr.io/nvidia/pytorch:26.07-py3` base container (CUDA, NCCL, cuBLAS; under NVIDIA's container license).
