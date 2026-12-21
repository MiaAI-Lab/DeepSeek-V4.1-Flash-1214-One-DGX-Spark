# Installation — Single NVIDIA DGX Spark FE (TP=1)

This recipe serves DeepSeek-V4.1-Flash-1214 (EXL3 `mul1`) on one NVIDIA DGX Spark FE using `start.sh` and the single-node TP=1 path. It includes the model-load acceleration patch in `zig/patches-upstream/0107-dsv41-load-acceleration.patch`. Only `zig/patches-upstream/` is applied by `scripts/prepare-tp1.sh`; do not move the patch to `zig/patches/`.

## 1. Prerequisites

- One NVIDIA DGX Spark FE (128 GB unified memory; about `121.7 GiB` Linux `MemTotal`) with the driver working (`nvidia-smi -L`).
- Headless Ubuntu: desktop, Xorg and GDM disabled (`multi-user.target`). Before starting, `free -h` should show roughly `117–118 GiB` available.
- [`spark-attic`](https://github.com/bertholomus/spark-attic) installed and running. `/run/spark-attic/attic.sock` and `/etc/spark-attic/key` must be present, and `kho=off` must be in `/proc/cmdline`. The default `ATTIC=auto` enables the integration; set `ATTIC=1` to fail fast if the daemon is missing.
- Docker with the NVIDIA Container Toolkit; your user must be able to run `docker info` without `sudo`.
- About `500 GiB` free on local NVMe during first setup: `~109 GiB` for the EXL3 checkpoint, `~189 GiB` for source Engram shards 47/48, and `~189 GiB` for the packed TP=1 Engram shards. Raw Engram shards can be deleted after packing.
- Hugging Face CLI: `pip install -U huggingface_hub` (or `uv tool install huggingface_hub`). Run `hf auth login` if the model repository requires it.

Host preparation:

```bash
sudo systemctl set-default multi-user.target
sudo reboot

echo "vm.watermark_boost_factor=0" | sudo tee /etc/sysctl.d/90-watermark-boost.conf
sudo sysctl --system
echo 1 | sudo tee /proc/sys/vm/compact_memory
```

Run the memory compaction again after large downloads or file copies, or reboot before starting.

## 2. Get the recipe

If the load-acceleration change is not yet merged into your fork's `main`, install from the published branch:

```bash
git clone https://github.com/edisonchan/DeepSeek-V4.1-Flash-1214-One-DGX-Spark.git
cd DeepSeek-V4.1-Flash-1214-One-DGX-Spark
git checkout pr/load-accel-0107
test -f zig/patches-upstream/0107-dsv41-load-acceleration.patch
```

Once you have merged the patch into `main`, clone normally and skip `git checkout`. If maintainers renumber the patch while PR #13 is open, only the filename check changes; keep the file in `zig/patches-upstream/`.

## 3. First start

```bash
./start.sh
```

`start.sh` automatically runs `scripts/prepare-tp1.sh` on a fresh checkout. That step:

1. builds the engine image from `zig/Dockerfile`, applying every patch in `zig/patches-upstream/` in filename order (`0107` included);
2. verifies or auto-downloads the EXL3 checkpoint into `~/models/hf/DeepSeek-V4.1-Flash-1214-One-DGX-Spark`;
3. packs the TP=1 Engram shards;
4. generates the token map, RoPE tables and `sm_121` Triton AOT assets;
5. writes the prepared marker so later starts skip these steps.

The first run is long because it downloads and packs hundreds of GiB. To use the DERISKED checkpoint instead:

```bash
DERISKED=1 ./start.sh
```

To disable automatic Hugging Face downloads, set `AUTO_DOWNLOAD=0` in `scripts/local.sh` and point `MODEL_DIR` at an existing checkpoint. If a root-owned Hugging Face cache causes `PermissionError`, set `HF_CACHE=$HOME/.cache/dsv41-hf` in `scripts/local.sh`.

`start.sh` waits for `/v1/models`, then runs a temperature-0 chat smoke test and prints `LIVE!` with the API address.

## 4. Verify

```bash
curl -s http://localhost:8888/v1/models
docker logs -f dsv41-1017-exl3-tf
```

The build log should show `applying /opt/tf-patches-upstream/0107-dsv41-load-acceleration.patch`. The startup log should show `loaded in Xs`; with a cleared page cache this recipe loads in about 13.8 s on one DGX Spark FE, versus 242.8 s without the patch. The smoke test prints `OK: ...` and `Server answered after ...s`.

If you change a patch or `PREFILL_ROWS`, rebuild the prepared state:

```bash
./scripts/prepare-tp1.sh --rebuild
./start.sh restart
```

## 5. Operate

```bash
./start.sh restart                         # restart the server
./stop.sh                                  # stop the container and free GPU memory
docker logs -f dsv41-1017-exl3-tf          # follow server logs
python3 tools/bench.py --suite decode,multi --streams 4
```

The API is at `http://<spark-address>:8888/v1`; the served model name is `DeepSeek-V4.1-Flash-1214` (or `DeepSeek-V4.1-Flash-1214-DERISKED` with `DERISKED=1`). Defaults: `CONTEXT=1048576`, `POOL_TOKENS=1572864`, `PARALLEL=4`, DSpark drafts on, native CUDA Vision on.

Common overrides:

```bash
VISION=0 ./start.sh restart                              # text only, frees ~1–1.5 GiB
VISION_NATIVE=0 ./start.sh restart                       # legacy Python vision sidecar (video_url)
CONTEXT=524288 POOL_TOKENS=524288 ./start.sh restart     # 512K KV
DRAFTS=0 ./start.sh restart                              # disable DSpark, frees ~3 GiB
```

Persist settings in `scripts/local.sh`; defaults are in `scripts/config.sh`. For systemd, use `FOREGROUND=1 ./start.sh`.

## 6. Troubleshooting

- **`prepare-tp1.sh`: `MODEL_DIR does not exist`** — download the checkpoint or set `MODEL_DIR`, then rerun `./scripts/prepare-tp1.sh`.
- **`PermissionError` in `~/.cache/huggingface/hub/.locks`** — set `HF_CACHE` to a directory you own and rerun preparation.
- **`PoolDoesNotFit`, OOM, or `memguard` kills** — stop other GPU/memory users, run `VISION=0 ./start.sh restart`, lower `POOL_TOKENS` to `1048576`, or set `DRAFTS=0`.
- **`CUDA error: out of memory` in `dsv41-vision` after large copies** — run `echo 1 | sudo tee /proc/sys/vm/compact_memory` before `./start.sh`, or reboot.
- **Port 8888 already in use** — stop the other service or set `PORT` in `scripts/local.sh`.
- **`PREFILL_ROWS` AOT mismatch on long or vision prompts** — always change `PREFILL_ROWS` through `scripts/config.sh` / `scripts/local.sh` and rerun `./scripts/prepare-tp1.sh`.

Patch location reminder: `scripts/prepare-tp1.sh` copies only `zig/patches-upstream/` into the Docker build context. A patch placed in `zig/patches/` will not be applied by this single-node recipe.
