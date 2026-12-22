#!/usr/bin/env bash
# Prepare a single DGX Spark (TP=1) to serve DeepSeek-V4.1-Flash-1214 (EXL3 mul1) with upstream TensorFold:
#   1. Preflight: local docker and GPU
#   2. Engine image (zig/Dockerfile) built locally
#   3. Local EXL3 (mul1) weights at MODEL_DIR verified (auto-downloaded from the faster of Hugging Face / ModelScope when missing/incomplete;
#      MODEL_SOURCE=auto|hf|modelscope, set AUTO_DOWNLOAD=0 to disable, or --smoke-download to test only one small file)
#   4. External Engram shards (47 & 48 of deepseek-ai/DeepSeek-V4.1-Flash-1214) packed for world=1
#      (engram-l{1,14}-r0of1.bin in HEAD_ENGRAM_DIR), reusing local ENGRAM_SOURCE_DIR when present
#   5. Runtime assets (engram-token-map.bin, sigs.json, aot/ sm_121 Triton cubins for rank 0) generated;
#      RoPE tables are generated in memory by the engine (no rope.bin), and 5b bakes aot/ + calibration
#      into a same-tag image for the direct no-cache-write route (start.sh)
#   6. Prepared marker written
# Safe to re-run: every step skips work that is already done. Pass --rebuild to force Docker image rebuild.
# --install-cli installs hf and modelscope into isolated venvs and links them into ~/.local/bin.
# --smoke-download only probes both hubs and downloads one small file from the faster source; it does not build or start anything.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
export TP=1
source ./scripts/config.sh
source ./scripts/nodes.sh

REBUILD=0
SMOKE_DOWNLOAD=0
INSTALL_CLI=0
for arg in "$@"; do
  case "$arg" in
    --rebuild) REBUILD=1 ;;
    --smoke-download) SMOKE_DOWNLOAD=1 ;;
    --install-cli) INSTALL_CLI=1 ;;
    -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    *) die "unknown argument: $arg" ;;
  esac
done

# ---------------------------------------------------------------- download source probe
# Default download directory for this recipe. Override with MODEL_DIR=<path>,
# MODEL_DOWNLOAD_DIR=<path>, or scripts/local.sh. DERISKED keeps its own path.
MODEL_DOWNLOAD_DIR="${MODEL_DOWNLOAD_DIR:-$HOME/Downloads/llm/DeepSeek-V4.1-Flash-1214-One-DGX-Spark}"
if [[ "${DERISKED:-0}" != 1 && "$MODEL_DIR" == "$HOME/models/hf/DeepSeek-V4.1-Flash-1214-One-DGX-Spark" ]]; then
  MODEL_DIR="$MODEL_DOWNLOAD_DIR"
  WORKER_MODEL_DIR="$MODEL_DIR"
fi
MODEL_SOURCE="${MODEL_SOURCE:-auto}"
HF_MODEL_REPO="${HF_MODEL_REPO:-$MODEL_REPO}"
MS_MODEL_REPO="${MODELSCOPE_REPO:-${MS_MODEL_REPO:-$MODEL_REPO}}"
HF_MODEL_REVISION="${HF_MODEL_REVISION:-${MODEL_REVISION:-}}"
MS_MODEL_REVISION="${MODELSCOPE_REVISION:-${MS_MODEL_REVISION:-${MODEL_REVISION:-}}}"
MODEL_SMOKE_FILE="${MODEL_SMOKE_FILE:-config.json}"
SOURCE_PROBE_TIMEOUT="${SOURCE_PROBE_TIMEOUT:-10}"
SELECTED_MODEL_SOURCE=""

url_encode() { python3 -c 'import urllib.parse,sys; print(urllib.parse.quote(sys.argv[1], safe=""))' "$1"; }

persist_model_dir() {
  local env_file="${MODEL_ENV_FILE:-.env}" tmp line
  if [[ -f "$env_file" ]]; then
    tmp=$(mktemp "${env_file}.XXXXXX")
    while IFS= read -r line || [[ -n "$line" ]]; do
      [[ "$line" =~ ^[[:space:]]*(export[[:space:]]+)?MODEL_DIR= ]] || printf '%s\n' "$line" > "$tmp"
    done < "$env_file"
    mv -f "$tmp" "$env_file"
  fi
  printf 'MODEL_DIR="%s"\n' "$MODEL_DIR" >> "$env_file"
  log "Persisted model path to $env_file: $MODEL_DIR"
}

have_cli() {
  case "$1" in
    hf) command -v hf >/dev/null 2>&1 ;;
    modelscope) command -v modelscope >/dev/null 2>&1 ;;
    *) return 1 ;;
  esac
}

install_cli() {
  local src="$1" venv bin link
  case "$src" in
    hf)         venv="$HOME/.venvs/hf"; bin=hf;         link="$HOME/.local/bin/hf" ;;
    modelscope) venv="$HOME/.venvs/ms"; bin=modelscope; link="$HOME/.local/bin/modelscope" ;;
    *) return 1 ;;
  esac
  [[ -x "$venv/bin/$bin" ]] || python3 -m venv "$venv" || die "failed to create venv $venv"
  [[ -x "$venv/bin/$bin" ]] || "$venv/bin/pip" install -U "$2" || die "failed to install $2 into $venv"
  mkdir -p "$HOME/.local/bin"
  if [[ -L "$link" || -e "$link" ]]; then
    [[ "$(readlink -f "$link" 2>/dev/null)" == "$venv/bin/$bin" ]] || rm -f "$link"
  fi
  [[ -e "$link" ]] || ln -s "$venv/bin/$bin" "$link" || die "failed to link $link"
  log "$src CLI ready: $link -> $venv/bin/$bin"
}

install_download_clis() {
  install_cli hf huggingface_hub
  install_cli modelscope modelscope
}

if [[ $INSTALL_CLI -eq 1 ]]; then
  install_download_clis
  exit 0
fi

# Persist the effective model path so the next start.sh reads it back from .env.
# DERISKED keeps its own path and is intentionally not persisted.
[[ "${DERISKED:-0}" == 1 ]] || persist_model_dir

probe_source() {
  local src="$1" url out code secs hf_endpoint
  case "$src" in
    hf)
      hf_endpoint="${HF_ENDPOINT:-https://huggingface.co}"; hf_endpoint="${hf_endpoint%/}"
      url="${hf_endpoint}/${HF_MODEL_REPO}/resolve/${HF_MODEL_REVISION:-main}/$(url_encode "$MODEL_SMOKE_FILE")"
      ;;
    modelscope)
      url="https://www.modelscope.cn/api/v1/models/${MS_MODEL_REPO}/repo?Revision=$(url_encode "${MS_MODEL_REVISION:-master}")&FilePath=$(url_encode "$MODEL_SMOKE_FILE")"
      ;;
    *) return 1 ;;
  esac
  command -v curl >/dev/null || return 1
  out=$(curl -L -sS --fail --max-time "$SOURCE_PROBE_TIMEOUT" \
    -A "dsv41-tensorfold-download-probe/1.0" \
    -o /dev/null -w '%{http_code} %{time_total}' "$url" 2>/dev/null) || return 1
  read -r code secs <<<"$out"
  [[ "$code" =~ ^2 ]] || return 1
  awk -v t="$secs" 'BEGIN { print t }'
}

choose_model_source() {
  case "$MODEL_SOURCE" in
    hf|modelscope)
      have_cli "$MODEL_SOURCE" || die "MODEL_SOURCE=$MODEL_SOURCE but '${MODEL_SOURCE}' CLI is not installed; run ./scripts/prepare-tp1.sh --install-cli"
      SELECTED_MODEL_SOURCE="$MODEL_SOURCE"; return 0 ;;
    auto) ;;
    *) die "MODEL_SOURCE must be auto, hf, or modelscope (got: $MODEL_SOURCE)" ;;
  esac

  local hf_ok=0 ms_ok=0 hf_t="" ms_t="" hf_s="unavailable" ms_s="unavailable" source
  have_cli hf && hf_ok=1
  have_cli modelscope && ms_ok=1
  [[ $hf_ok -eq 0 && $ms_ok -eq 0 ]] && \
    die "no download CLI found: run ./scripts/prepare-tp1.sh --install-cli, or set MODEL_DIR in scripts/local.sh"

  if [[ $hf_ok -eq 1 ]]; then
    hf_t=$(probe_source hf || true)
    [[ -n "$hf_t" ]] && hf_s="${hf_t}s"
  fi
  if [[ $ms_ok -eq 1 ]]; then
    ms_t=$(probe_source modelscope || true)
    [[ -n "$ms_t" ]] && ms_s="${ms_t}s"
  fi

  if [[ $hf_ok -eq 1 && $ms_ok -eq 0 ]]; then
    source=hf
  elif [[ $ms_ok -eq 1 && $hf_ok -eq 0 ]]; then
    source=modelscope
  elif [[ -z "$hf_t" && -z "$ms_t" ]]; then
    die "neither Hugging Face nor ModelScope answered the $MODEL_SMOKE_FILE probe; set MODEL_SOURCE explicitly or check network/token"
  elif [[ -z "$ms_t" ]]; then
    source=hf
  elif [[ -z "$hf_t" ]]; then
    source=modelscope
  elif awk -v a="$hf_t" -v b="$ms_t" 'BEGIN { exit !(a <= b) }'; then
    source=hf
  else
    source=modelscope
  fi

  SELECTED_MODEL_SOURCE="$source"
  log "Download source ($MODEL_SMOKE_FILE): cli hf=$hf_ok modelscope=$ms_ok, probe hf=$hf_s modelscope=$ms_s; selected=$source"
}

download_model_from_source() {
  local src="$1" args=() ms_token
  log "Model download directory: $MODEL_DIR (override with MODEL_DIR=<path> or MODEL_DOWNLOAD_DIR=<path>)"
  mkdir -p "$MODEL_DIR"
  case "$src" in
    hf)
      command -v hf >/dev/null || die "the Hugging Face CLI ('hf') is not installed; run ./scripts/prepare-tp1.sh --install-cli"
      args=(download "$HF_MODEL_REPO" --local-dir "$MODEL_DIR")
      [[ -z "$HF_MODEL_REVISION" ]] || args+=(--revision "$HF_MODEL_REVISION")
      log "Downloading EXL3 checkpoint $HF_MODEL_REPO from Hugging Face into $MODEL_DIR (~109 GiB; resumes)"
      hf "${args[@]}" || die "failed to download $HF_MODEL_REPO from Hugging Face into $MODEL_DIR"
      ;;
    modelscope)
      command -v modelscope >/dev/null || die "the ModelScope CLI ('modelscope') is not installed; run ./scripts/prepare-tp1.sh --install-cli"
      ms_token="${MODELSCOPE_TOKEN:-${MS_TOKEN:-}}"
      args=(download --model "$MS_MODEL_REPO" --local_dir "$MODEL_DIR")
      [[ -z "$MS_MODEL_REVISION" ]] || args+=(--revision "$MS_MODEL_REVISION")
      [[ -z "$ms_token" ]] || args+=(--token "$ms_token")
      log "Downloading EXL3 checkpoint $MS_MODEL_REPO from ModelScope into $MODEL_DIR (~109 GiB; resumes)"
      modelscope "${args[@]}" || die "failed to download $MS_MODEL_REPO from ModelScope into $MODEL_DIR"
      ;;
    *) die "unknown download source: $src" ;;
  esac
}

smoke_download() {
  local src tmp args=() ms_token file
  mkdir -p "$STATE_DIR"
  choose_model_source
  src="$SELECTED_MODEL_SOURCE"
  tmp=$(mktemp -d "$STATE_DIR/download-smoke.XXXXXX")
  trap 'rm -rf -- "$tmp"' EXIT

  case "$src" in
    hf)
      command -v hf >/dev/null || die "the Hugging Face CLI ('hf') is not installed; run ./scripts/prepare-tp1.sh --install-cli"
      args=(download "$HF_MODEL_REPO" "$MODEL_SMOKE_FILE" --local-dir "$tmp")
      [[ -z "$HF_MODEL_REVISION" ]] || args+=(--revision "$HF_MODEL_REVISION")
      hf "${args[@]}" >/dev/null || die "smoke download failed: hf $HF_MODEL_REPO $MODEL_SMOKE_FILE"
      ;;
    modelscope)
      command -v modelscope >/dev/null || die "the ModelScope CLI ('modelscope') is not installed; run ./scripts/prepare-tp1.sh --install-cli"
      ms_token="${MODELSCOPE_TOKEN:-${MS_TOKEN:-}}"
      args=(download --model "$MS_MODEL_REPO" "$MODEL_SMOKE_FILE" --local_dir "$tmp")
      [[ -z "$MS_MODEL_REVISION" ]] || args+=(--revision "$MS_MODEL_REVISION")
      [[ -z "$ms_token" ]] || args+=(--token "$ms_token")
      modelscope "${args[@]}" >/dev/null || die "smoke download failed: modelscope $MS_MODEL_REPO $MODEL_SMOKE_FILE"
      ;;
  esac

  file="$tmp/$MODEL_SMOKE_FILE"
  [[ -s "$file" ]] || die "smoke download via $src produced no $file"
  log "Smoke download OK via $src: $MODEL_SMOKE_FILE ($(stat -L -c %s "$file") bytes)"
  rm -rf -- "$tmp"; trap - EXIT
}

if [[ $SMOKE_DOWNLOAD -eq 1 ]]; then
  smoke_download
  exit 0
fi

# ---------------------------------------------------------------- 1. preflight
mkdir -p "$STATE_DIR" "$CACHE_ROOT" "$HF_CACHE/hub" "$PREPARED_DIR" "$SESSIONS_DIR" "$RUNTIME_CACHE_DIR"
exec 9>"$STATE_DIR/prepare-tp1.lock"
flock -n 9 || die "another prepare-tp1.sh is already running; wait for it or stop it"

log "Preflight checks on this Spark (TP=1)"
command -v docker >/dev/null || die "docker is not installed"
docker info >/dev/null 2>&1 || die "cannot talk to the docker daemon (is your user in the docker group?)"
nvidia-smi -L >/dev/null 2>&1 || warn "nvidia-smi failed on this node: is the NVIDIA driver working?"

# ---------------------------------------------------------------- 2. engine image
hash=$(image_hash)
built=$(docker image inspect -f '{{index .Config.Labels "tf.hash"}}' "$IMAGE" 2>/dev/null || true)
if [[ $REBUILD -eq 1 || "$built" != "$hash" ]]; then
  docker image inspect "$BASE_IMAGE" >/dev/null 2>&1 || { log "Pulling $BASE_IMAGE"; docker pull "$BASE_IMAGE" >/dev/null; }
  log "Building $IMAGE from $TF_REPO @ ${TF_REF:0:12} (Zig $ZIG_VERSION, sm_121)"
  ctx=$(mktemp -d "$STATE_DIR/build.XXXXXX")
  trap 'rm -rf -- "$ctx"' EXIT
  cp zig/Dockerfile "$ctx/Dockerfile"
  mkdir -p "$ctx/patches-upstream"
  cp -r zig/patches-upstream/. "$ctx/patches-upstream/" 2>/dev/null || true
  nocache=(); [[ $REBUILD -eq 1 ]] && nocache=(--no-cache)
  docker build "${nocache[@]}" -t "$IMAGE" -f "$ctx/Dockerfile" \
    --build-arg BASE_IMAGE="$BASE_IMAGE" \
    --build-arg TF_REPO="$TF_REPO" \
    --build-arg TF_REF="$TF_REF" \
    --build-arg ZIG_VERSION="$ZIG_VERSION" \
    --build-arg ZIG_SHA256="$ZIG_SHA256" \
    --build-arg ZIG_MIRRORS="$ZIG_MIRRORS" \
    --build-arg IMAGE_HASH="$hash" \
    "$ctx"
  rm -rf -- "$ctx"; trap - EXIT
else
  log "Image $IMAGE already built (hash $hash; --rebuild forces it)"
fi

# ---------------------------------------------------------------- 3. local weights (mul1 EXL3)
model_complete() {
  [[ -d "$MODEL_DIR" ]] || return 1
  local f
  for f in config.json tokenizer.json model.safetensors.index.json; do
    [[ -s "$MODEL_DIR/$f" ]] || return 1
  done
  python3 -c '
import json, os, sys
d = sys.argv[1]
idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))
shards = sorted(set((idx.get("weight_map") or {}).values()))
assert shards, "empty weight_map"
missing = [s for s in shards if not os.path.isfile(os.path.join(d, s)) or os.path.getsize(os.path.join(d, s)) == 0]
sys.exit(0 if not missing else 1)
' "$MODEL_DIR" 2>/dev/null
}

if ! model_complete; then
  if [[ "${AUTO_DOWNLOAD:-1}" == 1 ]]; then
    command -v curl >/dev/null || die "curl is required for the Hugging Face / ModelScope latency probe"
    choose_model_source
    download_model_from_source "$SELECTED_MODEL_SOURCE"
  else
    die "MODEL_DIR is missing or incomplete: $MODEL_DIR
  Download the EXL3 checkpoint first:
    hf download $MODEL_REPO --local-dir $MODEL_DIR
  or:
    modelscope download --model $MS_MODEL_REPO --local_dir $MODEL_DIR
  Or leave AUTO_DOWNLOAD=1 (default) / point MODEL_DIR in scripts/local.sh to your existing checkpoint."
  fi
fi
for f in config.json tokenizer.json model.safetensors.index.json; do
  [[ -s "$MODEL_DIR/$f" ]] || die "MODEL_DIR $MODEL_DIR is missing $f"
done
model_complete || die "MODEL_DIR $MODEL_DIR is missing one or more safetensors shards listed in model.safetensors.index.json"
python3 -c '
import json, sys
c = json.load(open(sys.argv[1]))
q = c.get("quantization_config") or {}
qm, cb = q.get("quant_method"), q.get("codebook")
assert qm == "exl3", f"expected exl3, got {qm}"
assert cb == "mul1", f"expected mul1 codebook, got {cb}"
ver, ab = q.get("version"), q.get("avg_bits", q.get("bits"))
print(f"Verified EXL3 mul1 checkpoint (version={ver}, bits={ab})")
' "$MODEL_DIR/config.json"

# ---------------------------------------------------------------- 4. external Engram shards (world=1)
have_r0=0
[[ -s "$HEAD_ENGRAM_DIR/engram-l1-r0of1.bin" && -s "$HEAD_ENGRAM_DIR/engram-l14-r0of1.bin" ]] && have_r0=1

if [[ $have_r0 -eq 0 ]]; then
  shards=($ENGRAM_SHARDS)

  engram_dir_complete() {
    local d="$1" f actual
    [[ -d "$d" ]] || return 1
    for f in model.safetensors.index.json config.json "${shards[@]}"; do
      [[ -s "$d/$f" ]] || return 1
      if [[ -n "${ENGRAM_SHARD_SIZE[$f]:-}" ]]; then
        actual=$(stat -L -c %s "$d/$f")
        [[ "$actual" == "${ENGRAM_SHARD_SIZE[$f]}" ]] || return 1
      fi
    done
    return 0
  }

  # Prefer an already-complete local source over re-downloading ~203 GB from HF.
  if ! engram_dir_complete "${ENGRAM_SOURCE_DIR:-}"; then
    for cand in "$MODEL_DIR/engram-src" "$MODEL_DIR" \
                "$(dirname "$MODEL_DIR")/DeepSeek-V4.1-Flash-1214"; do
      if engram_dir_complete "$cand"; then
        log "Found local Engram source: $cand"
        ENGRAM_SOURCE_DIR="$cand"
        break
      fi
    done
  fi

  use_local_engram=0
  if engram_dir_complete "${ENGRAM_SOURCE_DIR:-}"; then
    use_local_engram=1
  fi

  mkdir -p "$HEAD_ENGRAM_DIR"
  if [[ $use_local_engram -eq 1 ]]; then
    log "Packing TP=1 Engram shards from local $ENGRAM_SOURCE_DIR into $HEAD_ENGRAM_DIR"
    docker run --rm --network none --user "$(id -u):$(id -g)" \
      -v "$ENGRAM_SOURCE_DIR:/engram-src:ro" -v "$HEAD_ENGRAM_DIR:/out" \
      "$IMAGE" tf-dsv41-engram-pack pack /engram-src /out --rank 0 --world 1
  else
    command -v hf >/dev/null || die "the Hugging Face CLI ('hf') is not installed; run ./scripts/prepare-tp1.sh --install-cli"
    inc=(--include model.safetensors.index.json --include config.json)
    for f in "${shards[@]}"; do inc+=(--include "$f"); done
    log "Downloading Engram shards (${ENGRAM_SHARDS// /, }) from $ENGRAM_ID @ ${ENGRAM_REVISION:0:8} (~203 GB; resumes)"
    if ! hf download "$ENGRAM_ID" ${ENGRAM_REVISION:+--revision "$ENGRAM_REVISION"} --cache-dir "$HF_CACHE/hub" "${inc[@]}" >/dev/null; then
      [[ -n "$ENGRAM_REVISION" ]] || die "$ENGRAM_ID: download failed"
      warn "$ENGRAM_ID: could not reach Hugging Face; checking files already here"
    fi
    ESNAP="$(engram_cache_dir)/snapshots/$(engram_rev)"
    for f in model.safetensors.index.json config.json "${shards[@]}"; do
      [[ -s "$ESNAP/$f" ]] || die "$ENGRAM_ID: $ESNAP/$f is missing"
    done
    for f in "${shards[@]}"; do
      [[ -n "${ENGRAM_SHARD_SIZE[$f]:-}" ]] || continue
      actual=$(stat -L -c %s "$ESNAP/$f")
      [[ "$actual" == "${ENGRAM_SHARD_SIZE[$f]}" ]] || \
        die "$f is $actual bytes, not ${ENGRAM_SHARD_SIZE[$f]}: remove $ESNAP and retry"
    done

    ESNAP_REL="${ESNAP#"$HF_CACHE"/}"
    log "Packing TP=1 Engram shards into $HEAD_ENGRAM_DIR"
    docker run --rm --network none --user "$(id -u):$(id -g)" \
      -v "$HF_CACHE:/hf:ro" -v "$HEAD_ENGRAM_DIR:/out" \
      "$IMAGE" tf-dsv41-engram-pack pack "/hf/$ESNAP_REL" /out --rank 0 --world 1
  fi
else
  log "Packed TP=1 Engram shards already present in $HEAD_ENGRAM_DIR"
fi

# ---------------------------------------------------------------- 5. runtime assets (token map, Triton AOT)
TP=1 ./scripts/generate_assets.sh

# ---------------------------------------------------------------- 5b. direct-route assets baked into the image
# ./start.sh (default direct route) runs this image with no cache directory and no asset build: /opt/dsv41-assets must hold
# the Triton AOT cubins and draft calibration (the Engram token map is generated in memory). The bake is a
# same-tag derivation carrying the tf.hash label so the idempotence check above stays true.
log "Baking direct-route assets into $IMAGE (/opt/dsv41-assets: AOT cubins, calibration; token map is generated in memory)"
bake_ctx=$(mktemp -d "$STATE_DIR/bake.XXXXXX")
trap 'rm -rf -- "$bake_ctx"' EXIT
printf 'FROM %s\nCOPY dsv41-assets /opt/dsv41-assets\n' "$IMAGE" > "$bake_ctx/Dockerfile"
mkdir -p "$bake_ctx/dsv41-assets"
cp -a "$ASSETS_DIR/aot" "$bake_ctx/dsv41-assets/"
mkdir -p "$bake_ctx/dsv41-assets/calib"
if [[ -d "$RUNTIME_CACHE_DIR/calib" ]] && compgen -G "$RUNTIME_CACHE_DIR/calib/*.json" >/dev/null; then
  cp -a "$RUNTIME_CACHE_DIR/calib/." "$bake_ctx/dsv41-assets/calib/"
elif [[ -d "zig/dsv41-assets/calib" ]]; then
  cp -a "zig/dsv41-assets/calib/." "$bake_ctx/dsv41-assets/calib/"
fi
docker build --label "tf.hash=$hash" --label "tf.engine=zig-dsv41" -t "$IMAGE" -f "$bake_ctx/Dockerfile" "$bake_ctx" >/dev/null
rm -rf -- "$bake_ctx"; trap - EXIT

# ---------------------------------------------------------------- 6. prepared marker
write_prepared_marker
log "TP=1 preparation complete!"
