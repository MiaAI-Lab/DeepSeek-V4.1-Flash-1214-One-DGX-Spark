#!/usr/bin/env bash
# Serve the 1214 pack with the ATS cold-expert alias.
#
#   bash coder/serve.sh                 # default: 12 GiB upgrade + 24 GiB alias (Vision/DSpark on)
#   bash coder/serve.sh --coder8192     # 8 GiB upgrade + 16 GiB alias (fastest short prompts)
#   bash coder/serve.sh --base          # base 1.55 pack + 16 GiB alias (no upgrade)
#   bash coder/serve.sh --alias24       # force 24 GiB alias (coder12g pack)
#   bash coder/serve.sh --alias16       # force 16 GiB alias
#   MODEL_DIR=... ATS_ALIAS_DIR=... bash coder/serve.sh
#   DRY_RUN=1 bash coder/serve.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
BASE_PACK="${BASE_PACK:-$HOME/models/hf/DeepSeek-V4.1-Flash-1214-One-DGX-Spark}"
CODER12G_PACK="${CODER12G_PACK:-$HOME/models/hf/DeepSeek-V4.1-Flash-1214-One-DGX-Spark-coder12g}"
CODER8192_PACK="${CODER8192_PACK:-$HOME/models/hf/DeepSeek-V4.1-Flash-1214-One-DGX-Spark-coder8192}"
COLD16_DIR="${COLD16_DIR:-$HOME/.cache/dsv41-tf/alias-coder8192}"
COLD24_DIR="${COLD24_DIR:-$HOME/.cache/dsv41-tf/alias-coder12g-24g}"
NO_ALIAS="${NO_ALIAS:-0}"
ALIAS_DEFAULT=""
ARGS=()
for arg in "$@"; do
  case "$arg" in
    --base) MODEL_DIR="$BASE_PACK"; ALIAS_DEFAULT="$COLD16_DIR" ;;
    --no-alias) NO_ALIAS=1 ;;
    --coder12g) MODEL_DIR="$CODER12G_PACK"; ALIAS_DEFAULT="$COLD24_DIR" ;;
    --coder8192) MODEL_DIR="$CODER8192_PACK"; ALIAS_DEFAULT="$COLD16_DIR" ;;
    --alias24) ALIAS_DEFAULT="$COLD24_DIR" ;;
    --alias16) ALIAS_DEFAULT="$COLD16_DIR" ;;
    *) ARGS+=("$arg") ;;
  esac
done
export MODEL_DIR="${MODEL_DIR:-$CODER12G_PACK}"
if [[ -z "$ALIAS_DEFAULT" ]]; then
  case "$(basename "$MODEL_DIR")" in
    *-coder12g) ALIAS_DEFAULT="$COLD24_DIR" ;;
    *) ALIAS_DEFAULT="$COLD16_DIR" ;;
  esac
fi
if [[ "$NO_ALIAS" != 1 ]]; then
  export ATS_ALIAS_DIR="${ATS_ALIAS_DIR:-${COLD_DIR:-$ALIAS_DEFAULT}}"
else
  unset ATS_ALIAS_DIR
fi
[[ -f "$MODEL_DIR/model.safetensors.index.json" ]] || {
  echo "model pack not found at $MODEL_DIR" >&2
  echo "build it with coder/tools/select_upgrade.py + coder/tools/build_upgrade.py" >&2
  exit 1
}
if [[ -n "${ATS_ALIAS_DIR:-}" ]]; then
  [[ -f "$ATS_ALIAS_DIR/manifest.json" && -f "$ATS_ALIAS_DIR/experts.bin" ]] || {
    echo "cold alias not found at $ATS_ALIAS_DIR (run coder/tools/ats_build_cold.py)" >&2
    exit 1
  }
  echo "=== serving $MODEL_DIR with ATS cold alias $ATS_ALIAS_DIR"
fi
if [[ ${#ARGS[@]} -gt 0 ]]; then
  exec bash "$ROOT/start.sh" "${ARGS[@]}"
else
  exec bash "$ROOT/start.sh"
fi
