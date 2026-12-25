#!/usr/bin/env bash
# Prepare the default coding upgrade pack and ATS cold-expert alias.
#
#   bash coder/init.sh
#
# Downloads the Mia-AiLab 1.55 bpw base pack and the Jayleaton 2.25 bpw source
# (whole model) only when the local copy is missing or incomplete, then builds
# the coder12g upgrade pack and its 24 GiB cold-expert alias unless they already exist.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

BASE_REPO="${BASE_REPO:-Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark}"
BASE_PACK="${BASE_PACK:-$HOME/models/hf/DeepSeek-V4.1-Flash-1214-One-DGX-Spark}"
SOURCE_REPO="${SOURCE_REPO:-jayleaton/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw}"
SOURCE_REV="${SOURCE_REV:-41c972505348cffc34892f03d19af5aa9225d496}"
SOURCE_DIR="${SOURCE_DIR:-$HOME/.cache/huggingface/hub/models--jayleaton--DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw/snapshots/$SOURCE_REV}"
CODER_PACK="${CODER_PACK:-$HOME/models/hf/DeepSeek-V4.1-Flash-1214-One-DGX-Spark-coder12g}"
ALIAS_DIR="${ALIAS_DIR:-$HOME/.cache/dsv41-tf/alias-coder12g-24g}"
SELECTION="${SELECTION:-$ROOT/coder/bench/coder12g_selection.json}"
STATS="${STATS:-$ROOT/coder/route_stats/route_stats.json}"
BUDGET_GIB="${BUDGET_GIB:-24}"
ROWS="${ROWS:-7}"

die() { printf 'coder/init.sh: %s\n' "$*" >&2; exit 1; }
log() { printf '[coder/init] %s\n' "$*"; }

command -v hf >/dev/null || die "hf CLI not found: curl -LsSf https://hf.co/cli/install.sh | bash -s (or pip install -U huggingface_hub)"
command -v python3 >/dev/null || die "python3 not found"
python3 -c 'import numpy' 2>/dev/null || die "python3 numpy not found: pip install numpy"

model_complete() {
  local dir="$1"
  [[ -d "$dir" ]] || return 1
  python3 - "$dir" <<'PY' 2>/dev/null
import json, os, sys
d = sys.argv[1]
for f in ("config.json", "tokenizer.json", "model.safetensors.index.json"):
    if not os.path.isfile(os.path.join(d, f)) or os.path.getsize(os.path.join(d, f)) == 0:
        sys.exit(1)
idx = json.load(open(os.path.join(d, "model.safetensors.index.json"), encoding="utf-8"))
shards = sorted(set((idx.get("weight_map") or {}).values()))
missing = [s for s in shards if not os.path.isfile(os.path.join(d, s)) or os.path.getsize(os.path.join(d, s)) == 0]
sys.exit(0 if shards and not missing else 1)
PY
}

mkdir -p "$(dirname "$BASE_PACK")" "$(dirname "$SOURCE_DIR")" "$(dirname "$CODER_PACK")" "$(dirname "$ALIAS_DIR")"

if model_complete "$BASE_PACK"; then
  log "base pack already complete: $BASE_PACK (skipping download)"
else
  log "downloading base pack $BASE_REPO -> $BASE_PACK (~109 GiB; resumes)"
  hf download "$BASE_REPO" --local-dir "$BASE_PACK"
  model_complete "$BASE_PACK" || die "base pack incomplete after download: $BASE_PACK"
fi

if model_complete "$SOURCE_DIR"; then
  log "Jayleaton source model already complete: $SOURCE_DIR (skipping download)"
else
  log "downloading whole Jayleaton model $SOURCE_REPO @ $SOURCE_REV -> $SOURCE_DIR (~155 GiB; resumes)"
  hf download "$SOURCE_REPO" --revision "$SOURCE_REV" --local-dir "$SOURCE_DIR"
  model_complete "$SOURCE_DIR" || die "Jayleaton source model incomplete after download: $SOURCE_DIR"
fi

sel_tmp="$(mktemp)"
trap 'rm -f "$sel_tmp"' EXIT
python3 - "$SELECTION" "$BASE_PACK" "$SOURCE_DIR" "$sel_tmp" <<'PY'
import json, sys
path, base, source, out = sys.argv[1:]
d = json.load(open(path, encoding="utf-8"))
d["base"] = base
d["source"] = source
with open(out, "w", encoding="utf-8") as fh:
    json.dump(d, fh, indent=1)
PY

if model_complete "$CODER_PACK"; then
  log "coder12g pack already complete: $CODER_PACK (skipping build)"
else
  [[ ! -e "$CODER_PACK" ]] || die "$CODER_PACK exists but is incomplete; remove it and re-run"
  log "building coder12g pack (12 GiB logical upgrade) -> $CODER_PACK"
  python3 "$ROOT/coder/tools/build_upgrade.py" "$sel_tmp" "$CODER_PACK"
fi

if [[ -f "$ALIAS_DIR/manifest.json" && -s "$ALIAS_DIR/experts.bin" ]]; then
  log "cold alias already complete: $ALIAS_DIR (skipping build)"
else
  [[ ! -e "$ALIAS_DIR" ]] || die "$ALIAS_DIR exists but is incomplete; remove it and re-run"
  log "building ${BUDGET_GIB} GiB cold alias -> $ALIAS_DIR"
  python3 "$ROOT/coder/tools/ats_build_cold.py" \
    --model-dir "$CODER_PACK" \
    --out "$ALIAS_DIR" \
    --select-stats "$STATS" \
    --budget-gib "$BUDGET_GIB" \
    --rows "$ROWS" \
    --exclude-upgrades "$SELECTION"
fi

log "ready; serve with: bash coder/serve.sh"
