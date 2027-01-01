#!/usr/bin/env bash
# Serve DeepSeek-V4.1-Flash-1214 (EXL3 mul1) on a single DGX Spark (TP=1, this machine only) with upstream TensorFold:
#   - Rank 0 (this Spark): tensorfold-dsv41 serve /model ... (OpenAI/Anthropic API on PORT)
# Usage: ./start.sh [restart] [extra tensorfold-dsv41 serve args]
#   DRY_RUN=1 ./start.sh       # print docker command without starting anything
#   FOREGROUND=1 ./start.sh    # stay attached to rank 0 logs (for systemd)
#   PREPARE=0 ./start.sh       # skip automatic scripts/prepare-tp1.sh check
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
export TP=1
source ./scripts/config.sh
source ./scripts/nodes.sh

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }
WAIT_TIMEOUT="${WAIT_TIMEOUT:-2400}"
MODE=start
case "${1:-}" in
  restart) MODE=restart; shift ;;
  help|-h|--help) usage; exit 0 ;;
esac

DRY=0; [[ "${DRY_RUN:-0}" == 1 ]] && DRY=1
[[ "$SESSION_DISK" =~ ^[01]$ ]] || die "SESSION_DISK must be 0 or 1, not $SESSION_DISK"
[[ -z "$SESSION_ASYNC" || "$SESSION_ASYNC" =~ ^[01]$ ]] || die "SESSION_ASYNC must be 0 or 1, not $SESSION_ASYNC"
[[ -z "$SESSION_DISK_FLOOR_GIB" || "$SESSION_DISK_FLOOR_GIB" =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "SESSION_DISK_FLOOR_GIB must be a non-negative number, not $SESSION_DISK_FLOOR_GIB"
[[ -z "$PREFILL_OWE_ALONE" || "$PREFILL_OWE_ALONE" =~ ^[01]$ ]] || die "PREFILL_OWE_ALONE must be 0 or 1, not $PREFILL_OWE_ALONE"
[[ -z "$PREFILL_OLDEST_PCT" || ( "$PREFILL_OLDEST_PCT" =~ ^(0|[1-9][0-9]{0,2})$ && PREFILL_OLDEST_PCT -le 100 ) ]] || die "PREFILL_OLDEST_PCT must be an integer from 0 to 100, not $PREFILL_OLDEST_PCT"
[[ "$PREPARED_ONLY" =~ ^[01]$ ]] || die "PREPARED_ONLY must be 0 or 1, not $PREPARED_ONLY"
[[ -z "$PREPARED_KEY" || "$PREPARED_KEY" =~ ^[0-9a-fA-F]{64}$ ]] || die "PREPARED_KEY must be a 64-character hex digest, not $PREPARED_KEY"
_prep_readers="${PREPARED_READERS:-${TF_DSV41_PREPARED_READERS:-}}"
[[ -z "$_prep_readers" || "$_prep_readers" =~ ^(1|2|4|8|16)$ ]] || die "PREPARED_READERS must be 1, 2, 4, 8 or 16, not $_prep_readers"
_engram_async="${ENGRAM_ASYNC:-${TF_DSV41_ENGRAM_ASYNC:-}}"
[[ -z "$_engram_async" || "$_engram_async" =~ ^[01]$ ]] || die "ENGRAM_ASYNC must be 0 or 1, not $_engram_async"
_engram_lanes="${ENGRAM_IO_LANES:-${TF_DSV41_ENGRAM_IO_LANES:-}}"
[[ -z "$_engram_lanes" || "$_engram_lanes" =~ ^[1-8]$ ]] || die "ENGRAM_IO_LANES must be 1 to 8, not $_engram_lanes"
_engram_depth="${ENGRAM_IO_DEPTH:-${TF_DSV41_ENGRAM_IO_DEPTH:-}}"
[[ -z "$_engram_depth" || "$_engram_depth" =~ ^(128|256|512|1024|2048|4096)$ ]] || die "ENGRAM_IO_DEPTH must be 128, 256, 512, 1024, 2048 or 4096, not $_engram_depth"
_engram_trace="${ENGRAM_TRACE:-${TF_DSV41_ENGRAM_TRACE:-}}"
[[ -z "$_engram_trace" || "$_engram_trace" =~ ^[01]$ ]] || die "ENGRAM_TRACE must be 0 or 1, not $_engram_trace"
unset _prep_readers _engram_async _engram_lanes _engram_depth _engram_trace
[[ "$ENGINE_MALLOC_TUNING" =~ ^[01]$ ]] || die "ENGINE_MALLOC_TUNING must be 0 or 1, not $ENGINE_MALLOC_TUNING"
[[ "$STREAM_LAZY" =~ ^[01]$ ]] || die "STREAM_LAZY must be 0 or 1, not $STREAM_LAZY"
[[ "$DROP_CACHES" =~ ^(auto|0|1)$ ]] || die "DROP_CACHES must be auto, 0 or 1, not $DROP_CACHES"
[[ "$COMPACT_MEMORY" =~ ^(auto|0|1)$ ]] || die "COMPACT_MEMORY must be auto, 0 or 1, not $COMPACT_MEMORY"
[[ "$TOOL_GRAMMAR" =~ ^[01]$ ]] || die "TOOL_GRAMMAR must be 0 or 1, not $TOOL_GRAMMAR"
[[ "$TOOL_NONE_GRAMMAR" =~ ^[01]$ ]] || die "TOOL_NONE_GRAMMAR must be 0 or 1, not $TOOL_NONE_GRAMMAR"
[[ "$TOOL_NAME_ALIAS" =~ ^[01]$ ]] || die "TOOL_NAME_ALIAS must be 0 or 1, not $TOOL_NAME_ALIAS"
for _v in THINKING_BUDGET_LOW THINKING_BUDGET_MEDIUM; do
  [[ "${!_v}" =~ ^(0|[1-9][0-9]{0,9})$ ]] && (( ${!_v} <= 4294967295 )) || die "$_v must be an integer from 0 to 4294967295, not ${!_v}"
done
unset _v
_kv_fp4="${KV_FP4:-${TF_DSV41_KV_FP4:-}}"
[[ -z "$_kv_fp4" || "$_kv_fp4" =~ ^[01]$ ]] || die "KV_FP4 must be 0 or 1, not $_kv_fp4"
unset _kv_fp4
check_prefill_fast
_copy_max="${COPY_MAX_ROWS:-${TF_DSV41_COPY_MAX_ROWS:-}}"
[[ -z "$_copy_max" || "$_copy_max" =~ ^(16|32|48|64)$ ]] || die "COPY_MAX_ROWS must be 16, 32, 48 or 64, not $_copy_max"
unset _copy_max
_pf_ix="${PF_IX:-${TF_DSV41_PF_IX:-}}"
[[ -z "$_pf_ix" || "$_pf_ix" =~ ^[01]$ ]] || die "PF_IX must be 0 or 1, not $_pf_ix"
[[ "$_pf_ix" != 1 || "$STREAM_RB" == 2 ]] || die "PF_IX=1 requires STREAM_RB=2"
unset _pf_ix
for _v in DRAFT_TOPK COPY_R32 L39_PRUNE CED_FOLD DS_COMPACT_ADAPT Q_DECAY; do
  _tf="TF_DSV41_${_v}"
  _val="${!_v:-${!_tf:-}}"
  [[ -z "$_val" || "$_val" =~ ^[01]$ ]] || die "$_v must be 0 or 1, not $_val"
done
unset _v _tf _val
[[ -z "$TEMPERATURE" || "$TEMPERATURE" =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "TEMPERATURE must be a non-negative number, not $TEMPERATURE"
[[ -z "$TOP_P" || "$TOP_P" =~ ^(0\.[0-9]*[1-9][0-9]*|1(\.0+)?)$ ]] || die "TOP_P must be a decimal above 0 and at most 1, not $TOP_P"
[[ -z "$TOP_K" || "$TOP_K" =~ ^(0|[1-9][0-9]{0,6})$ ]] || die "TOP_K must be a non-negative integer, not $TOP_K"
[[ -z "$MIN_P" || "$MIN_P" =~ ^(0(\.[0-9]+)?|1(\.0+)?)$ ]] || die "MIN_P must be a decimal from 0 to 1, not $MIN_P"
for v in CONTEXT POOL_TOKENS PARALLEL MAX_TOKENS; do
  [[ "${!v}" =~ ^[1-9][0-9]*$ ]] || die "$v must be a positive integer, not ${!v}"
done
(( CONTEXT <= 1048576 )) || die "CONTEXT is at most 1048576, not $CONTEXT"
(( PARALLEL <= 16 )) || die "PARALLEL is 1 to 16, not $PARALLEL"
[[ -z "$REASONING_EFFORT" || "$REASONING_EFFORT" =~ ^(low|medium|high|xhigh|max)$ ]] || die "REASONING_EFFORT must be low, medium, high, xhigh or max"

# Rank 0 command
SERVE=(tensorfold-dsv41 serve /model --host "$HOST" --port "$PORT" --name "$SERVED_NAME"
       --context "$CONTEXT" --parallel "$PARALLEL" --max-tokens "$MAX_TOKENS")
[[ "$THINKING" != 0 ]] || SERVE+=(--no-thinking)
[[ "$DRAFTS" != 0 ]] || SERVE+=(--no-drafts)
[[ -z "$REASONING_EFFORT" ]] || SERVE+=(--reasoning-effort "$REASONING_EFFORT")
[[ "${THINKING_BUDGET_LOW:-0}" == 0 ]] || SERVE+=(--thinking-budget-low "$THINKING_BUDGET_LOW")
[[ "${THINKING_BUDGET_MEDIUM:-0}" == 0 ]] || SERVE+=(--thinking-budget-medium "$THINKING_BUDGET_MEDIUM")
if [[ "${LOOP_GUARD_STOP:-0}" == 1 ]]; then
  SERVE+=(--loop-guard-stop)
elif [[ "${LOOP_GUARD:-0}" == 1 ]]; then
  SERVE+=(--loop-guard)
fi
[[ -z "$TEMPERATURE" ]] || SERVE+=(--temperature "$TEMPERATURE")
[[ -z "$TOP_P" ]] || SERVE+=(--top-p "$TOP_P")
[[ -z "$TOP_K" ]] || SERVE+=(--top-k "$TOP_K")
[[ -z "$MIN_P" ]] || SERVE+=(--min-p "$MIN_P")
[[ "$API_KEY" != 1 ]] || SERVE+=(--api-key-file "$API_KEY_IN_CONTAINER")
SERVE+=("$@")

RECIPE_VERSION="$(tr -d '[:space:]' < "$PWD/VERSION" 2>/dev/null || echo dev)"
B=$'\033[1m'; M=$'\033[1;35m'; G=$'\033[1;32m'; D=$'\033[2m'; R=$'\033[0m'
[[ -t 1 ]] || { B=; M=; G=; D=; R=; }
source ./scripts/banner.sh
echo
banner
printf '\n%s  Recipe v%s · TensorFold (ashhart/TensorFold @ %s) · %s%s\n' "$M" "$RECIPE_VERSION" "${TF_REF:0:8}" "$SERVED_NAME" "$R"
printf '%s  %s · 1 x DGX Spark (TP=1) · %s slots · %s ctx / %s pool · EXL3 mul1 · port %s%s\n\n' \
  "$D" "$MODEL_NAME" "$PARALLEL" "$CONTEXT" "$POOL_TOKENS" "$PORT" "$R"

STEPS=5
step() { printf '%s[%s/%s]%s %s%s%s\n' "$M" "$1" "$STEPS" "$R" "$B" "$2" "$R"; }

command -v docker >/dev/null || die "docker is not installed"
mkdir -p "$STATE_DIR" "$LOG_DIR" "$PREPARED_DIR" "$RUNTIME_CACHE_DIR" "$RUNTIME_CACHE_DIR/file-digests"
[[ "$SESSION_DISK" != 1 ]] || mkdir -p "$SESSIONS_DIR"
exec 8>"$STATE_DIR/start.lock"
flock -n 8 || die "another start script is already running; wait for it to finish"
(( DRY )) && log "DRY_RUN=1: printing docker commands; nothing is stopped, started or prepared"

API_HOST="$HOST"; [[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] && API_HOST=127.0.0.1
URL="http://$API_HOST:$PORT"
running_here() { [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" == true ]]; }
exists_here()  { docker inspect "$CONTAINER_NAME" >/dev/null 2>&1; }

stop_local() {
  if exists_here; then
    log "Stopping existing local container $CONTAINER_NAME"
    docker stop -t "${STOP_TIMEOUT:-30}" "$CONTAINER_NAME" >/dev/null 2>&1 || true
    save_log "$LOG_DIR" 0 "$CONTAINER_NAME" "$LOG_KEEP" >/dev/null 2>&1 || true
    docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  fi
  docker rm -f "${VISION_CONTAINER:-dsv41-vision}" >/dev/null 2>&1 || true
  "$PWD/scripts/memguard.sh" stop "$STATE_DIR/memguard.pid" 2>/dev/null || true
}

await_local_memory() {
  local waited=0
  while :; do
    HERE_GB=$(mem_available_gib)
    awk -v a="$HERE_GB" -v m="$MIN_AVAIL_GIB" 'BEGIN {exit !(a >= m)}' && return 0
    (( waited < MIN_AVAIL_WAIT_S )) || return 1
    sleep 2
    waited=$((waited + 2))
  done
}

if (( ! DRY )) && [[ "$MODE" == start ]] && running_here; then
  state=$(prepared_state) || die "cannot compute prepared_state"
  [[ "$state" == "$(cat "$PREPARED_MARKER" 2>/dev/null)" ]] || \
    die "requested configuration differs from running server; run ./start.sh restart"
  log "$CONTAINER_NAME is already running on this Spark (port $PORT). Use ./start.sh restart or ./stop.sh."
  exit 0
fi

# ---------------------------------------------------------------- 1. setup
step 1 "Setup (TP=1): image, mul1 weights, packed Engram shards, and Triton AOT assets"
need_prepare=0
case "${PREPARE:-auto}" in
  1) need_prepare=1 ;;
  0) ;;
  *) state=$(prepared_state) || die "cannot compute prepared_state"
     [[ "$state" == "$(cat "$PREPARED_MARKER" 2>/dev/null)" ]] || need_prepare=1 ;;
esac
if (( need_prepare )); then
  if (( DRY )); then
    log "DRY_RUN: scripts/prepare-tp1.sh would run now"
    if [[ ! -s "$MODEL_DIR/model.safetensors.index.json" && "${AUTO_DOWNLOAD:-1}" == 1 ]]; then
      log "DRY_RUN: would auto-download $MODEL_REPO -> $MODEL_DIR"
    fi
  else
    if running_here; then
      log "Stopping running server before preparation"
      stop_local
    fi
    ./scripts/prepare-tp1.sh
  fi
else
  log "Ready: $IMAGE, $MODEL_NAME, packed TP=1 Engram shards, and assets"
fi
docker image inspect "$IMAGE" >/dev/null 2>&1 || (( DRY )) || die "image $IMAGE missing"

# ---------------------------------------------------------------- 2. checks
step 2 "Checks: previous server, port, memory (local only)"
_kv_fmt="fp8"
[[ "${KV_FP4:-${TF_DSV41_KV_FP4:-0}}" != 1 ]] || _kv_fmt="fp4"
_kv_gib=$(kv_pool_gib)
log "Memory guardrails: pool=$POOL_TOKENS tokens (${_kv_fmt}, ~${_kv_gib} GiB, context=$CONTEXT, parallel=$PARALLEL), floors hard=${FLOOR_HARD_GIB} / graph=${GRAPH_FLOOR_GIB} GiB, caches graphs_max=${GRAPHS_MAX} draft_graphs_max=${DRAFT_GRAPHS_MAX} programs_max=${PROGRAMS_MAX}, memguard=${MEMGUARD_GIB} GiB"
if [[ "$_kv_fmt" == fp4 ]] && (( POOL_TOKENS > 1572864 )); then
  warn "POOL_TOKENS=$POOL_TOKENS with KV_FP4=1 (~${_kv_gib} GiB) may exhaust single-Spark headroom; <=1572864 (~1.89 GiB) fits comfortably in the 2,044 MiB spark-attic carveout."
fi
if (( _POOL_TOKENS_DEFAULTED && CONTEXT < 1048576 )); then
  _suggested_pool=$(( ((CONTEXT + 511) / 512) * 512 * PARALLEL ))
  warn "CONTEXT=$CONTEXT limits each stream, but the shared KV pool is still POOL_TOKENS=$POOL_TOKENS."
  if (( _suggested_pool < POOL_TOKENS )); then
    warn "Set POOL_TOKENS=$_suggested_pool (or lower) as well to reclaim KV RAM."
  fi
fi
unset _kv_fmt _kv_gib _suggested_pool

gb10_normal_order9_plus() {
  local buddy_file="${GB10_BUDDYINFO_FILE:-/proc/buddyinfo}"
  [[ -r "$buddy_file" ]] || { echo "?"; return 0; }
  awk '
    {
      for (i = 1; i <= NF; i++) {
        if ($i == "zone" && $(i+1) == "Normal") {
          for (j = i + 2 + 9; j <= NF; j++) sum += $j
          found = 1
          break
        }
      }
    }
    END { if (found) printf "%d\n", sum + 0; else print "?" }
  ' "$buddy_file" 2>/dev/null || echo "?"
}

gb10_prelaunch_mem_hygiene() {
  local before after sw cp o9_before o9_after dropped=0 compacted=0
  local meminfo_file="${GB10_MEMINFO_FILE:-/proc/meminfo}"
  local sw_file="${GB10_SWAPPINESS_FILE:-/proc/sys/vm/swappiness}"
  local cp_file="${GB10_COMPACTION_FILE:-/proc/sys/vm/compaction_proactiveness}"
  local drop_file="${GB10_DROP_CACHES_FILE:-/proc/sys/vm/drop_caches}"
  local compact_file="${GB10_COMPACT_MEMORY_FILE:-/proc/sys/vm/compact_memory}"
  before=$(awk '/^MemAvailable:/ {printf "%d", $2/1024}' "$meminfo_file" 2>/dev/null || echo "?")
  sw=$(cat "$sw_file" 2>/dev/null || echo "?")
  cp=$(cat "$cp_file" 2>/dev/null || echo "?")
  o9_before=$(gb10_normal_order9_plus)
  if [[ "$DROP_CACHES" != 0 ]]; then
    sync 2>/dev/null || true
    if [[ -w "$drop_file" ]]; then
      if echo 3 > "$drop_file" 2>/dev/null; then dropped=1; fi
    elif [[ "$drop_file" == "/proc/sys/vm/drop_caches" ]] && command -v sudo >/dev/null 2>&1; then
      if sudo -n sh -c 'echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null; then dropped=1; fi
    fi
  fi
  if [[ "$COMPACT_MEMORY" != 0 ]]; then
    if [[ -w "$compact_file" ]]; then
      if echo 1 > "$compact_file" 2>/dev/null; then compacted=1; fi
    elif [[ "$compact_file" == "/proc/sys/vm/compact_memory" ]] && command -v sudo >/dev/null 2>&1; then
      if sudo -n sh -c 'echo 1 > /proc/sys/vm/compact_memory' 2>/dev/null; then compacted=1; fi
    fi
  fi
  after=$(awk '/^MemAvailable:/ {printf "%d", $2/1024}' "$meminfo_file" 2>/dev/null || echo "?")
  o9_after=$(gb10_normal_order9_plus)
  echo "$dropped $compacted $before $after $sw $cp $o9_before $o9_after"
}

gb10_warn_compact_memory() {
  local compacted="${1:-0}" o9_after="${2:-?}"
  [[ "$COMPACT_MEMORY" != 0 ]] || return 0
  [[ "$compacted" != 1 ]] || return 0
  if [[ "$o9_after" =~ ^[0-9]+$ ]] && (( o9_after < 64 )); then
    warn "GB10 unified memory: zone Normal order-9+ (2 MiB) blocks=${o9_after} (< 64) and /proc/sys/vm/compact_memory is not writable; fragmented RAM can cut cold prefill speed in half. Run before ./start.sh: echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null && echo 1 | sudo tee /proc/sys/vm/compact_memory >/dev/null (or: sudo ./scripts/setup-host-gb10.sh)"
  elif [[ "$COMPACT_MEMORY" == 1 ]]; then
    warn "GB10 memory compaction skipped (needs root or passwordless sudo for /proc/sys/vm/compact_memory; zone Normal order-9+=${o9_after})"
  fi
}

gb10_warn_sysctl_hygiene() {
  local sw="${1:-?}" cp="${2:-?}"
  if [[ "$sw" =~ ^[0-9]+$ ]] && (( sw > 10 )); then
    warn "GB10 unified memory: vm.swappiness=$sw (>10); set vm.swappiness=1 to prevent swap thrashing (or run: sudo ./scripts/setup-host-gb10.sh)"
  fi
  if [[ "$cp" =~ ^[0-9]+$ ]] && (( cp > 0 )); then
    warn "GB10 unified memory: vm.compaction_proactiveness=$cp (>0); set vm.compaction_proactiveness=0 to prevent kcompactd0 prefill stalls (or run: sudo ./scripts/setup-host-gb10.sh)"
  fi
}

gb10_warn_postload_headroom() {
  local avail_gib="${1:-}"
  [[ "$avail_gib" =~ ^[0-9]+([.][0-9]+)?$ ]] || return 0
  if LC_ALL=C awk -v a="$avail_gib" 'BEGIN {exit !(a < 5.0)}'; then
    warn "GB10 unified memory: post-boot MemAvailable=${avail_gib} GiB (< 5.0 GiB compaction cliff); cold prefill can stall under kcompactd0/NVRM pressure. Run sudo ./scripts/setup-host-gb10.sh (sysctls + compact_memory) with the server stopped, stop unused background services, or free headroom with VISION=0 ./start.sh restart, KV_FP4=1, or POOL_TOKENS=524288."
  fi
}

gb10_warn_local_overrides() {
  local local_file="${GB10_LOCAL_SH_FILE:-$PWD/scripts/local.sh}"
  [[ -r "$local_file" ]] || return 0
  local key flagged=()
  while IFS= read -r key; do
    case "$key" in
      IMAGE) flagged+=("IMAGE=${IMAGE:-}") ;;
      PREFILL_ROWS) [[ "${PREFILL_ROWS:-2048}" == 2048 ]] || flagged+=("PREFILL_ROWS=${PREFILL_ROWS:-}") ;;
      ENGRAM_CACHE) [[ "${ENGRAM_CACHE:-262144}" =~ ^[0-9]+$ && ENGRAM_CACHE -ge 262144 ]] || flagged+=("ENGRAM_CACHE=${ENGRAM_CACHE:-}") ;;
      GRAPHS_MAX) [[ "${GRAPHS_MAX:-24}" =~ ^[0-9]+$ && GRAPHS_MAX -ge 24 ]] || flagged+=("GRAPHS_MAX=${GRAPHS_MAX:-}") ;;
      DRAFT_GRAPHS_MAX) [[ "${DRAFT_GRAPHS_MAX:-16}" =~ ^[0-9]+$ && DRAFT_GRAPHS_MAX -ge 16 ]] || flagged+=("DRAFT_GRAPHS_MAX=${DRAFT_GRAPHS_MAX:-}") ;;
      ENGINE_MALLOC_TUNING) [[ "${ENGINE_MALLOC_TUNING:-1}" == 1 ]] || flagged+=("ENGINE_MALLOC_TUNING=${ENGINE_MALLOC_TUNING:-}") ;;
      STREAM_LAZY) [[ "${STREAM_LAZY:-1}" == 1 ]] || flagged+=("STREAM_LAZY=${STREAM_LAZY:-}") ;;
      COMPACT_MEMORY) [[ "${COMPACT_MEMORY:-auto}" != 0 ]] || flagged+=("COMPACT_MEMORY=0") ;;
      DROP_CACHES) [[ "${DROP_CACHES:-auto}" != 0 ]] || flagged+=("DROP_CACHES=0") ;;
    esac
  done < <(awk '
    /^[[:space:]]*#/ || /^[[:space:]]*$/ { next }
    {
      line = $0
      sub(/^[[:space:]]*(export[[:space:]]+)?/, "", line)
      if (match(line, /^[A-Za-z_][A-Za-z0-9_]*=/)) {
        k = substr(line, 1, RLENGTH - 1)
        if (!seen[k]++) print k
      }
    }
  ' "$local_file")
  if (( ${#flagged[@]} > 0 )); then
    warn "scripts/local.sh overrides default TP=1 speed/upgrade setting(s): ${flagged[*]} — remove stale lines after git pull to get full out-of-the-box speeds and automatic Docker rebuilds."
  fi
}

gb10_warn_local_overrides
if (( ! DRY )); then
  if exists_here; then stop_local; fi
  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  if ss -ltn "sport = :$PORT" 2>/dev/null | grep -q LISTEN; then
    die "port $PORT is already in use: $(ss -ltnp "sport = :$PORT" 2>/dev/null | tail -n +2)"
  fi
  _mres=$(gb10_prelaunch_mem_hygiene 2>/dev/null) || _mres="0 0 ? ? ? ? ? ?"
  read -r _mdrop _mcomp _mbef _maft _msw _mcp _mo9b _mo9a <<< "$_mres"
  if [[ "$DROP_CACHES" != 0 ]]; then
    if [[ "$_mdrop" == 1 ]]; then
      log "GB10 page-cache flush: MemAvailable ${_mbef} -> ${_maft} MiB (swappiness=${_msw}, compaction_proactiveness=${_mcp})"
    elif [[ "$DROP_CACHES" == 1 ]]; then
      warn "GB10 page-cache flush skipped (needs passwordless sudo for /proc/sys/vm/drop_caches; MemAvailable=${_maft} MiB, swappiness=${_msw}, compaction_proactiveness=${_mcp})"
    fi
  fi
  if [[ "$COMPACT_MEMORY" != 0 && "$_mcomp" == 1 ]]; then
    log "GB10 memory compaction: zone Normal order-9+ ${_mo9b} -> ${_mo9a} (MemAvailable=${_maft} MiB)"
  fi
  gb10_warn_compact_memory "$_mcomp" "$_mo9a"
  gb10_warn_sysctl_hygiene "$_msw" "$_mcp"
  unset _mres _mdrop _mcomp _mbef _maft _msw _mcp _mo9b _mo9a
  if (( MIN_AVAIL_GIB > 0 )); then
    await_local_memory || true
    here_gb=$HERE_GB
    if awk -v a="$here_gb" -v m="$MIN_AVAIL_GIB" 'BEGIN {exit !(a < m)}'; then
      die "only $here_gb GiB memory available here, $MIN_AVAIL_GIB GiB needed (MIN_AVAIL_GIB=0 skips this check)"
    fi
  fi
  memguard_start
fi

# ---------------------------------------------------------------- 3. launch
foreground() {
  local code
  trap 'stop_local; exit 130' INT TERM
  docker logs -f "$CONTAINER_NAME" || true
  code=$(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME" 2>/dev/null || echo 1)
  exit "$code"
}

VISION_BIND="${VISION_HOST:-127.0.0.1}"
if [[ "${VISION_NATIVE:-0}" != 1 || -n "${VISION_ADDR:-}" ]]; then
  VISION_ADDR="${VISION_ADDR:-$VISION_BIND:$VISION_PORT}"
fi

dsv41_engine_env ENGINE_ENV
ENGINE_ENV+=("TF_TP_DEVICE=0")

RUN_ARGS="--init --gpus all --ipc=host --network host --ulimit memlock=-1 --ulimit stack=67108864 --cap-add IPC_LOCK"
[[ -z "$LOG_MAX_SIZE" ]] || RUN_ARGS+=" --log-driver json-file --log-opt max-size=$LOG_MAX_SIZE --log-opt max-file=$LOG_MAX_FILE"

SECCOMP_LOCAL="$PWD/scripts/seccomp-io-uring.json"
SECCOMP_ARG_LOCAL=""
if [[ "${SECCOMP_IO_URING:-1}" == 1 && -s "$SECCOMP_LOCAL" ]]; then
  SECCOMP_ARG_LOCAL="--security-opt seccomp=$SECCOMP_LOCAL"
fi

AUTH=()
if [[ "$API_KEY" == 1 ]]; then
  if (( DRY )); then log "DRY_RUN: API_KEY=1 would read $API_KEY_FILE"
  else api_key_ensure; AUTH=(-H "@$(api_header_file)"); fi
fi

ATTIC_ENABLED=0
case "${ATTIC:-auto}" in
  1)
    if (( ! DRY )) && { [[ ! -S "$ATTIC_SOCKET" || ! -e "$ATTIC_KEY_FILE" ]]; }; then
      die "ATTIC=1 requires $ATTIC_SOCKET and $ATTIC_KEY_FILE (install/start spark-attic on this Spark)"
    fi
    ATTIC_ENABLED=1 ;;
  0) ATTIC_ENABLED=0 ;;
  auto)
    if [[ -S "$ATTIC_SOCKET" && -e "$ATTIC_KEY_FILE" ]]; then ATTIC_ENABLED=1; fi ;;
  *) die "ATTIC must be auto, 0, or 1 (got: $ATTIC)" ;;
esac

step 3 "Launch: container $CONTAINER_NAME (TP=1, this Spark only)"

if [[ "${VISION:-0}" == 1 ]]; then
  if [[ "${VISION_NATIVE:-0}" == 1 && -z "${VISION_ADDR:-}" ]]; then
    if (( DRY )); then
      log "[dry-run] vision: native embedded streaming BF16 CUDA (0 MiB idle, no sidecar container)"
    else
      docker rm -f "$VISION_CONTAINER" >/dev/null 2>&1 || true
      log "Vision: native embedded streaming BF16 CUDA encoder (0 MiB idle, no sidecar container)"
    fi
  elif (( DRY )); then
    log "[dry-run] vision sidecar $VISION_CONTAINER on $VISION_BIND:$VISION_PORT (max_images=$VISION_MAX_IMAGES, max_rows=$VISION_MAX_ROWS)"
  else
    docker rm -f "$VISION_CONTAINER" >/dev/null 2>&1 || true
    log "Vision sidecar: $VISION_CONTAINER on $VISION_BIND:$VISION_PORT (up to $VISION_MAX_IMAGES images/frames, $VISION_MAX_ROWS max rows)"
    _vis_script="/vision/vision_encoder.py"
    [[ "${VISION_PROXY:-0}" != 1 ]] || _vis_script="/vision/vision_proxy.py"
    docker run -d --name "$VISION_CONTAINER" --init --gpus all --network host --memory=6g \
      -e "VISION_PRELOAD=${VISION_PRELOAD:-0}" \
      -e "VISION_STREAM=${VISION_STREAM:-1}" \
      -e "VISION_CACHE_MIB=${VISION_CACHE_MIB:-128}" \
      -e "VISION_RECOVER_TRUNCATED_JPEG=${VISION_RECOVER_TRUNCATED_JPEG:-1}" \
      -e "PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64,garbage_collection_threshold:0.6" \
      -e "MALLOC_ARENA_MAX=2" \
      -e "MALLOC_MMAP_THRESHOLD_=131072" \
      -e "MALLOC_TRIM_THRESHOLD_=131072" \
      -v "$MODEL_DIR:/model:ro" \
      -v "$PWD/tools/vision:/vision:ro" \
      --entrypoint python3 \
      "$IMAGE" "$_vis_script" \
        --model /model --host "$VISION_BIND" --port "$VISION_PORT" \
        --max-images "$VISION_MAX_IMAGES" --max-rows "$VISION_MAX_ROWS" \
        --idle-unload-s "${VISION_IDLE_UNLOAD_S:-60}" >/dev/null
    for _ in $(seq 1 "$VISION_WAIT"); do
      ss -ltn "sport = :$VISION_PORT" 2>/dev/null | grep -q LISTEN && break
      sleep 1
    done
    ss -ltn "sport = :$VISION_PORT" 2>/dev/null | grep -q LISTEN || die "vision sidecar failed to listen on $VISION_BIND:$VISION_PORT (check: docker logs $VISION_CONTAINER)"
  fi
fi

here=(docker run -d --name "$CONTAINER_NAME" $RUN_ARGS $SECCOMP_ARG_LOCAL
      -v "$MODEL_DIR:/model:ro"
      -v "$HEAD_ENGRAM_DIR:/engram:ro"
      -v "$ASSETS_DIR:/assets:ro"
      -v "$PREPARED_DIR:/prepared"
      -v "$RUNTIME_CACHE_DIR:/cache")
if [[ "$SESSION_DISK" == 1 ]]; then here+=(-v "$SESSIONS_DIR:/sessions"); fi
if [[ "$API_KEY" == 1 ]]; then here+=(-v "$API_KEY_FILE:$API_KEY_IN_CONTAINER:ro"); fi
if (( ATTIC_ENABLED )); then
  log "Display carveout (spark-attic): enabled (${ATTIC_MIB} MiB via $ATTIC_SOCKET)"
  here+=(-v "$(dirname "$ATTIC_SOCKET"):$(dirname "$ATTIC_SOCKET")"
         -v "$ATTIC_KEY_FILE:$ATTIC_KEY_FILE:ro"
         -e "TF_CUDA_CARVEOUT=1"
         -e "TF_CUDA_CARVEOUT_SOURCE=daemon"
         -e "TF_CUDA_CARVEOUT_SOCKET=$ATTIC_SOCKET"
         -e "TF_CUDA_CARVEOUT_KEY_FILE=$ATTIC_KEY_FILE"
         -e "TF_CUDA_CARVEOUT_MIB=$ATTIC_MIB")
fi
for x in "${ENGINE_ENV[@]}" "TF_TP_RANK=0"; do here+=(-e "$x"); done
here+=("$IMAGE" "${SERVE[@]}")

if (( DRY )); then
  printf '[dry-run] rank 0 here (TP=1):\n  %s\n' "$(printf '%q ' "${here[@]}")"
  exit 0
fi
log "Rank 0 here (TP=1): ${SERVE[*]}"
"${here[@]}" >/dev/null
[[ "${FOREGROUND:-0}" != 1 ]] || foreground

# ---------------------------------------------------------------- 4. load
step 4 "Loading: EXL3 mul1 weights, Engram tables, and KV pool (TP=1)"
docker logs -f "$CONTAINER_NAME" 2>&1 | sed -u "s/^/  ${D}│${R} /" &
LOGS_PID=$!
trap 'kill $LOGS_PID 2>/dev/null || true' EXIT
fail() {
  kill $LOGS_PID 2>/dev/null || true
  die "$1"
}
start=$SECONDS
until curl -sf --max-time 5 "${AUTH[@]}" "$URL/v1/models" >/dev/null 2>&1; do
  running_here || fail "rank 0 exited (code $(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME")) before it was ready"
  (( SECONDS - start < WAIT_TIMEOUT )) || fail "not ready after ${WAIT_TIMEOUT}s (WAIT_TIMEOUT)"
  sleep 5
done
kill $LOGS_PID 2>/dev/null || true
log "Server answered after $((SECONDS - start))s"

# ---------------------------------------------------------------- 5. smoke test
step 5 "Smoke test: one chat completion"
if smoke=$(curl -s --max-time 300 "${AUTH[@]}" "$URL/v1/chat/completions" -H 'Content-Type: application/json' \
             -d "{\"model\": \"$SERVED_NAME\", \"max_tokens\": 16, \"temperature\": 0, \"chat_template_kwargs\": {\"enable_thinking\": false}, \"messages\": [{\"role\": \"user\", \"content\": \"What is 17 * 23? Reply with the number only.\"}]}" |
           python3 -c 'import json,sys; r = json.load(sys.stdin); c = r["choices"][0]["message"].get("content") or ""; assert c.strip(); print(repr(c.strip()[:40]) + ",", r["usage"]["completion_tokens"], "tokens")' 2>/dev/null); then
  log "OK: $smoke"
else
  fail "the smoke test request failed; the server is still running"
fi

mem_here=$(mem_available_gib)
if awk -v g="$MEMGUARD_GIB" 'BEGIN {exit !(g > 0)}'; then
  log "Memory after load: ${mem_here} GiB available here (memguard floor: $MEMGUARD_GIB GiB)"
fi
gb10_warn_postload_headroom "$mem_here"

IP=$(hostname -I 2>/dev/null | awk '{print $1}')
[[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] || IP="$HOST"
printf '\n%s  ✔ %s is now LIVE! (TP=1) on port %s%s\n\n' "$G" "$SERVED_NAME" "$PORT" "$R"
cat <<EOF
    Recipe   v$RECIPE_VERSION (One DGX Spark TP=1)
    API      http://${IP:-<spark-address>}:$PORT/v1   (model: $SERVED_NAME)
    Engine   ashhart/TensorFold @ ${TF_REF:0:12} (dsv41-serve, TP=1)
    Weights  $MODEL_DIR (EXL3 mul1)
    Window   $CONTEXT tokens · $PARALLEL slots · pool $POOL_TOKENS · drafts $( [[ "$DRAFTS" == 1 ]] && echo on || echo off) · vision $( [[ "$VISION" == 1 ]] && { [[ "${VISION_NATIVE:-0}" == 1 && -z "${VISION_ADDR:-}" ]] && echo native || echo sidecar; } || echo off)
    Logs     docker logs -f $CONTAINER_NAME
    Restart  ./start.sh restart
    Stop     ./stop.sh

EOF
