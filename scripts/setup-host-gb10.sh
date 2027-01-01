#!/usr/bin/env bash
# Idempotent one-time host tuning and readiness check for NVIDIA DGX Spark (GB10 unified memory).
#
# Usage:
#   sudo ./scripts/setup-host-gb10.sh          # write /etc/sysctl.d/90-gb10-unified-memory.conf, apply sysctl, drop caches & compact RAM (when dsv41 is stopped), and run readiness check
#   ./scripts/setup-host-gb10.sh --check       # read-only readiness check (no sudo required)
#   ./scripts/setup-host-gb10.sh --check --strict  # exit 1 if any readiness check warns
set -euo pipefail

usage() {
  awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
}

CHECK_ONLY=0
STRICT=0
for arg in "$@"; do
  case "$arg" in
    --check) CHECK_ONLY=1 ;;
    --strict) STRICT=1 ;;
    -h|--help) usage; exit 0 ;;
    *) printf '[setup-host-gb10] ERROR: unknown argument: %s\n' "$arg" >&2; exit 2 ;;
  esac
done

SYSCTL_FILE="${GB10_SYSCTL_FILE:-/etc/sysctl.d/90-gb10-unified-memory.conf}"
CMDLINE_FILE="${GB10_CMDLINE_FILE:-/proc/cmdline}"
MEMINFO_FILE="${GB10_MEMINFO_FILE:-/proc/meminfo}"
BUDDYINFO_FILE="${GB10_BUDDYINFO_FILE:-/proc/buddyinfo}"
WATERMARK_FILE="${GB10_WATERMARK_FILE:-/proc/sys/vm/watermark_boost_factor}"
SWAPPINESS_FILE="${GB10_SWAPPINESS_FILE:-/proc/sys/vm/swappiness}"
COMPACTION_FILE="${GB10_COMPACTION_FILE:-/proc/sys/vm/compaction_proactiveness}"
DROP_CACHES_FILE="${GB10_DROP_CACHES_FILE:-/proc/sys/vm/drop_caches}"
COMPACT_MEMORY_FILE="${GB10_COMPACT_MEMORY_FILE:-/proc/sys/vm/compact_memory}"
ATTIC_SOCKET="${ATTIC_SOCKET:-/run/spark-attic/attic.sock}"
ATTIC_KEY_FILE="${ATTIC_KEY_FILE:-/etc/spark-attic/key}"
CONTAINER_NAME="${CONTAINER_NAME:-dsv41-1017-exl3-tf}"

_c() { [[ -t "$1" ]] && printf '\033[%sm' "$2" || true; }
info() { printf '%s[setup-host-gb10]%s %s\n' "$(_c 1 '1;36')" "$(_c 1 0)" "$*"; }
ok()   { printf '  %s[OK]%s   %s\n' "$(_c 1 '1;32')" "$(_c 1 0)" "$*"; }
warn() { printf '  %s[WARN]%s %s\n' "$(_c 1 '1;33')" "$(_c 1 0)" "$*"; WARNS=$((WARNS + 1)); }
die()  { printf '%s[setup-host-gb10] ERROR:%s %s\n' "$(_c 2 '1;31')" "$(_c 2 0)" "$*" >&2; exit 1; }

read_val() {
  local f="$1"
  [[ -r "$f" ]] && tr -d '[:space:]' < "$f" 2>/dev/null || echo "?"
}

mem_available_mib() {
  [[ -r "$MEMINFO_FILE" ]] || { echo "?"; return 0; }
  awk '/^MemAvailable:/ {printf "%d\n", $2/1024}' "$MEMINFO_FILE" 2>/dev/null || echo "?"
}

mem_available_gib() {
  [[ -r "$MEMINFO_FILE" ]] || { echo "?"; return 0; }
  LC_ALL=C awk '/^MemAvailable:/ {printf "%.2f\n", $2/1048576}' "$MEMINFO_FILE" 2>/dev/null || echo "?"
}

normal_order9_plus() {
  [[ -r "$BUDDYINFO_FILE" ]] || { echo "?"; return 0; }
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
  ' "$BUDDYINFO_FILE" 2>/dev/null || echo "?"
}

dsv41_is_running() {
  if [[ -n "${GB10_DSV41_RUNNING:-}" ]]; then
    [[ "$GB10_DSV41_RUNNING" == 1 ]]
    return
  fi
  command -v docker >/dev/null 2>&1 || return 1
  [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null || true)" == true ]]
}

if (( ! CHECK_ONLY )); then
  if [[ "${EUID:-$(id -u)}" -ne 0 && -z "${GB10_ALLOW_NONROOT:-}" ]]; then
    die "run with sudo: sudo $0 (or pass --check for a read-only readiness check)"
  fi

  mkdir -p "$(dirname "$SYSCTL_FILE")"
  desired_sysctl=$(cat <<'EOF'
# One DGX Spark (GB10 unified memory) tuning for DeepSeek-V4.1-Flash-1214 TensorFold
# Prevents spurious watermark drops, swap thrashing, and kcompactd0 prefill stalls.
vm.watermark_boost_factor=0
vm.swappiness=1
vm.compaction_proactiveness=0
EOF
)
  if [[ -f "$SYSCTL_FILE" ]] && [[ "$(cat "$SYSCTL_FILE")" == "$desired_sysctl" ]]; then
    info "Sysctl config already up to date: $SYSCTL_FILE"
  else
    printf '%s\n' "$desired_sysctl" > "$SYSCTL_FILE"
    info "Wrote $SYSCTL_FILE"
  fi

  if [[ "$SYSCTL_FILE" == "/etc/sysctl.d/90-gb10-unified-memory.conf" ]] && command -v sysctl >/dev/null 2>&1; then
    sysctl --system >/dev/null
    info "Applied sysctl --system"
  else
    [[ -w "$WATERMARK_FILE" ]] && echo 0 > "$WATERMARK_FILE" || true
    [[ -w "$SWAPPINESS_FILE" ]] && echo 1 > "$SWAPPINESS_FILE" || true
    [[ -w "$COMPACTION_FILE" ]] && echo 0 > "$COMPACTION_FILE" || true
  fi

  if dsv41_is_running; then
    info "Container $CONTAINER_NAME is running: skipping drop_caches & compact_memory (cannot defragment pinned CUDA weights while running; run ./stop.sh && sudo $0 && ./start.sh)"
  else
    before_mib=$(mem_available_mib)
    o9_before=$(normal_order9_plus)
    sync 2>/dev/null || true
    if [[ -w "$DROP_CACHES_FILE" ]]; then
      echo 3 > "$DROP_CACHES_FILE"
    fi
    if [[ -w "$COMPACT_MEMORY_FILE" ]]; then
      echo 1 > "$COMPACT_MEMORY_FILE"
    fi
    after_mib=$(mem_available_mib)
    o9_after=$(normal_order9_plus)
    info "Dropped caches & compacted memory: MemAvailable ${before_mib} -> ${after_mib} MiB, zone Normal order-9+ ${o9_before} -> ${o9_after}"
  fi
fi

WARNS=0
info "GB10 Single-Spark Readiness Check"

# 1. Headless systemd default target
default_target="${GB10_SYSTEMD_TARGET:-}"
if [[ -z "$default_target" ]]; then
  if command -v systemctl >/dev/null 2>&1; then
    default_target=$(systemctl get-default 2>/dev/null || echo "unknown")
  else
    default_target="unknown"
  fi
fi
if [[ "$default_target" == "multi-user.target" ]]; then
  ok "systemd default target: multi-user.target (headless)"
else
  warn "systemd default target: $default_target (expected multi-user.target; run: sudo systemctl set-default multi-user.target && sudo reboot)"
fi

# 2. spark-attic display carveout daemon
if [[ -S "$ATTIC_SOCKET" && -e "$ATTIC_KEY_FILE" ]]; then
  ok "spark-attic: active ($ATTIC_SOCKET + $ATTIC_KEY_FILE)"
else
  warn "spark-attic: missing $ATTIC_SOCKET or $ATTIC_KEY_FILE (+2,044 MiB display carveout is REQUIRED for 1M KV + DSpark + Vision)"
fi

# 3. Kernel cmdline kho=off
cmdline=$(cat "$CMDLINE_FILE" 2>/dev/null || true)
if [[ "$cmdline" =~ (^|[[:space:]])kho=off([[:space:]]|$) ]]; then
  ok "kernel cmdline: kho=off present"
else
  warn "kernel cmdline: kho=off not found in $CMDLINE_FILE (required by spark-attic / clean GB10 memory)"
fi

# 4. GB10 unified-memory sysctls
wm=$(read_val "$WATERMARK_FILE")
sw=$(read_val "$SWAPPINESS_FILE")
cp=$(read_val "$COMPACTION_FILE")
if [[ "$wm" == "0" && "$sw" =~ ^[0-9]+$ && "$sw" -le 10 && "$cp" == "0" ]]; then
  ok "sysctls: watermark_boost_factor=$wm swappiness=$sw compaction_proactiveness=$cp"
else
  warn "sysctls: watermark_boost_factor=$wm swappiness=$sw compaction_proactiveness=$cp (expected 0 / 1 / 0; run: sudo ./scripts/setup-host-gb10.sh)"
fi
if [[ -f "$SYSCTL_FILE" ]]; then
  ok "persistent sysctl file: $SYSCTL_FILE"
else
  warn "persistent sysctl file missing: $SYSCTL_FILE (run: sudo ./scripts/setup-host-gb10.sh)"
fi

# 5. MemAvailable and zone Normal order-9+ (2 MiB contiguous blocks)
avail_gib=$(mem_available_gib)
avail_mib=$(mem_available_mib)
o9=$(normal_order9_plus)
if dsv41_is_running; then
  if [[ "$avail_gib" != "?" ]] && LC_ALL=C awk -v a="$avail_gib" 'BEGIN {exit !(a >= 5.0)}'; then
    ok "MemAvailable (server running): ${avail_gib} GiB (${avail_mib} MiB >= 5.0 GiB safe headroom)"
  else
    warn "MemAvailable (server running): ${avail_gib} GiB (${avail_mib} MiB < 5.0 GiB compaction cliff; stop background services, compact with server stopped, or use VISION=0 ./start.sh restart / KV_FP4=1 / POOL_TOKENS=524288)"
  fi
  if [[ "$o9" =~ ^[0-9]+$ ]] && (( o9 > 0 )); then
    ok "zone Normal order-9+ (2 MiB blocks, server running): $o9"
  else
    warn "zone Normal order-9+ (2 MiB blocks, server running): $o9 (fragmented; run ./stop.sh && sudo ./scripts/setup-host-gb10.sh && ./start.sh)"
  fi
else
  if [[ "$avail_gib" != "?" ]] && LC_ALL=C awk -v a="$avail_gib" 'BEGIN {exit !(a >= 110.0)}'; then
    ok "MemAvailable (server stopped): ${avail_gib} GiB (${avail_mib} MiB >= 110 GiB baseline)"
  else
    warn "MemAvailable (server stopped): ${avail_gib} GiB (${avail_mib} MiB < 110 GiB; stop other containers/apps before ./start.sh)"
  fi
  if [[ "$o9" =~ ^[0-9]+$ ]] && (( o9 >= 64 )); then
    ok "zone Normal order-9+ (2 MiB blocks, server stopped): $o9 (>= 64)"
  else
    warn "zone Normal order-9+ (2 MiB blocks, server stopped): $o9 (< 64; run sudo ./scripts/setup-host-gb10.sh or reboot to defragment RAM)"
  fi
fi

if (( WARNS == 0 )); then
  info "All GB10 host checks passed."
else
  info "Completed with $WARNS warning(s). If you encounter memory, prefill stall, or vision issues, try: VISION=0 ./start.sh restart"
  if (( STRICT )); then
    exit 1
  fi
fi
