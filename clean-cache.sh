#!/bin/sh
# clean-cache.sh -- pick which dsv41-tensorfold caches to wipe (POSIX sh).
# Model files (MODEL_DIR / ~/Downloads/llm/...) are never touched here.
# Paths follow scripts/config.sh defaults; env overrides (CACHE_ROOT / STATE_DIR /
# HF_HOME / HF_CACHE / SPILL_DIR) are respected if exported before the call.
set -eu

CACHE_ROOT="${CACHE_ROOT:-$HOME/.cache/dsv41-tensorfold}"
STATE_DIR="${STATE_DIR:-$HOME/.local/state/dsv41-tensorfold}"
HF_CACHE="${HF_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}}"
SPILL_DIR="${SPILL_DIR:-$(dirname "$HF_CACHE")/dsv41-tensorfold-spill}"

show_size() {
  for _p in "$@"; do
    if [ -e "$_p" ]; then
      du -sh "$_p" 2>/dev/null || true
    else
      echo "0	$_p (absent)"
    fi
  done
}

rm_guard() {
  # only remove paths under $HOME; refuse anything else
  for _p in "$@"; do
    [ -e "$_p" ] || continue
    case "$_p" in
      "$HOME"/*)
        if rm -rf -- "$_p" 2>/dev/null; then
          echo "removed: $_p"
        elif sudo rm -rf -- "$_p"; then
          echo "removed (sudo): $_p"
        else
          echo "FAILED: $_p" >&2
        fi
        ;;
      *) echo "refuse (outside HOME): $_p" >&2 ;;
    esac
  done
}

confirm() {
  printf 'Proceed? [y/N] '
  read -r _reply
  [ "$_reply" = y ] || [ "$_reply" = Y ]
}

wipe_prepared() {
  echo "prepared cache + attestation marker:"
  show_size "$CACHE_ROOT"/prepared-* "$STATE_DIR"/prepared-tp1 "$STATE_DIR"/prepared
  confirm || return 0
  rm_guard "$CACHE_ROOT"/prepared-*
  rm_guard "$STATE_DIR"/prepared-tp1 "$STATE_DIR"/prepared
}

wipe_assets() {
  echo "assets + triton build cache:"
  show_size "$CACHE_ROOT"/assets-* "$CACHE_ROOT"/triton-ref-* "$CACHE_ROOT"/triton-tools-*
  confirm || return 0
  rm_guard "$CACHE_ROOT"/assets-* "$CACHE_ROOT"/triton-ref-* "$CACHE_ROOT"/triton-tools-*
}

wipe_engram() {
  echo "packed engram shards:"
  show_size "$CACHE_ROOT"/engram-*
  confirm || return 0
  rm_guard "$CACHE_ROOT"/engram-*
}

wipe_sessions() {
  echo "sessions + runtime cache + logs:"
  show_size "$CACHE_ROOT"/sessions-* "$CACHE_ROOT"/cache-* "$CACHE_ROOT"/logs
  confirm || return 0
  rm_guard "$CACHE_ROOT"/sessions-* "$CACHE_ROOT"/cache-* "$CACHE_ROOT"/logs
}

wipe_hf() {
  echo "HF download cache (hub + xet) -- model files in MODEL_DIR are NOT here:"
  show_size "$HF_CACHE/hub" "$HF_CACHE/xet"
  confirm || return 0
  rm_guard "$HF_CACHE/hub" "$HF_CACHE/xet"
}

wipe_spill() {
  echo "spill tier:"
  show_size "$SPILL_DIR"
  confirm || return 0
  rm_guard "$SPILL_DIR"
}

wipe_state() {
  echo "state dir (prepared marker, api-key, memguard pid/lock):"
  show_size "$STATE_DIR"
  echo "note: removing it drops the local api key too."
  confirm || return 0
  rm_guard "$STATE_DIR"
}

wipe_all() {
  echo "FULL WIPE -- engine cache root, state, HF hub+xet, spill:"
  show_size "$CACHE_ROOT" "$STATE_DIR" "$HF_CACHE/hub" "$HF_CACHE/xet" "$SPILL_DIR"
  confirm || return 0
  rm_guard "$CACHE_ROOT" "$STATE_DIR" "$HF_CACHE/hub" "$HF_CACHE/xet" "$SPILL_DIR"
}

while true; do
  echo
  echo "dsv41-tensorfold cache cleaner"
  echo "  1) prepared cache + attestation marker"
  echo "  2) assets + triton build cache"
  echo "  3) engram packed shards"
  echo "  4) sessions + runtime cache + logs"
  echo "  5) HF download cache (hub + xet)"
  echo "  6) spill tier"
  echo "  7) state dir (marker, api-key)"
  echo "  8) ALL of the above"
  echo "  0) exit"
  printf 'choice: '
  read -r c
  case "$c" in
    1) wipe_prepared ;;
    2) wipe_assets ;;
    3) wipe_engram ;;
    4) wipe_sessions ;;
    5) wipe_hf ;;
    6) wipe_spill ;;
    7) wipe_state ;;
    8) wipe_all ;;
    0) exit 0 ;;
    *) echo "unknown choice" ;;
  esac
done
