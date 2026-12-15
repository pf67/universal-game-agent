#!/usr/bin/env bash
# Retry wrapper for `google-colab-cli` subcommands (new, sessions, drivemount, exec, upload, download, stop, usage).
# Fast-retries local WSL2 proxy / TLS / `/api/kernels` gateway blips without releasing an allocated runtime.

set -euo pipefail

RETRIES=5
DELAY=5
WARMUP=0

usage() {
  cat <<'EOF'
Usage: colab_cli_retry.sh [options] -- <colab-args...>

Options:
  --retries N         Max fast retries on transient proxy/TLS/gateway errors (default: 5)
  --delay SECONDS     Seconds between fast retries (default: 5)
  --warmup SECONDS    Optional warmup sleep before first command (default: 0)
  -h, --help          Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --retries)
      RETRIES="${2:?missing --retries value}"
      shift 2
      ;;
    --delay)
      DELAY="${2:?missing --delay value}"
      shift 2
      ;;
    --warmup)
      WARMUP="${2:?missing --warmup value}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      break
      ;;
    *)
      break
      ;;
  esac
done

if [[ $# -eq 0 ]]; then
  echo "ERROR: Missing colab CLI arguments." >&2
  usage >&2
  exit 2
fi

if [[ -n "${COLAB_BIN:-}" && -x "${COLAB_BIN}" ]]; then
  RESOLVED_COLAB_BIN="$COLAB_BIN"
else
  RESOLVED_COLAB_BIN="$(command -v colab || true)"
  if [[ -z "$RESOLVED_COLAB_BIN" && -x "$HOME/.local/bin/colab" ]]; then
    RESOLVED_COLAB_BIN="$HOME/.local/bin/colab"
  fi
fi

if [[ -z "$RESOLVED_COLAB_BIN" ]]; then
  echo "ERROR: 'colab' CLI not found. Install via: uv tool install --upgrade google-colab-cli" >&2
  exit 1
fi

is_transient_cli_error() {
  local low_out="$1"
  if [[ "$low_out" == *"sslerror"* \
    || "$low_out" == *"ssleoferror"* \
    || "$low_out" == *"unexpected_eof_while_reading"* \
    || "$low_out" == *"connectionerror"* \
    || "$low_out" == *"remotedisconnected"* \
    || "$low_out" == *"readtimeout"* \
    || "$low_out" == *"proxyerror"* \
    || "$low_out" == *"bad gateway"* \
    || "$low_out" == *"http 502"* \
    || "$low_out" == *"http 504"* \
    || "$low_out" == *"502 bad gateway"* \
    || "$low_out" == *"504 gateway"* \
    || "$low_out" == *"connection reset"* \
    || "$low_out" == *"connection refused"* \
    || "$low_out" == *"connection aborted"* \
    || "$low_out" == *"eof occurred"* \
    || "$low_out" == *"websocketconnectionclosedexception"* ]]; then
    return 0
  fi
  if [[ "$low_out" == *"/api/kernels"* ]] && [[ "$low_out" == *"eof"* || "$low_out" == *"timeout"* || "$low_out" == *"error"* || "$low_out" == *"closed"* ]]; then
    return 0
  fi
  return 1
}

if (( WARMUP > 0 )); then
  echo "[colab_cli_retry] Warming up for ${WARMUP}s..." >&2
  sleep "$WARMUP"
fi

TOTAL=$((RETRIES + 1))
for (( attempt=0; attempt<=RETRIES; attempt++ )); do
  set +e
  OUT="$("$RESOLVED_COLAB_BIN" "$@" 2>&1)"
  RC=$?
  set -e

  if [[ $RC -eq 0 ]]; then
    if [[ -n "$OUT" ]]; then
      printf '%s\n' "$OUT"
    fi
    exit 0
  fi

  LOW_OUT="$(printf '%s' "$OUT" | tr '[:upper:]' '[:lower:]')"
  if (( attempt < RETRIES )) && is_transient_cli_error "$LOW_OUT"; then
    echo "[colab_cli_retry] Transient error on 'colab $*' (attempt $((attempt + 1))/${TOTAL}, exit=${RC}); retrying in ${DELAY}s..." >&2
    if (( DELAY > 0 )); then
      sleep "$DELAY"
    fi
    continue
  fi

  if [[ -n "$OUT" ]]; then
    printf '%s\n' "$OUT"
  fi
  exit "$RC"
done
