#!/usr/bin/env bash
# Safe low-frequency GPU reservation helper for Qwen4 training via `google-colab-cli`.
# Designed for WSL2 (Ubuntu-24.04); uses COLAB_CLI_ASSIGN_RETRIES=0 so each 503 probe
# consumes zero compute units and fails fast between controlled polling intervals.
# Supports probing a priority list (e.g. G4,A100), requests `--high-mem` on A100,
# verifies >= 70 GiB VRAM post-acquire on A100 (auto-stopping and disabling A100 if 40 GB),
# fast-retries local WSL2 proxy/TLS blips, recovers dropped allocations via `sessions`,
# and warms up the new VM `/api/kernels` gateway before handing off control.

set -euo pipefail

SESSION="g4"
GPU="G4"
GPU_LIST=""
INTERVAL=720
MAX_ATTEMPTS=24
FALLBACK_A100_AFTER=0
NET_RETRIES=4
NET_RETRY_DELAY=5
WARMUP_SECONDS=8
MIN_VRAM_MIB=70000
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: grab_colab_g4.sh [options]

Options:
  --session NAME              Colab session alias (default: g4)
  --gpu TYPE                  Single GPU type: G4 | A100 | H100 (default: G4; L4/T4 rejected)
  --gpu-list LIST             Comma-separated priority list, e.g. G4,A100 (overrides --gpu)
  --interval SECONDS          Seconds between rounds on 503, minimum 300 (default: 720 = 12m)
  --max-attempts N            Max round count before giving up (default: 24)
  --fallback-a100-after N     Optional (single --gpu G4): switch G4 -> A100 after N rounds
  --net-retries N             Fast retries on transient SSL/network blips (default: 4)
  --net-retry-delay SECONDS   Seconds between fast network retries (default: 5)
  --warmup-seconds SECONDS    Gateway warmup delay after acquiring GPU (default: 8)
  --min-vram-mib N            Min GPU VRAM MiB verified for A100; 0 disables (default: 70000)
  --dry-run                   Print the exact command and exit without contacting Colab
  -h, --help                  Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --session)
      SESSION="${2:?missing --session value}"
      shift 2
      ;;
    --gpu)
      GPU="${2:?missing --gpu value}"
      shift 2
      ;;
    --gpu-list)
      GPU_LIST="${2:?missing --gpu-list value}"
      shift 2
      ;;
    --interval)
      INTERVAL="${2:?missing --interval value}"
      shift 2
      ;;
    --max-attempts)
      MAX_ATTEMPTS="${2:?missing --max-attempts value}"
      shift 2
      ;;
    --fallback-a100-after)
      FALLBACK_A100_AFTER="${2:?missing --fallback-a100-after value}"
      shift 2
      ;;
    --net-retries)
      NET_RETRIES="${2:?missing --net-retries value}"
      shift 2
      ;;
    --net-retry-delay)
      NET_RETRY_DELAY="${2:?missing --net-retry-delay value}"
      shift 2
      ;;
    --warmup-seconds)
      WARMUP_SECONDS="${2:?missing --warmup-seconds value}"
      shift 2
      ;;
    --min-vram-mib)
      MIN_VRAM_MIB="${2:?missing --min-vram-mib value}"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

validate_gpu_token() {
  local raw="$1"
  local up
  up="$(printf '%s' "$raw" | tr '[:lower:]' '[:upper:]' | xargs)"
  case "$up" in
    G4|A100|H100)
      printf '%s\n' "$up"
      ;;
    L4|T4)
      echo "ERROR: GPU '$up' cannot fit Qwen4-35B-A3B LoRA training (~56 GiB VRAM required). Use G4, A100, or H100." >&2
      exit 2
      ;;
    *)
      echo "ERROR: Unsupported GPU '$up' for Qwen4 training. Allowed: G4, A100, H100." >&2
      exit 2
      ;;
  esac
}

declare -a GPU_QUEUE=()
if [[ -n "$GPU_LIST" ]]; then
  IFS=',' read -r -a RAW_LIST <<< "$GPU_LIST"
  for item in "${RAW_LIST[@]}"; do
    trimmed="$(printf '%s' "$item" | xargs)"
    if [[ -n "$trimmed" ]]; then
      GPU_QUEUE+=("$(validate_gpu_token "$trimmed")")
    fi
  done
  if [[ ${#GPU_QUEUE[@]} -eq 0 ]]; then
    echo "ERROR: --gpu-list resolved to an empty list." >&2
    exit 2
  fi
else
  GPU_UPPER="$(validate_gpu_token "$GPU")"
  GPU_QUEUE=("$GPU_UPPER")
fi

if (( INTERVAL < 300 )) && [[ "${COLAB_TEST_ALLOW_SHORT_INTERVAL:-0}" != "1" ]]; then
  echo "INFO: Raising --interval from ${INTERVAL}s to minimum safe floor 300s (5m)." >&2
  INTERVAL=300
fi

if [[ -n "${COLAB_BIN:-}" && -x "${COLAB_BIN}" ]]; then
  RESOLVED_COLAB_BIN="$COLAB_BIN"
else
  RESOLVED_COLAB_BIN="$(command -v colab || true)"
  if [[ -z "$RESOLVED_COLAB_BIN" && -x "$HOME/.local/bin/colab" ]]; then
    RESOLVED_COLAB_BIN="$HOME/.local/bin/colab"
  fi
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RETRY_SCRIPT="${SCRIPT_DIR}/colab_cli_retry.sh"

if [[ "$DRY_RUN" -eq 1 ]]; then
  BIN_SHOW="${RESOLVED_COLAB_BIN:-/home/$USER/.local/bin/colab}"
  JOINED_GPUS="$(IFS=,; echo "${GPU_QUEUE[*]}")"
  for g in "${GPU_QUEUE[@]}"; do
    EXTRA=""
    if [[ "$g" == "A100" ]]; then
      EXTRA=" --high-mem"
    fi
    echo "DRY_RUN: COLAB_CLI_ASSIGN_RETRIES=0 $BIN_SHOW new -s $SESSION --gpu $g${EXTRA}"
  done
  echo "DRY_RUN: gpu_list=${JOINED_GPUS} interval=${INTERVAL}s max_attempts=${MAX_ATTEMPTS} fallback_a100_after=${FALLBACK_A100_AFTER} net_retries=${NET_RETRIES} net_retry_delay=${NET_RETRY_DELAY}s warmup_seconds=${WARMUP_SECONDS}s min_vram_mib=${MIN_VRAM_MIB}"
  exit 0
fi

if [[ -z "$RESOLVED_COLAB_BIN" ]]; then
  echo "ERROR: 'colab' CLI not found. Install via: uv tool install --upgrade google-colab-cli" >&2
  exit 1
fi
if [[ ! -f "$RETRY_SCRIPT" ]]; then
  echo "ERROR: Retry wrapper not found at $RETRY_SCRIPT" >&2
  exit 1
fi

A100_DISABLED=0

is_transient_net_error() {
  local low_out="$1"
  [[ "$low_out" == *"sslerror"* \
    || "$low_out" == *"ssleoferror"* \
    || "$low_out" == *"unexpected_eof_while_reading"* \
    || "$low_out" == *"connectionerror"* \
    || "$low_out" == *"remotedisconnected"* \
    || "$low_out" == *"readtimeout"* \
    || "$low_out" == *"proxyerror"* \
    || "$low_out" == *"connection aborted"* \
    || "$low_out" == *"connection reset"* \
    || "$low_out" == *"eof occurred"* ]]
}

check_target_session_allocated() {
  local cur_gpu="$1"
  local sess_out=""
  sess_out="$("$RESOLVED_COLAB_BIN" sessions 2>&1)" || return 1
  local low_sess low_gpu low_name
  low_sess="$(printf '%s' "$sess_out" | tr '[:upper:]' '[:lower:]')"
  low_gpu="$(printf '%s' "$cur_gpu" | tr '[:upper:]' '[:lower:]')"
  low_name="$(printf '%s' "$SESSION" | tr '[:upper:]' '[:lower:]')"
  if [[ "$low_sess" == *"[${low_name}] "* || "$low_sess" == *"hardware: ${low_gpu}"* ]]; then
    printf '%s\n' "$sess_out"
    return 0
  fi
  return 1
}

resolve_colab_python() {
  if [[ -n "${COLAB_PYTHON_BIN:-}" && -x "${COLAB_PYTHON_BIN}" ]]; then
    printf '%s\n' "$COLAB_PYTHON_BIN"
    return 0
  fi
  local first_line=""
  if IFS= read -r first_line < "$RESOLVED_COLAB_BIN"; then
    if [[ "$first_line" == "#!"* ]]; then
      local shebang="${first_line#\#!}"
      shebang="${shebang#"${shebang%%[![:space:]]*}"}"
      local interp="${shebang%%[[:space:]]*}"
      local base_interp=""
      base_interp="$(basename "$interp")"
      if [[ "$base_interp" == python* && -x "$interp" ]]; then
        printf '%s\n' "$interp"
        return 0
      fi
    fi
  fi
  local fallback="$HOME/.local/share/uv/tools/google-colab-cli/bin/python"
  if [[ -x "$fallback" ]]; then
    printf '%s\n' "$fallback"
    return 0
  fi
  return 1
}

extract_unaliased_endpoint() {
  local cur_gpu="$1"
  local sess_out="$2"
  local low_gpu
  low_gpu="$(printf '%s' "$cur_gpu" | tr '[:upper:]' '[:lower:]')"
  local line low_line ep
  while IFS= read -r line; do
    low_line="$(printf '%s' "$line" | tr '[:upper:]' '[:lower:]')"
    if [[ "$low_line" == "[?] "* && "$low_line" == *"hardware: ${low_gpu}"* ]]; then
      ep="${line#\[\?\] }"
      ep="${ep%%|*}"
      ep="$(printf '%s' "$ep" | tr -d '[:space:]')"
      if [[ -n "$ep" ]]; then
        printf '%s\n' "$ep"
        return 0
      fi
    fi
  done <<< "$sess_out"
  return 1
}

ensure_local_session_bound() {
  local cur_gpu="$1"
  local details="$2"
  local low_details low_name
  low_details="$(printf '%s' "$details" | tr '[:upper:]' '[:lower:]')"
  low_name="$(printf '%s' "$SESSION" | tr '[:upper:]' '[:lower:]')"
  if [[ "$low_details" == *"[${low_name}] "* ]]; then
    return 0
  fi
  local endpoint=""
  endpoint="$(extract_unaliased_endpoint "$cur_gpu" "$details" || true)"
  if [[ -z "$endpoint" ]]; then
    return 0
  fi
  local colab_py=""
  colab_py="$(resolve_colab_python || true)"
  if [[ -z "$colab_py" ]]; then
    echo "WARNING: Cannot bind un-aliased session '${endpoint}' to '${SESSION}': colab Python not found." >&2
    return 0
  fi

  local bind_py="/tmp/colab_bind_session_$$.py"
  cat > "$bind_py" <<'PY'
import sys
from colab_cli.common import state
from colab_cli.state import SessionState

session_name = sys.argv[1]
endpoint = sys.argv[2]
assignments = state.client.list_assignments()
target = next((a for a in assignments if a.endpoint == endpoint), None)
if target is None:
    raise SystemExit(f"Assignment {endpoint!r} not found while binding {session_name!r}")
s = SessionState(
    name=session_name,
    token=target.runtime_proxy_info.token,
    url=target.runtime_proxy_info.url,
    endpoint=target.endpoint,
    token_expires_at=target.runtime_proxy_info.expires_at(),
    variant=target.variant.name,
    accelerator=target.accelerator.value,
    machine_shape=target.machine_shape.name,
)
state.store.add(s)
print(f"BOUND_SESSION: {session_name} -> {target.endpoint}")
PY

  local bind_try bind_out="" bind_rc=1 low_bind=""
  for (( bind_try=0; bind_try<=NET_RETRIES; bind_try++ )); do
    bind_rc=0
    bind_out="$("$colab_py" "$bind_py" "$SESSION" "$endpoint" 2>&1)" || bind_rc=$?
    if [[ "$bind_rc" -eq 0 ]]; then
      echo "$bind_out"
      rm -f "$bind_py"
      return 0
    fi
    low_bind="$(printf '%s' "$bind_out" | tr '[:upper:]' '[:lower:]')"
    if is_transient_net_error "$low_bind" && (( bind_try < NET_RETRIES )); then
      if (( NET_RETRY_DELAY > 0 )); then
        sleep "$NET_RETRY_DELAY"
      fi
      continue
    fi
    break
  done
  rm -f "$bind_py"
  echo "WARNING: Failed to bind '${endpoint}' to '${SESSION}' (exit=${bind_rc}): ${bind_out}" >&2
  return 0
}

verify_a100_vram_or_release() {
  local tmp_py="/tmp/colab_vram_check_$$.py"
  cat > "$tmp_py" <<'PY'
import subprocess
out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
    text=True,
).strip()
print(f"VRAM_MIB={int(out.splitlines()[0].strip())}")
PY

  local vram_out=""
  local vram_rc=0
  vram_out="$(COLAB_BIN="$RESOLVED_COLAB_BIN" bash "$RETRY_SCRIPT" --retries 5 --delay "$NET_RETRY_DELAY" -- exec -s "$SESSION" -f "$tmp_py" 2>&1)" || vram_rc=$?
  rm -f "$tmp_py"

  if [[ "$vram_out" =~ VRAM_MIB=([0-9]+) ]]; then
    local measured_vram="${BASH_REMATCH[1]}"
    if (( measured_vram < MIN_VRAM_MIB )); then
      echo "WARNING: A100 allocated only ${measured_vram} MiB (< ${MIN_VRAM_MIB} MiB); stopping runtime and disabling A100 for remaining attempts." >&2
      COLAB_BIN="$RESOLVED_COLAB_BIN" bash "$RETRY_SCRIPT" --retries 5 --delay "$NET_RETRY_DELAY" -- stop -s "$SESSION" || true
      A100_DISABLED=1
      return 1
    fi
    echo "VRAM_CHECK_OK: ${measured_vram} MiB >= ${MIN_VRAM_MIB} MiB"
    return 0
  fi

  echo "WARNING: Could not verify A100 VRAM (exit=${vram_rc}); keeping runtime intact without stopping." >&2
  if [[ -n "$vram_out" ]]; then
    echo "$vram_out"
  fi
  return 0
}

finish_acquired() {
  local cur_gpu="$1"
  local details="$2"
  local label="$3"
  printf '\a'
  echo ""
  echo "================================================================"
  echo "${label}: Acquired Colab runtime session='${SESSION}' GPU=${cur_gpu}"
  echo "================================================================"
  if [[ -n "$details" ]]; then
    echo "$details"
    ensure_local_session_bound "$cur_gpu" "$details"
  fi
  if (( WARMUP_SECONDS > 0 )); then
    echo "Warming up new runtime /api/kernels gateway for ${WARMUP_SECONDS}s..."
    sleep "$WARMUP_SECONDS"
  fi
  if [[ "$cur_gpu" == "A100" && "$MIN_VRAM_MIB" -gt 0 ]]; then
    if ! verify_a100_vram_or_release; then
      return 1
    fi
  fi
  echo ""
  echo "Next steps inside WSL2 (run promptly before idle timeout):"
  echo "  $RETRY_SCRIPT --retries 5 --delay $NET_RETRY_DELAY -- drivemount -s ${SESSION}"
  echo "  $RESOLVED_COLAB_BIN url -s ${SESSION} --open"
  echo "  $RESOLVED_COLAB_BIN ssh -s ${SESSION}"
  exit 0
}

for (( attempt=1; attempt<=MAX_ATTEMPTS; attempt++ )); do
  declare -a ROUND_GPUS=("${GPU_QUEUE[@]}")
  if [[ -z "$GPU_LIST" && "${GPU_QUEUE[0]}" == "G4" && "$FALLBACK_A100_AFTER" -gt 0 && "$attempt" -gt "$FALLBACK_A100_AFTER" ]]; then
    ROUND_GPUS=("A100")
  fi

  ANY_PROBED=0
  GPU_STEP_IDX=0

  for CUR_GPU in "${ROUND_GPUS[@]}"; do
    if [[ "$CUR_GPU" == "A100" && "$A100_DISABLED" -eq 1 ]]; then
      continue
    fi
    if (( GPU_STEP_IDX > 0 )); then
      if [[ "${COLAB_TEST_ALLOW_SHORT_INTERVAL:-0}" == "1" ]]; then
        sleep 0
      else
        sleep 2
      fi
    fi
    GPU_STEP_IDX=$((GPU_STEP_IDX + 1))
    ANY_PROBED=1

    declare -a NEW_ARGS=(new -s "$SESSION" --gpu "$CUR_GPU")
    if [[ "$CUR_GPU" == "A100" ]]; then
      NEW_ARGS+=(--high-mem)
    fi

    TS="$(date '+%Y-%m-%d %H:%M:%S')"
    echo "[$TS] Attempt ${attempt}/${MAX_ATTEMPTS}: requesting GPU=${CUR_GPU} (session=${SESSION})..."

    LAST_RC=1
    for (( net_try=0; net_try<=NET_RETRIES; net_try++ )); do
      OUT=""
      RC=0
      OUT="$(COLAB_CLI_ASSIGN_RETRIES=0 "$RESOLVED_COLAB_BIN" "${NEW_ARGS[@]}" 2>&1)" || RC=$?
      LAST_RC="$RC"

      if [[ $RC -eq 0 ]]; then
        if ! finish_acquired "$CUR_GPU" "$OUT" "SUCCESS"; then
          break
        fi
      fi

      echo "$OUT"
      LOW_OUT="$(printf '%s' "$OUT" | tr '[:upper:]' '[:lower:]')"
      if is_transient_net_error "$LOW_OUT"; then
        if (( NET_RETRY_DELAY > 0 )); then
          sleep "$NET_RETRY_DELAY"
        fi
        if RECOVERED_OUT="$(check_target_session_allocated "$CUR_GPU")"; then
          if ! finish_acquired "$CUR_GPU" "$RECOVERED_OUT" "SUCCESS (recovered after transient drop)"; then
            break
          fi
        fi
        if (( net_try < NET_RETRIES )); then
          echo "[NET_RETRY $((net_try + 1))/${NET_RETRIES}] Transient SSL/network error; retrying in ${NET_RETRY_DELAY}s (not counting as 503)..."
          continue
        fi
        echo "Transient SSL/network errors persisted after ${NET_RETRIES} fast retries."
        break
      fi

      if [[ "$LOW_OUT" == *"http 412"* || "$LOW_OUT" == *"status 412"* || "$LOW_OUT" == *"error 412"* || "$LOW_OUT" == *"toomanyassignmentserror"* || "$LOW_OUT" == *"too many assignments"* || "$LOW_OUT" == *"too many sessions"* ]]; then
        echo "ABORT (412 / quota limit): Disconnect existing Colab runtimes before retrying." >&2
        exit 3
      fi
      if [[ "$LOW_OUT" == *"http 401"* || "$LOW_OUT" == *"status 401"* || "$LOW_OUT" == *"error 401"* || "$LOW_OUT" == *"unauthorized"* || "$LOW_OUT" == *"not authenticated"* || "$LOW_OUT" == *"invalid_grant"* || "$LOW_OUT" == *"to authorize colab-cli"* ]]; then
        echo "ABORT (auth required): Sign in first inside WSL2 via '$RESOLVED_COLAB_BIN usage' or '$RESOLVED_COLAB_BIN sessions'." >&2
        exit 4
      fi
      break
    done
  done

  if [[ "$ANY_PROBED" -eq 0 ]]; then
    echo "EXHAUSTED: All configured GPUs in round ${attempt} were disabled." >&2
    exit 5
  fi

  HAS_NEXT_GPU=0
  for g in "${GPU_QUEUE[@]}"; do
    if [[ "$g" != "A100" || "$A100_DISABLED" -eq 0 ]]; then
      HAS_NEXT_GPU=1
      break
    fi
  done
  if [[ "$HAS_NEXT_GPU" -eq 0 ]]; then
    echo "EXHAUSTED: All configured GPUs have been disabled." >&2
    exit 5
  fi

  if (( attempt < MAX_ATTEMPTS )); then
    echo "Probe ${attempt}/${MAX_ATTEMPTS} unavailable (exit=${LAST_RC:-1}); sleeping ${INTERVAL}s before next try..."
    sleep "$INTERVAL"
  fi
done

echo "EXHAUSTED: Failed to acquire Colab GPU after ${MAX_ATTEMPTS} attempts." >&2
exit 5
