#!/usr/bin/env bash
# macOS/Linux DeskCheck launcher. Synthetic demo by default; --real uses A's E0 model.
# No installs or model download.
set -Eeuo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd -- "$root"

mode="synthetic"
for arg in "$@"; do
  case "$arg" in
    --real) mode="real" ;;
    -h|--help)
      printf '%s\n' 'Usage: bash "Start Jerry-C.sh" [--real]' \
        '  (default) synthetic demo; --real uses artifacts/best.pt via configs/app.json'
      exit 0
      ;;
    *)
      printf 'Unknown argument: %s\nUsage: bash "Start Jerry-C.sh" [--real]\n' "$arg" >&2
      exit 2
      ;;
  esac
done

python=".venv/bin/python"
port="${DESKCHECK_PORT:-8503}"
if [[ ! -x "$python" ]]; then
  printf '%s\n' 'Missing .venv/bin/python. Create a fresh venv and install requirements.txt; see docs/C_SOURCE_RELEASE.md.' >&2
  exit 1
fi
if [[ ! "$port" =~ ^[0-9]{1,5}$ ]] || (( 10#$port < 1 || 10#$port > 65535 )); then
  printf '%s\n' 'DESKCHECK_PORT must be an integer from 1 to 65535.' >&2
  exit 2
fi

check_args=(--profile ui --port "$port")
if [[ "$mode" == "real" ]]; then
  config="$root/configs/app.json"
  checkpoint="$root/artifacts/best.pt"
  if [[ ! -f "$checkpoint" ]]; then
    printf 'Real mode requires the released checkpoint at %s. See docs/REAL_MODEL_INTEGRATION.md. No checker ran and no synthetic fallback was started.\n' "$checkpoint" >&2
    exit 3
  fi
  # Applies to this launcher process only; the shell profile is never modified.
  export DESKCHECK_REAL_CONFIG="$config"
  check_args+=(--real-config "configs/app.json")
  printf 'Real model mode: DESKCHECK_REAL_CONFIG=%s\n' "$config"
else
  printf '%s\n' 'Synthetic demo mode (pass --real to use artifacts/best.pt).'
fi

"$python" -B scripts/check_c_setup.py "${check_args[@]}"
printf 'Serving DeskCheck at http://127.0.0.1:%s (Ctrl+C stops this server)\n' "$port"
exec "$python" -m streamlit run app/streamlit_app.py \
  --server.address=127.0.0.1 \
  --server.port="$port" \
  --server.maxUploadSize=32 \
  --browser.gatherUsageStats=false
