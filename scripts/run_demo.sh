#!/usr/bin/env bash
# Launch the Streamlit AML demo from the package root.
# Examiner-friendly: no hardcoded machine paths.
#
# Usage (from anywhere):
#   ./scripts/run_demo.sh
#   bash scripts/run_demo.sh
#
# Prerequisites:
#   1. Python 3.10+ and dependencies:  pip install -r requirements.txt
#   2. HI-Small CSVs in data/raw/     (see data/instructions.md)
#   3. Model artefacts in models/     (shipped with this package)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PACKAGE_ROOT}"

echo "============================================================"
echo " TopologyAware AML — Streamlit demo"
echo " Package root: ${PACKAGE_ROOT}"
echo "============================================================"

# --- Virtual environment (optional but recommended) ---
activate_venv() {
  local candidate="$1"
  if [[ -f "${candidate}/bin/activate" ]]; then
    # shellcheck disable=SC1090,SC1091
    source "${candidate}/bin/activate"
    echo "Activated venv: ${candidate}"
    return 0
  fi
  if [[ -f "${candidate}/Scripts/activate" ]]; then
    # Windows-style venv (Git Bash / similar)
    # shellcheck disable=SC1090,SC1091
    source "${candidate}/Scripts/activate"
    echo "Activated venv: ${candidate}"
    return 0
  fi
  return 1
}

VENV_ACTIVATED=0
for v in "${PACKAGE_ROOT}/.venv" "${PACKAGE_ROOT}/venv" "${PACKAGE_ROOT}/venv_demo"; do
  if activate_venv "${v}"; then
    VENV_ACTIVATED=1
    break
  fi
done

if [[ "${VENV_ACTIVATED}" -eq 0 ]]; then
  echo ""
  echo "No virtual environment found at .venv/, venv/, or venv_demo/."
  echo "Recommended setup (once):"
  echo "  cd ${PACKAGE_ROOT}"
  echo "  python3 -m venv .venv"
  echo "  source .venv/bin/activate"
  echo "  pip install -r requirements.txt"
  echo ""
  if command -v streamlit >/dev/null 2>&1; then
    echo "Continuing with system 'streamlit' on PATH…"
  else
    echo "ERROR: 'streamlit' not found and no venv activated."
    echo "Create a venv and install requirements, then re-run this script."
    exit 1
  fi
fi

# --- Light preflight checks (warn only) ---
if [[ ! -f "app/main.py" ]]; then
  echo "ERROR: app/main.py not found. Run this script from the package (or via scripts/run_demo.sh)."
  exit 1
fi

if [[ ! -f "data/raw/HI-Small_Trans.csv" ]] || [[ ! -f "data/raw/HI-Small_accounts.csv" ]]; then
  echo ""
  echo "WARNING: HI-Small CSVs not found under data/raw/."
  echo "  Expected:"
  echo "    data/raw/HI-Small_Trans.csv"
  echo "    data/raw/HI-Small_accounts.csv"
  echo "  See: data/instructions.md"
  echo "  Optional helper: python scripts/download_data.py"
  echo "  (Demo may fail until data is present.)"
  echo ""
fi

# Default model is the Phase-18 cascade (override with ACTIVE_MODEL=...)
CASCADE_OK=1
for f in \
  models/phase18_stage1_xgb_champion.pkl \
  models/phase18_specialized_graphsage.pt \
  models/phase18_graph_meta.pkl \
  models/phase18_champion_config.json
do
  if [[ ! -f "${f}" ]]; then
    echo "WARNING: cascade artefact missing: ${f}"
    CASCADE_OK=0
  fi
done
if [[ "${CASCADE_OK}" -eq 0 ]]; then
  echo "  See: models/README_models.md"
  echo "  Fallback tabular model: export ACTIVE_MODEL=wgangp_xgb"
  echo ""
fi
if [[ ! -f "models/phase18_gs_emb.pt" ]] && [[ ! -f "output/embeddings/phase18_gs_emb.pt" ]]; then
  echo "NOTE: GraphSAGE node embeddings not found (models/phase18_gs_emb.pt or"
  echo "      output/embeddings/phase18_gs_emb.pt). Cascade still runs with a"
  echo "      mean-embedding fallback (edge features only for Stage-2)."
  echo ""
fi

echo "Starting Streamlit…"
echo "  Command: streamlit run app/main.py"
echo "  Stop with Ctrl+C"
echo "============================================================"

exec streamlit run app/main.py
