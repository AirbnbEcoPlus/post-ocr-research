#!/bin/bash
# Run final impresso-snippets/fr sur Qwen3.5-9B, tout dans le même job Slurm.
#
# vLLM démarre en arrière-plan, `predict` tourne sur le même nœud via
# http://127.0.0.1:8000/v1, puis le trap EXIT arrête vLLM. Le job se termine
# donc dès que predict a fini (succès, erreur ou scancel), et le GPU est libéré.
#
# Soumission, depuis la racine du dépôt sur Morgoth :
#   sbatch slurm/final_impresso_fr.sbatch
#
# Suivi :
#   tail -f ocr-final-impresso-<JOBID>.out
#
# Prérequis sur Morgoth : le dépôt complet (ocr_repair/, HIPE-OCRepair-2026-data/,
# HIPE-OCRepair-scorer/), un venv avec jiwer, et vllm-openai.sif.
# Variables surchargeables : PROJECT, PYTHON, SIF, PORT, TAG, MAX_TOKENS,
# MAX_MODEL_LEN, GPU_UTIL, WORKERS, HF_HOME.

#SBATCH --job-name=ocr-final-impresso
#SBATCH --partition=gpu-l40s
#SBATCH --nodelist=morgoth
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:l40s:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=ocr-final-impresso-%j.out
#SBATCH --error=ocr-final-impresso-%j.err

set -Eeuo pipefail

# --- projet ---------------------------------------------------------------
find_project() {
  local dir=$1
  while [[ "$dir" != "/" ]]; do
    if [[ -f "$dir/ocr_repair/__main__.py" ]]; then
      printf '%s\n' "$dir"
      return 0
    fi
    dir=$(dirname "$dir")
  done
  return 1
}

if ! PROJECT=$(find_project "${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"); then
  echo "dépôt introuvable : lance sbatch depuis la racine du projet, ou passe PROJECT=/chemin" >&2
  exit 1
fi
cd "$PROJECT"

PORT=${PORT:-8000}
MODEL_ID=${MODEL_ID:-Qwen/Qwen3.5-9B}
SERVED=${SERVED:-qwen3.5-9b}
TAG=${TAG:-final-impresso-fr}
MAX_TOKENS=${MAX_TOKENS:-28000}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-40960}
GPU_UTIL=${GPU_UTIL:-0.90}
WORKERS=${WORKERS:-8}

export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
mkdir -p "$HF_HOME"

# --- Python du projet -----------------------------------------------------
if [[ -z "${PYTHON:-}" ]]; then
  for candidate in \
    "$PROJECT/venv/bin/python" \
    "$PROJECT/.venv/bin/python" \
    "$HOME/venv/bin/python"; do
    if [[ -x "$candidate" ]]; then
      PYTHON=$candidate
      break
    fi
  done
  if [[ -z "${PYTHON:-}" ]]; then
    PYTHON=$(command -v python3.12 || command -v python3)
  fi
fi

# --- SIF ------------------------------------------------------------------
if [[ -z "${SIF:-}" ]]; then
  for candidate in "$PROJECT/vllm-openai.sif" "$HOME/vllm-openai.sif"; do
    if [[ -f "$candidate" ]]; then
      SIF=$candidate
      break
    fi
  done
  SIF=${SIF:-$PROJECT/vllm-openai.sif}
fi

echo "=== job ${SLURM_JOB_ID:-local} sur $(hostname -f) ==="
echo "projet : $PROJECT"
echo "python : $PYTHON"
echo "sif    : $SIF"
echo "modèle : $MODEL_ID (servi comme $SERVED)"
echo "contexte: $MAX_MODEL_LEN, max_tokens: $MAX_TOKENS, workers: $WORKERS"
command -v nvidia-smi >/dev/null && nvidia-smi -L || true
echo "=========================================="

# --- préflight : échouer avant de charger 19 Go ---------------------------
for tool in apptainer curl; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "$tool introuvable sur le nœud de calcul" >&2
    exit 1
  fi
done

if [[ ! -f "$SIF" ]]; then
  echo "SIF introuvable : $SIF (passe SIF=/chemin/vllm-openai.sif)" >&2
  exit 1
fi

if ! "$PYTHON" - <<'PY'
import ocr_repair  # noqa: F401  (vérifie jiwER et le scorer)
import jiwer  # noqa: F401
from ocr_repair.io import find_reference

print("référence :", find_reference("impresso-snippets", "test", "fr"))
PY
then
  echo "environnement Python incomplet : installe le venv du projet" >&2
  echo "  $PYTHON -m pip install -r requirements.txt jiwer" >&2
  exit 1
fi

# --- vLLM en arrière-plan -------------------------------------------------
VLLM_PID=""
cleanup() {
  local code=$?
  trap - EXIT
  if [[ -n "$VLLM_PID" ]] && kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "[$(date +%T)] arrêt de vLLM (pid $VLLM_PID)"
    kill -TERM "$VLLM_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do
      kill -0 "$VLLM_PID" 2>/dev/null || break
      sleep 1
    done
    kill -KILL "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
  fi
  echo "[$(date +%T)] job terminé"
  exit "$code"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

apptainer exec --nv --unsquash \
  --bind "$HF_HOME:/root/.cache/huggingface" \
  "$SIF" \
  vllm serve "$MODEL_ID" \
    --served-model-name "$SERVED" \
    --host 127.0.0.1 \
    --port "$PORT" \
    --tensor-parallel-size 1 \
    --max-model-len "$MAX_MODEL_LEN" \
    --reasoning-parser qwen3 \
    --gpu-memory-utilization "$GPU_UTIL" &
VLLM_PID=$!

# --- attendre que le serveur réponde --------------------------------------
ready=0
for _ in $(seq 1 180); do
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "vLLM s'est arrêté avant d'être prêt" >&2
    wait "$VLLM_PID" || true
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:$PORT/v1/models" 2>/dev/null \
    | grep -Fq "\"$SERVED\""; then
    ready=1
    break
  fi
  sleep 5
done
if [[ "$ready" -ne 1 ]]; then
  echo "timeout : vLLM n'a pas répondu en 15 min" >&2
  exit 1
fi
echo "[$(date +%T)] vLLM prêt sur http://127.0.0.1:$PORT/v1"

# --- le run ---------------------------------------------------------------
"$PYTHON" -m ocr_repair predict \
  --language fr \
  --dataset impresso-snippets \
  --split test --final \
  --tag "$TAG" \
  --model "$SERVED" \
  --method approche-a,approche-b \
  --prompt-version v1,v2,v3,v4 \
  --max-tokens "$MAX_TOKENS" \
  --endpoint "http://127.0.0.1:$PORT/v1" \
  --extra-body '{"chat_template_kwargs": {"enable_thinking": false}}' \
  --timeout 900 \
  --workers "$WORKERS"

echo "[$(date +%T)] predict terminé"
