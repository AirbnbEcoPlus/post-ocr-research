#!/bin/bash
# Serveur vLLM pour Qwen/Qwen3.5-9B sur le cluster Morgoth.
#
# Soumission :
#   sbatch slurm/serve_vllm.sbatch
#
# Documentation complète : docs/slurm-vllm.md
#
# À remplir avant la première soumission (voir `sinfo` et `sacctmgr`) :
#   - <PARTITION>  : partition GPU, ex. "gpu"
#   - <COMPTE>     : compte Slurm, ex. "monlabo"
#
# Le raisonnement de Qwen3.5 est désactivé côté CLIENT, avec :
#   --extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'
# (le flag --no-think du projet envoie reasoning_effort, que vLLM ne connaît pas)

#SBATCH --job-name=vllm-qwen35
#SBATCH --partition=<PARTITION>
#SBATCH --account=<COMPTE>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/vllm-%j.out
#SBATCH --error=logs/vllm-%j.err

set -euo pipefail

# --- chemins ---------------------------------------------------------------
PROJECT=${PROJECT:-$HOME/ocr-recherche}
SCRATCH=${SCRATCH:-$HOME/scratch}
mkdir -p "$PROJECT/logs" "$SCRATCH"/{hf,vllm}
cd "$PROJECT"

# --- environnement ---------------------------------------------------------
module purge
MODULE_PY=${MODULE_PY:-python/3.12}
module load "$MODULE_PY"
# module load cuda/12.4          # si ton cluster expose CUDA séparément
source "$HOME/venv-vllm/bin/activate"

# Le cache HuggingFace va sur le scratch : 19 Go ne tiennent pas dans $HOME.
export HF_HOME="$SCRATCH/hf"
export VLLM_CACHE_ROOT="$SCRATCH/vllm"
# Décommente si les nœuds de calcul n'ont pas d'accès Internet :
# export HF_HUB_OFFLINE=1

# --- identifiants ----------------------------------------------------------
MODEL_ID=${MODEL_ID:-Qwen/Qwen3.5-9B}
SERVED=${SERVED:-qwen3.5-9b}     # doit matcher --model côté client
PORT=${PORT:-8000}

echo "=== job ${SLURM_JOB_ID:-local} ==="
echo "noeud   : $(hostname -f)"
echo "modele  : $MODEL_ID (servi comme $SERVED)"
echo "endpoint: http://$(hostname -f):$PORT/v1"
nvidia-smi -L
echo "=========================================="

# --- serveur ---------------------------------------------------------------
# vLLM reste au premier plan : le job vit tant que le serveur tourne.
# Ctrl-C / scancel l'arrête proprement.
#exec vllm serve "$MODEL_ID" \
#  --served-model-name "$SERVED" \
#  --host 0.0.0.0 \
#  --port "$PORT" \
#  --dtype bfloat16 \
#  --max-model-len 8192 \
#  --gpu-memory-utilization 0.85 \
#  --tensor-parallel-size 1 \
#  --disable-log-requests


# Pas de lancement vLLM sur le noeud preferez une execution qui se termine une fois le dataset de test executer
