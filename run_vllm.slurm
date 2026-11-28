#!/bin/bash
#SBATCH --job-name=vllm-qwen35
#SBATCH --partition=gpu-l40s
#SBATCH --nodelist=morgoth
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:l40s:1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=vllm_%j.out
#SBATCH --error=vllm_%j.err

# 1. Créer le dossier de cache s'il n'existe pas
export HF_HOME=$HOME/.cache/huggingface
mkdir -p $HF_HOME

# 2. Lancer Apptainer avec --unsquash (contourne l'absence de fusermount3)
apptainer exec --nv --unsquash \
    --bind $HF_HOME:/root/.cache/huggingface \
    vllm-openai.sif \
    vllm serve Qwen/Qwen3.5-9B \
    --host 0.0.0.0 \
    --port 8000 \
    --tensor-parallel-size 1 \
    --max-model-len 24000 \
    --reasoning-parser qwen3 \
    --gpu-memory-utilization 0.55



