#!/bin/bash
#SBATCH --job-name=hello_gpu
#SBATCH --account=llmsforpercom
#SBATCH --partition=l40s_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --output=/projects/llmsforpercom/phoebez/logs/hello_%j.log

# Submit from the repo root: sbatch slurm/hello_gpu.sbatch
# The log folder must exist before submitting (see README Phase 0 checklist).

# TODO: replace <MODEL_DIR> with a real model folder. Keep the quotes.
MODEL_PATH="/common/data/models/meta--Llama-3.2-3B-Instruct"

cd "$SLURM_SUBMIT_DIR" || exit 1
echo "Job $SLURM_JOB_ID on $(hostname), working dir: $(pwd)"

module load Miniforge3
source activate ~/envs/falcon-l40s-slm

export HF_HOME=/projects/llmsforpercom/phoebez/hf_cache
export HF_HUB_OFFLINE=1

echo "==== nvidia-smi ===="
nvidia-smi

# Internet checks: report only, never fail the job.
echo "==== internet check: huggingface.co ===="
curl -sS -m 10 -I https://huggingface.co | head -1 || echo "no response"
echo "==== internet check: github.com ===="
curl -sS -m 10 -I https://github.com | head -1 || echo "no response"

if [ ! -d "$MODEL_PATH" ]; then
    echo "ERROR: model folder not found: $MODEL_PATH (set MODEL_PATH in slurm/hello_gpu.sbatch)"
    exit 1
fi

echo "==== hello_gpu.py ===="
python scripts/hello_gpu.py "$MODEL_PATH"
