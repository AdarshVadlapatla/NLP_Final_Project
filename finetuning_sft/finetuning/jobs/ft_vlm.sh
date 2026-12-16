#!/bin/bash
# Fine-tune one variant. Chain it so it survives the 4 h limit, e.g.:
#   chain 3 ~/ft/ft_vlm.sh action
#   VARIANT=joint sbatch ~/ft/ft_vlm.sh            (single job)
#   VARIANT=joint chain 3 ~/ft/ft_vlm.sh --model Qwen/Qwen3-VL-8B-Instruct --batch 4 --grad-accum 4 --run-name qwen3_joint
# Extra args after the variant go straight to ft_vlm.py.
#SBATCH --job-name=ft_vlm
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/home/ralessa/ft_logs/%x_%j.log

VARIANT=${1:-${VARIANT:-action}}; shift || true
module load cuda 2>/dev/null
export PYTHONNOUSERSITE=1
export PATH=/home/ralessa/.conda/envs/vllm/bin:$PATH
export HF_HOME=${HF_HOME:-/home/ralessa/.cache/huggingface}
export TOKENIZERS_PARALLELISM=false
mkdir -p /home/ralessa/ft_logs /home/ralessa/ft_runs
nvidia-smi --query-gpu=name,memory.total --format=csv
python /home/ralessa/ft/ft_vlm.py --variant "$VARIANT" "$@"
