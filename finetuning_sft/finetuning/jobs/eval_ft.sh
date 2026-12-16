#!/bin/bash
# sbatch ~/ft/eval_ft.sh action ~/ft_runs/action/final
# sbatch ~/ft/eval_ft.sh action none          # untrained baseline
#SBATCH --job-name=eval_ft
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/home/ralessa/ft_logs/%x_%j.log

module load cuda 2>/dev/null
export PYTHONNOUSERSITE=1
export PATH=/home/ralessa/.conda/envs/vllm/bin:$PATH
mkdir -p /home/ralessa/ft_logs
python /home/ralessa/ft/eval_ft.py --variant "$1" --adapter "$2" "${@:3}"
