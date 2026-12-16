#!/bin/bash
# Queue the whole fine-tuning study at once:
#   smoke test -> (if it passes) 3 training chains in parallel -> eval of each adapter
#   + 3 untrained-baseline evals (independent, can start any time)
# Usage:  bash ~/ft/submit_all.sh            (MODEL / CHAIN / WALL can be overridden via env)
set -e
MODEL=${MODEL:-Qwen/Qwen3-VL-8B-Instruct}
TAG=${TAG:-qwen3}
CHAIN=${CHAIN:-4}                 # jobs per training chain; unused ones exit in seconds
WALL=${WALL:-02:00:00}            # shorter jobs start sooner while nodes are scarce
BUDGET=${BUDGET:-95}              # minutes of training per job before save+exit
COMMON="--model $MODEL --batch 4 --grad-accum 4"
mkdir -p ~/ft_logs ~/ft_runs ~/ft_eval

sb() { sbatch --parsable "$@"; }

# 1. smoke test (4 steps on 64 examples)
SMOKE=$(sb --time=00:20:00 --job-name=ft_smoke ~/ft/ft_vlm.sh action $COMMON \
        --limit 64 --max-steps 4 --run-name smoke)
echo "smoke test        : $SMOKE"

# 2. training chains, gated on the smoke test passing
for V in action joint detection; do
  DEP="afterok:$SMOKE"
  IDS=()
  for i in $(seq 1 $CHAIN); do
    J=$(sb --time=$WALL --job-name=ft_${TAG}_$V --dependency=$DEP --kill-on-invalid-dep=yes \
          ~/ft/ft_vlm.sh $V $COMMON --run-name ${TAG}_$V --time-budget-min $BUDGET)
    IDS+=($J); DEP="afterany:$J,afterok:$SMOKE"   # every job also needs the smoke test to pass
  done
  # 3. evaluate the adapter once the chain is done
  E=$(sb --time=02:00:00 --job-name=eval_${TAG}_$V --dependency=afterany:${IDS[-1]},afterok:$SMOKE --kill-on-invalid-dep=yes \
        ~/ft/eval_ft.sh $V ~/ft_runs/${TAG}_$V/final --model $MODEL)
  echo "train $V         : ${IDS[*]}   eval: $E"
done

# 4. untrained baselines with the same prompts (no dependency)
for V in action joint detection; do
  B=$(sb --time=02:00:00 --job-name=base_${TAG}_$V ~/ft/eval_ft.sh $V none --model $MODEL)
  echo "baseline $V      : $B"
done

echo; echo "Watch:  squeue -u $USER      Logs: ~/ft_logs/"