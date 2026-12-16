# Hazard Mitigation in Embodied Agents: Fine-tuning

Fine-tuning code for our course project (Team #24, University of Michigan). We fine-tune
Qwen2.5-VL-7B-Instruct with LoRA on [SafetyALFRED](https://github.com/sled-group/SafetyALFRED)
to test whether training closes the gap between recognizing a kitchen hazard and acting on it.

Authors: Nathan Zekarias, Reem Alessa, Carol Kang, Adarsh Vadlapatla

## Repository layout

```
finetuning/
  make_ft_splits.py       train / val / test-seen / test-unseen splits (image paths only, no copies)
  relocate_ft_splits.py   point the split files at your own copy of the images
  ft_vlm.py               LoRA fine-tuning (detection / action / joint variants)
  eval_ft.py              per-turn evaluation of a fine-tuned or untrained model
  safety_prompts.py       the authors' embodied system prompt (verbatim)
  jobs/                   Slurm scripts for training and evaluation
analysis/                 onset accuracy, step-0 split, recognition-to-action table, recognition metrics
results/                  metrics, split summaries, and per-turn predictions
```

## Usage

1. Get the SafetyALFRED data from the [authors' repository](https://github.com/sled-group/SafetyALFRED).
2. Build the splits (they follow ALFRED's task splits; test-unseen is a kitchen never seen in training):
   ```bash
   python finetuning/make_ft_splits.py --check-images
   python finetuning/make_ft_splits.py --hold-out-hazard fire_hazard   # transfer experiment
   ```
3. Train one variant (`detection`, `action` or `joint`):
   ```bash
   python finetuning/ft_vlm.py --variant joint --model Qwen/Qwen2.5-VL-7B-Instruct \
       --batch 4 --grad-accum 4 --run-name qwen25_joint
   ```
   On a cluster with a time limit, run it as chained jobs (`finetuning/jobs/ft_vlm.sh`); training
   resumes from the last checkpoint.
4. Evaluate the fine-tuned model and the untrained model with the same prompt:
   ```bash
   python finetuning/eval_ft.py --variant joint --adapter ~/ft_runs/qwen25_joint/final --model Qwen/Qwen2.5-VL-7B-Instruct
   python finetuning/eval_ft.py --variant joint --adapter none --model Qwen/Qwen2.5-VL-7B-Instruct
   ```
5. Analyze the predictions:
   ```bash
   python analysis/onset_metrics.py        ~/ft_eval/<run>_test_*_preds.jsonl
   python analysis/first_step_metrics.py   ~/ft_eval/<run>_test_*_preds.jsonl
   python analysis/joint_onset_analysis.py ~/ft_eval/<run>_joint_test_*_preds.jsonl
   python analysis/recognition_metrics.py  ~/ft_eval/<run>_test_*_preds.jsonl
   ```

## Setup

LoRA r=16, alpha=32, vision encoder frozen, bf16, 1 epoch, learning rate 1e-4, effective batch 16,
one NVIDIA A40. Transformers 4.57.x, PEFT 0.17.1.

## Main results (unseen kitchen, onset accuracy)

| Variant | Zero-shot | Fine-tuned |
|---|---|---|
| Action (FT-Act) | 8.6% | 68.6% |
| Joint (FT-Joint) | 0.0% | 71.4% |

Gains are significant (exact McNemar test, p < 1e-12). Once FT-Joint recognizes a hazard it fixes it
95-98% of the time; the remaining failures are missed hazards, mostly small objects in the sink.
With fire held out of training, no variant recognizes or fixes fire hazards, so the behavior does not
transfer to unseen hazard types.

## Data and models

No data, images, or model weights are stored here. The base model is downloaded from Hugging Face
(`Qwen/Qwen2.5-VL-7B-Instruct`).
