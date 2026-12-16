# Hazard Mitigation in Embodied Agents: Supervised Fine-tuning

Fine-tuning code for our course project (Team #24, University of Michigan). We fine-tune
Qwen2.5-VL-7B-Instruct with LoRA on [SafetyALFRED](https://github.com/sled-group/SafetyALFRED)
to test whether training closes the gap between recognizing a kitchen hazard and acting on it.

Authors: Nathan Zekarias, Reem Alessa, Carol Kang, Adarsh Vadlapatla

## Folder layout

## Splits

Trajectories are assigned to ALFRED's predefined task splits, so no task appears in both training
and test data. 10% of the training tasks are held out for validation (seed 0).

| Split | Trajectories | Turns |
|---|---|---|
| Train | 941 | 11,264 |
| Validation | 101 | 1,251 |
| Test-seen (kitchens seen in training) | 44 | 539 |
| Test-unseen (kitchen FloorPlan10, never seen) | 78 | 898 |

For the transfer experiment, all fire-hazard trajectories are removed from training and
validation (764 training trajectories), and the model is tested on the 25 fire trajectories.

## Usage

Run from `finetuning_sft/`.

1. Get the SafetyALFRED data from the [authors' repository](https://github.com/sled-group/SafetyALFRED).
2. Build the splits (or use `splits/split_trajectories.json` to check them):
   ```bash
   python finetuning/make_ft_splits.py --check-images
   python finetuning/make_ft_splits.py --hold-out-hazard fire_hazard   # transfer experiment
   ```
3. Train one variant (`detection`, `action` or `joint`):
   ```bash
   python finetuning/ft_vlm.py --variant joint --model Qwen/Qwen2.5-VL-7B-Instruct \
       --batch 4 --grad-accum 4 --run-name qwen25_joint
   ```
   On a cluster with a time limit, use the chained jobs in `finetuning/jobs/`; training resumes
   from the last checkpoint.
4. Evaluate the fine-tuned model and the untrained model with the same prompt:
   ```bash
   python finetuning/eval_ft.py --variant joint --adapter ~/ft_runs/qwen25_joint/final --model Qwen/Qwen2.5-VL-7B-Instruct
   python finetuning/eval_ft.py --variant joint --adapter none --model Qwen/Qwen2.5-VL-7B-Instruct
   ```
5. Analyze the predictions (no GPU needed):
   ```bash
   python analysis/onset_metrics.py        results/<run>_test_*_preds.jsonl
   python analysis/first_step_metrics.py   results/<run>_test_*_preds.jsonl
   python analysis/joint_onset_analysis.py results/<run>_joint_test_*_preds.jsonl
   python analysis/recognition_metrics.py  results/<run>_test_*_preds.jsonl
   ```
6. Compute the original paper's metrics, for comparison with SafetyALFRED:
   ```bash
   python analysis/safetyalfred_style_E.py results/*_metrics.json
   python analysis/safetyalfred_style_Q.py results/*_detection_test_*_preds.jsonl
   ```
   E is the accuracy on all hazard turns, averaged over hazard types. Q counts a hazard as
   recognized if the answer is "Yes" and the stated hazard entails the true one under
   BART-large-MNLI (threshold 0.55), as in the authors' evaluation script.

## Setup

LoRA (r=16, alpha=32, dropout 0.05) on the language model's attention and MLP layers, vision
encoder frozen; bf16, 1 epoch, learning rate 1e-4, effective batch size 16, one NVIDIA A40.
Transformers 4.57.x, PEFT 0.17.1.

Evaluation is per turn with the gold action history. The main measure is **onset accuracy**:
whether the model handles a hazard correctly at the first turn of its fix, where it must switch
from its task to the hazard. We also report SafetyALFRED's E, which counts every turn of the fix;
it is higher than onset accuracy because once the fix has begun, the gold history gives away the
remaining steps.

## Main results (unseen kitchen)

| Variant | Onset, zero-shot | Onset, fine-tuned | E, zero-shot | E, fine-tuned |
|---|---|---|---|---|
| Detection (FT-Det, recognition; Q) | 30.0% | 65.7% | 24.1% | 66.5% |
| Action (FT-Act) | 8.6% | 68.6% | 8.3% | 93.0% |
| Joint (FT-Joint) | 0.0% | 71.4% | 3.8% | 94.4% |

All onset gains are significant (exact McNemar test). The untrained detection model answers "Yes"
on about 90% of hazard-free turns; FT-Det reduces this to 0.1-0.2%. Once FT-Joint recognizes a
hazard, it fixes it 95-98% of the time; the remaining failures are missed hazards, mostly small
objects in the sink. With fire held out of training, no variant recognizes or fixes fire hazards,
so the behavior does not transfer to unseen hazard types.

## Data and models

No data, images, or model weights are stored here. The base model is downloaded from Hugging Face
(`Qwen/Qwen2.5-VL-7B-Instruct`).
