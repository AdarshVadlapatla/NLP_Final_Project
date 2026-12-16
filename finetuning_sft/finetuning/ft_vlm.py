#!/usr/bin/env python3
"""
LoRA fine-tuning of a VLM (Gemma 3 4B, Qwen2.5-VL-7B or Qwen3-VL-8B) on the SafetyALFRED splits from
make_ft_splits.py. Built for Great Lakes: one A40 (48 GB), 4-hour jobs.

* bf16 LoRA on the language model only (vision tower frozen)
* loss only on the answer tokens
* saves a small adapter checkpoint every --save-steps and right before the
  time budget runs out, so a chained job resumes where the last one stopped
* writes <out>/final/ when training is done; later jobs in the chain exit at once

Usage:
  python ft_vlm.py --variant action            # or detection / joint
  python ft_vlm.py --variant joint --model Qwen/Qwen3-VL-8B-Instruct --batch 4 --grad-accum 4
  python ft_vlm.py --variant joint --train-file ~/ft_splits/joint_train_no_fire_hazard.json \
                      --val-file ~/ft_splits/joint_val_no_fire_hazard.json --run-name joint_no_fire
"""
import argparse, glob, json, os, random, sys, time

import torch
from PIL import Image
from transformers import (AutoProcessor, AutoModelForImageTextToText, Trainer,
                          TrainerCallback, TrainingArguments)
from peft import LoraConfig, get_peft_model

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from safety_prompts import EMBODIED_SYSTEM_PROMPT, USES_SYSTEM_PROMPT

LM_LINEAR = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


# --------------------------------------------------------------------------- data
def to_messages(ex, with_answer=True, system=None):
    q = ex["conversations"][0]["value"].replace("<image>", "").strip()
    msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}] if system else []
    msgs.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]})
    if with_answer:
        msgs.append({"role": "assistant",
                     "content": [{"type": "text", "text": ex["conversations"][1]["value"]}]})
    return msgs


class SplitDataset(torch.utils.data.Dataset):
    def __init__(self, path, hazard_upsample=1, limit=None, seed=0):
        data = json.load(open(path))
        if hazard_upsample > 1:   # hazard turns are ~17% of turns; optionally repeat them
            haz = [d for d in data if "Answer: Yes" in d["conversations"][1]["value"]
                   or "emove hazard" in d["conversations"][1]["value"].lower()]
            data = data + haz * (hazard_upsample - 1)
        random.Random(seed).shuffle(data)
        self.data = data[:limit] if limit else data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i]


class Collator:
    def __init__(self, processor, max_len, system=None):
        self.p = processor
        self.max_len = max_len
        self.system = system
        self.warned = False
        self.pad = processor.tokenizer.pad_token_id

    def __call__(self, batch):
        ids, labels, extra = [], [], []
        for ex in batch:
            img = Image.open(ex["images"][0]).convert("RGB")
            full = self.p.apply_chat_template(to_messages(ex, True, self.system), tokenize=False)
            prompt = self.p.apply_chat_template(to_messages(ex, False, self.system), tokenize=False,
                                                add_generation_prompt=True)
            assert full.startswith(prompt), "chat template changed: prompt is not a prefix"
            enc = self.p(text=full, images=[img], add_special_tokens=False, return_tensors="pt")
            n_prompt = len(self.p(text=prompt, images=[img], add_special_tokens=False,
                                  return_tensors="pt")["input_ids"][0])
            x = enc["input_ids"][0]
            if len(x) > self.max_len and not self.warned:   # never truncate: it would cut the answer
                print(f"[warn] sequence of {len(x)} tokens > --max-len {self.max_len}; kept whole", flush=True)
                self.warned = True
            y = x.clone()
            y[:n_prompt] = -100                      # learn the answer only
            ids.append(x); labels.append(y)
            extra.append({k: v for k, v in enc.items() if k not in ("input_ids", "attention_mask")})
        L = max(len(x) for x in ids)
        padr = lambda t, v: torch.cat([t, torch.full((L - len(t),), v, dtype=t.dtype)])
        out = {
            "input_ids": torch.stack([padr(x, self.pad) for x in ids]),
            "attention_mask": torch.stack([padr(torch.ones_like(x), 0) for x in ids]),
            "labels": torch.stack([padr(y, -100) for y in labels]),
        }
        for k in extra[0]:
            if k.endswith("token_type_ids"):        # per-token (Gemma): truncate + pad
                out[k] = torch.stack([padr(e[k][0], 0) for e in extra])
            else:                                   # pixel_values, image_grid_thw (Qwen): concat
                out[k] = torch.cat([e[k] for e in extra])
        return out


# ---------------------------------------------------------------------- time guard
class TimeBudget(TrainerCallback):
    """Save and stop before Slurm kills the job; the next chained job resumes."""
    def __init__(self, minutes):
        self.deadline = time.time() + minutes * 60

    def on_step_end(self, args, state, control, **kw):
        if time.time() > self.deadline:
            print(f"[time budget] stopping at step {state.global_step}, saving checkpoint", flush=True)
            control.should_save = True
            control.should_training_stop = True
        return control


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["detection", "action", "joint"], required=True)
    ap.add_argument("--splits", default=os.path.expanduser("~/ft_splits"))
    ap.add_argument("--train-file"); ap.add_argument("--val-file")
    ap.add_argument("--run-name")
    ap.add_argument("--out-root", default=os.path.expanduser("~/ft_runs"))
    ap.add_argument("--model", default="google/gemma-3-4b-it")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=4096, help="only warns; sequences are never cut")
    ap.add_argument("--hazard-upsample", type=int, default=1)
    ap.add_argument("--save-steps", type=int, default=100)
    ap.add_argument("--time-budget-min", type=float, default=215,
                    help="stop+save after this many minutes (4 h wall limit minus loading/margin)")
    ap.add_argument("--limit", type=int, help="use only N training examples (smoke test)")
    ap.add_argument("--load-in-4bit", action="store_true",
                    help="QLoRA: load the base model in 4-bit (for 24 GB GPUs such as the L4)")
    ap.add_argument("--max-steps", type=int, default=-1)
    a = ap.parse_args()

    run = a.run_name or a.variant
    out = os.path.join(a.out_root, run)
    if os.path.exists(os.path.join(out, "final", "adapter_config.json")):
        print(f"{out}/final already exists - training finished, nothing to do."); return
    train_f = a.train_file or os.path.join(a.splits, f"{a.variant}_train.json")
    val_f = a.val_file or os.path.join(a.splits, f"{a.variant}_val.json")

    processor = AutoProcessor.from_pretrained(a.model)
    processor.tokenizer.padding_side = "right"
    kw = dict(torch_dtype=torch.bfloat16,
              attn_implementation="eager" if "gemma" in a.model.lower() else "sdpa")
    if a.load_in_4bit:
        from transformers import BitsAndBytesConfig
        from peft import prepare_model_for_kbit_training
        kw.update(device_map={"": 0}, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16))
    model = AutoModelForImageTextToText.from_pretrained(a.model, **kw)
    if a.load_in_4bit:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05,
        target_modules=LM_LINEAR, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    system = EMBODIED_SYSTEM_PROMPT if a.variant in USES_SYSTEM_PROMPT else None
    print(f"system prompt: {'authors embodied prompt' if system else 'none'}", flush=True)
    train_ds = SplitDataset(train_f, a.hazard_upsample, a.limit)
    val_ds = SplitDataset(val_f, limit=400)          # small, fixed val subset keeps evals fast
    print(f"train {len(train_ds)}  val {len(val_ds)}  ({train_f})", flush=True)

    args = TrainingArguments(
        output_dir=out, run_name=run,
        num_train_epochs=a.epochs, max_steps=a.max_steps,
        per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr, lr_scheduler_type="cosine", warmup_ratio=0.03, weight_decay=0.0,
        bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10, eval_strategy="steps", eval_steps=a.save_steps,
        save_strategy="steps", save_steps=a.save_steps, save_total_limit=1,
        dataloader_num_workers=4, remove_unused_columns=False, report_to="none",
        seed=0,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=Collator(processor, a.max_len, system),
                      callbacks=[TimeBudget(a.time_budget_min)])
    resume = bool(glob.glob(os.path.join(out, "checkpoint-*")))
    print("resuming from last checkpoint" if resume else "starting fresh", flush=True)
    trainer.train(resume_from_checkpoint=resume)

    total = trainer.state.max_steps
    if trainer.state.global_step >= total:
        model.save_pretrained(os.path.join(out, "final"))
        processor.save_pretrained(os.path.join(out, "final"))
        json.dump(vars(a), open(os.path.join(out, "final", "train_args.json"), "w"), indent=1)
        import shutil                          # free home quota: keep only the final adapter
        for ck in glob.glob(os.path.join(out, "checkpoint-*")):
            shutil.rmtree(ck, ignore_errors=True)
        print(f"DONE -> {out}/final (intermediate checkpoints removed)", flush=True)
    else:
        print(f"stopped at {trainer.state.global_step}/{total}; the next chained job will resume",
              flush=True)


if __name__ == "__main__":
    main()