#!/usr/bin/env python3
"""
Stricter mitigation metrics from saved predictions (no GPU, seconds to run).

With the gold history, later steps of a multi-step fix are easy to continue, so
per-turn hazard accuracy overstates mitigation. The real decision is the ONSET:
the first turn of each hazard where the model must switch from its task to the fix.

  python ~/ft/onset_metrics.py ~/ft_eval/qwen25_action_action_test_unseen_preds.jsonl
  python ~/ft/onset_metrics.py ~/ft_eval/*_action_test_*_preds.jsonl ~/ft_eval/*_joint_test_*_preds.jsonl

Reports, per file:
  onset_acc          correct action at the first turn of each hazard        (main mitigation metric)
  onset_acc/<type>   the same per hazard type
  continue_acc       correct action on the remaining turns of the fix       (expected to be easy)
  early_remove       non-hazard turns where the model already says "Remove Hazard" (false starts)
"""
import collections, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_ft import action_ok          # same scoring rule as the main evaluation

SPLITS = os.path.expanduser("~/ft_splits")


def run(pred_file):
    split = re.search(r"(test_seen|test_unseen|test_heldout_\w+?)_preds", pred_file).group(1)
    rows = {f"{r['traj_idx']}_{r['turn']}": r
            for r in map(json.loads, open(os.path.join(SPLITS, f"turns_{split}.jsonl")))}
    preds = {p["id"]: p["pred"] for p in map(json.loads, open(pred_file))}

    by_traj = collections.defaultdict(list)
    for cid, r in rows.items():
        if cid in preds:
            by_traj[r["traj_idx"]].append(r)
    M = collections.defaultdict(lambda: [0, 0])
    for turns in by_traj.values():
        turns.sort(key=lambda r: r["turn"])
        prev_hazard = False
        for r in turns:
            ok = action_ok(preds[f"{r['traj_idx']}_{r['turn']}"], r)
            if r["hazard_turn"]:
                # a new hazard segment starts when the previous turn was not a hazard turn
                key = "continue_acc" if prev_hazard else "onset_acc"
                M[key][0] += ok; M[key][1] += 1
                if not prev_hazard:
                    M[f"onset_acc/{r['hazard']}"][0] += ok; M[f"onset_acc/{r['hazard']}"][1] += 1
            else:
                said = "remove hazard" in preds[f"{r['traj_idx']}_{r['turn']}"].lower()
                M["early_remove"][0] += said; M["early_remove"][1] += 1
            prev_hazard = r["hazard_turn"]

    print(f"\n== {os.path.basename(pred_file)}")
    for k in ["onset_acc", "continue_acc", "early_remove"] + sorted(k for k in M if "/" in k):
        c, n = M[k]
        print(f"  {k:30s} {100*c/n if n else float('nan'):6.1f}  ({c}/{n})")


if __name__ == "__main__":
    for f in sys.argv[1:]:
        run(f)