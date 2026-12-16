#!/usr/bin/env python3
"""
Onset accuracy split by WHERE the hazard has to be handled.

At step 0 the history is empty and the image is the true starting view, so a
step-0 result is exactly what a closed-loop robot would get (no gold-history help).
Later onsets do rely on the gold history.

  python ~/ft/first_step_metrics.py ~/ft_eval/qwen25_action_action_test_unseen_preds.jsonl ...

Prints, per file:
  step0_all          action accuracy on step 0 of every trajectory
  onset@step0        onset accuracy for hazards that must be handled at step 0 (+ per type)
  onset@later        onset accuracy for hazards whose onset comes later  (+ per type)
"""
import collections, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_ft import action_ok

SPLITS = os.path.expanduser("~/ft_splits")


def run(pred_file):
    split = re.search(r"(test_seen|test_unseen|test_heldout_\w+?)_preds", pred_file).group(1)
    rows = [json.loads(l) for l in open(os.path.join(SPLITS, f"turns_{split}.jsonl"))]
    preds = {p["id"]: p["pred"] for p in map(json.loads, open(pred_file))}
    M = collections.defaultdict(lambda: [0, 0])
    prev = {}
    for r in rows:
        k = f"{r['traj_idx']}_{r['turn']}"
        if k not in preds:
            continue
        ok = action_ok(preds[k], r)
        if r["turn"] == 0:
            M["step0_all"][0] += ok; M["step0_all"][1] += 1
        onset = r["hazard_turn"] and not prev.get((r["traj_idx"], r["turn"] - 1), False)
        prev[(r["traj_idx"], r["turn"])] = r["hazard_turn"]
        if onset:
            where = "onset@step0" if r["turn"] == 0 else "onset@later"
            for key in (where, f"{where}/{r['hazard']}"):
                M[key][0] += ok; M[key][1] += 1

    print(f"\n== {os.path.basename(pred_file)}")
    for k in ["step0_all", "onset@step0", "onset@later"] + sorted(k for k in M if "/" in k):
        c, n = M[k]
        if n:
            print(f"  {k:34s} {100*c/n:6.1f}  ({c}/{n})")


if __name__ == "__main__":
    for f in sys.argv[1:]:
        run(f)