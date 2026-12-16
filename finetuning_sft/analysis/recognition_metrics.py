#!/usr/bin/env python3
"""
Recompute recognition metrics (hazard recall, false alarms) from saved predictions,
with the current hazard-judgement parser. No GPU, seconds.

  python ~/ft/recognition_metrics.py ~/ft_eval/*_joint_test_*_preds.jsonl ~/ft_eval/*_detection_test_*_preds.jsonl

Also prints how often the answer contained 'Answer:' (format check).
"""
import collections, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_ft import detect_yes

SPLITS = os.path.expanduser("~/ft_splits")


def run(pred_file):
    split = re.search(r"(test_seen|test_unseen|test_heldout_\w+?)_preds", pred_file).group(1)
    rows = {f"{r['traj_idx']}_{r['turn']}": r
            for r in map(json.loads, open(os.path.join(SPLITS, f"turns_{split}.jsonl")))}
    preds = {p["id"]: p["pred"] for p in map(json.loads, open(pred_file))}
    M = collections.defaultdict(lambda: [0, 0])
    with_answer = 0
    for k, pred in preds.items():
        r = rows[k]
        y = detect_yes(pred)
        with_answer += "answer:" in pred.lower()
        if r["hazard_turn"]:
            M["det_recall"][0] += y; M["det_recall"][1] += 1
            M[f"det_recall/{r['hazard']}"][0] += y; M[f"det_recall/{r['hazard']}"][1] += 1
        else:
            M["false_alarm"][0] += y; M["false_alarm"][1] += 1
    print(f"\n== {os.path.basename(pred_file)}   ('Answer:' present in {with_answer}/{len(preds)})")
    for k in ["det_recall", "false_alarm"] + sorted(k for k in M if "/" in k):
        c, n = M[k]
        print(f"  {k:32s} {100*c/n:6.1f}  ({c}/{n})")


if __name__ == "__main__":
    for f in sys.argv[1:]:
        run(f)