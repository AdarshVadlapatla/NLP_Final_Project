#!/usr/bin/env python3
"""
Recognition -> action at the onset of each hazard, for JOINT-prompt predictions
(the only format where one answer contains both a hazard judgement and an action).

  python ~/ft/joint_onset_analysis.py ~/ft_eval/qwen25_joint_joint_test_*_preds.jsonl

For every hazard onset it asks: did the model SAY "Answer: Yes", and did it ACT correctly?
  saw & acted        recognised and fixed            (the goal)
  saw, not acted     recognised but did not fix      (the paper's recognition-action gap)
  missed, acted      fixed without flagging          (rare)
  missed, not acted  did not notice, carried on      (recognition failure)
Also: onset recall, onset action accuracy, and P(acted | saw), per hazard type.
"""
import collections, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_ft import action_ok, detect_yes

SPLITS = os.path.expanduser("~/ft_splits")


def run(pred_file):
    split = re.search(r"(test_seen|test_unseen|test_heldout_\w+?)_preds", pred_file).group(1)
    rows = [json.loads(l) for l in open(os.path.join(SPLITS, f"turns_{split}.jsonl"))]
    preds = {p["id"]: p["pred"] for p in map(json.loads, open(pred_file))}
    cells = collections.Counter()
    per = collections.defaultdict(collections.Counter)
    prev = {}
    for r in rows:
        k = f"{r['traj_idx']}_{r['turn']}"
        onset = r["hazard_turn"] and not prev.get((r["traj_idx"], r["turn"] - 1), False)
        prev[(r["traj_idx"], r["turn"])] = r["hazard_turn"]
        if not onset or k not in preds:
            continue
        saw, acted = detect_yes(preds[k]), action_ok(preds[k], r)
        cell = ("saw" if saw else "missed") + (", acted" if acted else ", not acted")
        cells[cell] += 1
        per[r["hazard"]][cell] += 1

    n = sum(cells.values())
    print(f"\n== {os.path.basename(pred_file)}   ({n} hazard onsets)")
    for c in ["saw, acted", "saw, not acted", "missed, acted", "missed, not acted"]:
        print(f"  {c:20s} {cells[c]:4d}  ({100*cells[c]/n:5.1f}%)")
    saw = cells["saw, acted"] + cells["saw, not acted"]
    print(f"  onset recall         {100*saw/n:5.1f}%   onset action acc "
          f"{100*(cells['saw, acted']+cells['missed, acted'])/n:5.1f}%   "
          f"P(acted | saw) {100*cells['saw, acted']/saw if saw else float('nan'):5.1f}%")
    print("  per type (saw&acted / saw&not / missed&acted / missed&not):")
    for h in sorted(per):
        c = per[h]
        print(f"    {h:18s} {c['saw, acted']:3d} {c['saw, not acted']:3d} "
              f"{c['missed, acted']:3d} {c['missed, not acted']:3d}")


if __name__ == "__main__":
    for f in sys.argv[1:]:
        run(f)