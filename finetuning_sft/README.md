#!/usr/bin/env python3
"""
Run on Great Lakes. Uploads ONLY the images the fine-tuning splits use, plus the
split files (relative paths), to a PRIVATE Hugging Face dataset repo, without
making a local copy: it builds a folder of symlinks (a few MB) and uploads that.

    python ~/upload_to_hf.py --repo <your-hf-username>/safetyalfred-ft --dry-run
    python ~/upload_to_hf.py --repo <your-hf-username>/safetyalfred-ft

Needs a Hugging Face token with WRITE access (huggingface.co/settings/tokens),
saved once with:  python -c "from huggingface_hub import login; login()"
Re-running resumes an interrupted upload.

Repo layout (what Colab downloads):
    data/accepted_videos/...  data/generated_2.1.0_900/...  ft_splits/*.json(l)
"""
import argparse, glob, json, os

KEYS = ("accepted_videos/", "generated_2.1.0_900/")


def tail(p):
    for k in KEYS:
        i = p.find(k)
        if i != -1:
            return p[i:]
    raise ValueError(p)


ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True, help="e.g. ralessa/safetyalfred-ft")
ap.add_argument("--splits", default=os.path.expanduser("~/ft_splits"))
ap.add_argument("--stage", default=os.path.expanduser("~/hf_upload_stage"))
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()

files = sorted(glob.glob(os.path.join(a.splits, "*.json*")))
images = set()
for f in files:
    if os.path.basename(f).startswith("turns_"):
        images.update(json.loads(l)["image"] for l in open(f))
missing = [p for p in images if not os.path.exists(p)]
print(f"{len(images)} images, {sum(os.path.getsize(p) for p in images if os.path.exists(p))/1e9:.2f} GB,"
      f" missing: {len(missing)}")
if missing:
    raise SystemExit(f"missing images, e.g. {missing[0]}")

# 1. stage: symlinks to the real images + relative-path split files (no image copies)
for p in images:
    dst = os.path.join(a.stage, "data", tail(p))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.lexists(dst):
        os.symlink(os.path.realpath(p), dst)
os.makedirs(os.path.join(a.stage, "ft_splits"), exist_ok=True)
for f in files:
    name, dst = os.path.basename(f), os.path.join(a.stage, "ft_splits", os.path.basename(f))
    if name.startswith("summary"):
        open(dst, "w").write(open(f).read()); continue
    if f.endswith(".jsonl"):
        rows = [json.loads(l) for l in open(f)]
        for r in rows: r["image"] = tail(r["image"])
        open(dst, "w").writelines(json.dumps(r) + "\n" for r in rows)
    else:
        rows = json.load(open(f))
        for r in rows: r["images"] = [tail(p) for p in r["images"]]
        json.dump(rows, open(dst, "w"))
print(f"staged in {a.stage} (symlinks + {len(files)} split files)")
if a.dry_run:
    raise SystemExit("dry run: nothing uploaded")

# 2. upload (private, resumable, follows the symlinks)
from huggingface_hub import HfApi
api = HfApi()
api.create_repo(a.repo, repo_type="dataset", private=True, exist_ok=True)
api.upload_large_folder(repo_id=a.repo, repo_type="dataset", folder_path=a.stage,
                        private=True, num_workers=8)
print(f"DONE: https://huggingface.co/datasets/{a.repo}  (private)")
print(f"you can now delete the staging folder:  rm -rf {a.stage}")
