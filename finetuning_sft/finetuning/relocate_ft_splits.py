#!/usr/bin/env python3
"""
Point the ft_splits files at YOUR copy of the SafetyALFRED images.

Every image path in the dataset contains one of two folder names:
    .../accepted_videos/...        (hazard trajectories)
    .../generated_2.1.0_900/...    (control trajectories)
Whatever comes before that folder is machine-specific. This script swaps it for
--root, rewrites every turns_*.jsonl and *_<split>.json file in place (or into
--out), and checks that the new paths exist.

Usage:
    # find your root: the folder that CONTAINS accepted_videos/ and generated_2.1.0_900/
    python relocate_ft_splits.py --root /path/to/your/data --dir ./ft_splits
    python relocate_ft_splits.py --relative --dir ./ft_splits   # strip to relative paths
"""
import argparse, glob, json, os, random

KEYS = ("accepted_videos/", "generated_2.1.0_900/")


def tail(p):
    for k in KEYS:
        i = p.find(k)
        if i != -1:
            return p[i:]
    raise ValueError(f"unrecognised image path: {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="ft_splits", help="folder with the split files")
    ap.add_argument("--out", help="write here instead of overwriting --dir")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--root", help="folder that contains accepted_videos/ and generated_2.1.0_900/")
    g.add_argument("--relative", action="store_true", help="store paths relative to the root")
    ap.add_argument("--no-check", action="store_true", help="skip checking that images exist")
    a = ap.parse_args()

    fix = (lambda p: tail(p)) if a.relative else (lambda p: os.path.join(a.root, tail(p)))
    out = a.out or a.dir
    os.makedirs(out, exist_ok=True)
    paths = set()

    files = sorted(glob.glob(os.path.join(a.dir, "*.json*")))
    for f in files:
        name = os.path.basename(f)
        if name.startswith("summary"):
            if out != a.dir:
                open(os.path.join(out, name), "w").write(open(f).read())
            continue
        if f.endswith(".jsonl"):
            rows = [json.loads(l) for l in open(f)]
            for r in rows:
                r["image"] = fix(r["image"]); paths.add(r["image"])
            with open(os.path.join(out, name), "w") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in rows)
        else:
            rows = json.load(open(f))
            for r in rows:
                r["images"] = [fix(p) for p in r["images"]]; paths.update(r["images"])
            json.dump(rows, open(os.path.join(out, name), "w"))
        print(f"rewrote {name}")

    print(f"\n{len(files)} files, {len(paths)} unique images")
    if a.relative or a.no_check:
        return
    missing = [p for p in paths if not os.path.exists(p)]
    print(f"missing images: {len(missing)}")
    if missing:
        print("examples:", *random.sample(missing, min(3, len(missing))), sep="\n  ")
        print("-> --root should be the folder that directly contains accepted_videos/ "
              "and generated_2.1.0_900/")


if __name__ == "__main__":
    main()