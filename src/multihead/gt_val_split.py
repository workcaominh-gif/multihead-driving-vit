"""Dev / locked-test split of the Waymo validation drives, deterministic by segment-name hash. Rank all names by sha1, even ranks = dev, odd = test
(101 / 101 for the full 202). The manifest is written once; later calls reuse it. Model selection uses `dev` only.
  python gt_val_split.py --val DIR_WITH_*.ann.npz --out val_split.json"""
import argparse, hashlib, json, sys
from pathlib import Path


def split(names):
    """per-drive sha1 parity (even = dev, odd = test): a drive's side never changes when drives are added or a Drive listing is stale
    (the old rank-based rule moved drives between dev and test whenever the visible set changed)"""
    par = {n: int(hashlib.sha1(n.encode()).hexdigest(), 16) % 2 for n in names}
    return dict(dev=sorted(n for n in names if par[n] == 0), test=sorted(n for n in names if par[n] == 1))


def load_or_make(val_dir, out):
    out = Path(out)
    if out.exists():
        return json.loads(out.read_text())
    names = [p.name[:-8] for p in Path(val_dir).glob("*.ann.npz")]
    m = split(names)
    m["n_segments"] = len(names)
    m["complete"] = len(names) >= 202
    if m["complete"]:                           # only freeze the manifest once every val drive is packed (the split of a partial list would not be the final one)
        out.write_text(json.dumps(m, indent=1))
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = load_or_make(a.val, a.out)
    print("val split:", len(m["dev"]), "dev /", len(m["test"]), "test; frozen:", m.get("complete", True))
