"""gt7: copy the v7.1 data from the Drive mount to local disk (the VM starts empty). Idempotent; .ann.npz is copied last so a half-copied shard is skipped.
  python v71_data.py   -> work/v71w (Waymo train), work/v71b (BDD train), work/v71val (Waymo val, all drives), work/v71bval (BDD val)"""
import glob, hashlib, os, shutil, time
from concurrent.futures import ThreadPoolExecutor

F = os.environ.get("V71_FULL", "data/world_gt/full")
SUF = (".jpg", ".c2.jpg", ".c3.jpg", ".hr.jpg", ".hr.c2.jpg", ".hr.c3.jpg", ".hr.npz", ".ann.npz")
h = lambda n: hashlib.sha1(n.encode()).hexdigest()  # noqa: E731


def shards(pattern, prefix=""):
    out = {}
    for d in sorted(glob.glob(f"{F}/{pattern}")):
        for p in glob.glob(f"{glob.escape(d)}/{prefix}*.ann.npz"):
            out.setdefault(os.path.basename(p)[:-8], d)
    return out


def copy(job):
    (name, src), dst = job
    for s in SUF:
        a, b = f"{src}/{name}{s}", f"{dst}/{name}{s}"
        if os.path.exists(b) or not os.path.exists(a):
            continue
        for k in range(3):
            try:
                shutil.copy(a, b + ".tmp"); os.replace(b + ".tmp", b); break
            except OSError as e:
                print("retry", name, s, e, flush=True); time.sleep(5)


def pick(m, n):
    return [(k, m[k]) for k in sorted(m, key=h)[:n]]


def main():
    jobs = []
    for dst, items in (("work/v71val", pick(shards("waymo_val*"), 10 ** 6)),
                       ("work/v71bval", pick(shards("bdd_val", "bddv"), 60) + pick(shards("bdd_val", "bdds"), 8)),
                       ("work/v71w", pick(shards("waymo_train*"), int(os.environ.get("NW", "220")))),
                       ("work/v71b", pick(shards("bdd_train", "bddv"), int(os.environ.get("NBV", "360"))) + pick(shards("bdd_train", "bdds"), int(os.environ.get("NBS", "60"))))):
        if os.environ.get("V71_ONLY") == "val" and "val" not in os.path.basename(dst):
            continue
        os.makedirs(dst, exist_ok=True)
        print(dst, len(items), "shards", flush=True)
        jobs += [(it, dst) for it in items]
    t0 = time.time()
    with ThreadPoolExecutor(12) as ex:
        for i, _ in enumerate(ex.map(copy, jobs)):
            if (i + 1) % 100 == 0:
                print(f"{time.strftime('%T')} {i + 1}/{len(jobs)} shards ({time.time() - t0:.0f}s)", flush=True)
    print("DATA_END", flush=True)


if __name__ == "__main__":
    main()
