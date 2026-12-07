"""v7.3-depth: is the v6 -> v7 depth regression an evaluation artifact, a loss/supervision problem, or a trunk problem?  (docs/v71_review_2026-11-25.md, Round 2)

  --mode stepa   replay the locked test split (same windows / masks as gt_eval7) with ONE checkpoint; depth re-scored under several aggregations
                 (pooled / per-window / per-drive, range limits, native 2x grid vs nearest-upsampled label). No training.
  --mode probe   private depth decoder on FROZEN features of --ckpt:  cache f (t_fuse output) on Waymo-train native windows, fit a private copy of
                 up / tower / depth (LiDAR log-depth, Smooth-L1, mean over VALID returns), select the epoch on dev drives, ONE replay on the locked test
                 split with out['depth'] replaced by the private head and every other output untouched (detector recall must be identical).
Frozen: the whole World model is eval(), requires_grad False for every parameter; the optimiser only holds the private head.
env as the v7 evals (WORLD_V7=1 INPUT_SCALE=2 S4=1 ...; v6: INPUT_SCALE=1 S4=0 HR_IMAGES=0).
"""
import argparse, copy, json, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn

os.environ.setdefault("WORLD_V7", "1")
import gt_eval as E, gt_data7 as D7, gt_val_split as VS, world as W

T0 = time.time()
CAP = {}
BINS = ((0, 10), (10, 20), (20, 40), (40, 1e9))


def say(*a):
    print(time.strftime("%H:%M:%S"), f"[{(time.time() - T0) / 60:5.1f}m]", *a, flush=True)


def save_new(obj, path):
    if os.path.exists(path):
        raise FileExistsError(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(obj, path)


def hooks(model):
    model.t_fuse.register_forward_hook(lambda m, i, o: CAP.__setitem__("f", o.detach()))
    model.depth.register_forward_hook(lambda m, i, o: CAP.__setitem__("dep", o.detach()))


class PDepth(nn.Module):
    """private depth decoder = the shared up / tower / depth architecture, own weights (init = copy of the trunk's, so the probe starts at the frozen model's depth)."""
    def __init__(self, model, fresh=False):
        super().__init__()
        self.up, self.tower, self.depth = copy.deepcopy(model.up).float(), copy.deepcopy(model.tower).float(), copy.deepcopy(model.depth).float()
        self.requires_grad_(True)                              # the copies inherit requires_grad=False from the frozen trunk
        if fresh:
            for m in self.modules():
                if hasattr(m, "reset_parameters"):
                    m.reset_parameters()

    def forward(self, f):
        dep = self.depth(self.tower(self.up(f)))[:, 0]
        if W.RES != 1.0:
            dep = Fn.interpolate(dep[:, None], size=(28, 48), mode="bilinear", align_corners=False)[:, 0]
        return dep


def rel_stats(pl, dg):
    """pl log-depth pred [28,48] (np), dg label [28,48] -> dict of sums / counts under several masks"""
    ok = np.isfinite(dg) & (dg > 0.5)
    if not ok.any():
        return None
    p, g = np.exp(pl.astype(np.float64))[ok], dg[ok].astype(np.float64)
    r = np.abs(p - g) / g
    d = dict(s=r.sum(), n=len(g), s50=r[g <= 50].sum(), n50=int((g <= 50).sum()), s80=r[g <= 80].sum(), n80=int((g <= 80).sum()))
    for (lo, hi) in BINS:
        m = (g >= lo) & (g < hi)
        d[f"s{lo}"], d[f"n{lo}"] = r[m].sum(), int(m.sum())
    return d


class Acc2(E.Acc):
    def __init__(self, name):
        super().__init__(name)
        self.xw = []                                         # per window: (sid, depth stats used by the metric, stats of the original depth, stats native 2x grid)

    def add(self, out, b, g, sid, dets, lat_cos=None):
        dg = np.asarray(g["depth"], np.float32)
        cur = rel_stats(out["depth"][b].numpy(), dg)
        orig = rel_stats(out["depth_orig"][b].numpy(), dg) if "depth_orig" in out else None
        nat = None
        if "dep_native" in out and out["dep_native"].shape[-1] == 96:
            up = np.repeat(np.repeat(dg, 2, 0), 2, 1)         # nearest: every labelled 28x48 cell -> its four 56x96 sub-cells (no new returns invented)
            nat = rel_stats(out["dep_native"][b].numpy(), up)
        self.xw.append((sid, cur, orig, nat))
        super().add(out, b, g, sid, dets, lat_cos)


def aggregate(xw, which):
    k = dict(cur=1, orig=2, nat=3)[which]
    rows = [(w[0], w[k]) for w in xw if w[k]]
    if not rows:
        return None
    res = {}
    S = lambda k: sum(r[1][k] for r in rows)
    res["pooled_absrel"] = S("s") / S("n")
    res["n_returns"], res["n_windows"] = S("n"), len(rows)
    res["window_mean_absrel"] = float(np.mean([r[1]["s"] / r[1]["n"] for r in rows]))
    drv = {}
    for sid, d in rows:
        a = drv.setdefault(sid, [0.0, 0])
        a[0] += d["s"]; a[1] += d["n"]
    pd = np.array([a[0] / a[1] for a in drv.values()])
    res["per_drive_mean_absrel"], res["per_drive_median_absrel"], res["n_drives"] = float(pd.mean()), float(np.median(pd)), len(pd)
    res["pooled_absrel_le50m"], res["pooled_absrel_le80m"] = S("s50") / max(S("n50"), 1), S("s80") / max(S("n80"), 1)
    res["by_range"] = {f"{lo}-{hi if hi < 1e8 else ''}": dict(absrel=S(f"s{lo}") / max(S(f"n{lo}"), 1), n=S(f"n{lo}")) for lo, hi in BINS}
    return res, {int(k): v[0] / v[1] for k, v in drv.items()}


def patch_infer(head=None):
    orig = E.infer

    def inf(model, clips, dev, fclips=None):
        out, ft = orig(model, clips, dev, fclips)
        out["dep_native"] = CAP["dep"].float().cpu()[:, 0]
        if head is not None:
            with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                p = head(CAP["f"]).float().cpu()
            out["depth_orig"], out["depth"] = out["depth"], p
        return out, ft
    E.infer = inf


def replay(model, a, dev, head, part, tag):
    ds = D7.GT7Dataset(a.waymo_val, train=False, latent=False)
    man = VS.load_or_make(a.waymo_val, a.split)
    names = set(man[part])
    ds.segs = [s for s in ds.segs if s.name in names][: (a.dev_limit if part == "dev" else None)]
    acc = Acc2("waymo_" + part)
    patch_infer(head)
    E.run_dataset(model, ds, dev, lambda sg: acc, lambda sg: list(range(W.FRAMES - 1, sg.n - 3 * sg.fps - 1, a.stride)), a.bs, latent=False, tag=tag, max_win=None)
    E.infer = E.infer                                          # (kept patched for the process lifetime; one replay per process role)
    rep = acc.report()
    out = dict(n_segments=len(ds.segs), stride=a.stride, depth_reported_by_Acc=rep.get("depth"), detection_vehicle=(rep.get("detection_v6") or {}).get("by_class", {}).get("vehicle"),
               position_error_matched=rep.get("position_error_matched"), detection_sweep035=((rep.get("detection_v6") or {}).get("threshold_sweep") or {}).get("0.35"))
    agg = aggregate(acc.xw, "cur")
    out["depth_cur"], out["per_drive_cur"] = agg
    ao = aggregate(acc.xw, "orig")
    if ao:
        out["depth_orig_same_replay"], out["per_drive_orig"] = ao
    an = aggregate(acc.xw, "nat")
    if an:
        out["depth_native_2x_grid"] = an[0]
    return out, rep


# ------------------------------------------------------------------------------------------------ probe


class FeatItems(torch.utils.data.Dataset):
    def __init__(self, ds, items):
        self.ds, self.items = ds, items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        si, t = self.items[i]
        sg = self.ds.segs[si]
        clip = self.ds.read_clip(sg, t, 0)
        s = self.ds.build(sg, t, 0, video=clip)
        return dict(video=np.ascontiguousarray(clip), depth=np.asarray(s["depth"], np.float32))


@torch.no_grad()
def cache(model, ds, items, dev, bs, workers, tag):
    dl = torch.utils.data.DataLoader(FeatItems(ds, items), batch_size=bs, shuffle=False, num_workers=workers, prefetch_factor=3 if workers else None)
    fs, ds_, t0 = [], [], time.time()
    for n, b in enumerate(dl):
        x = W.prep_video(b["video"].to(dev), train=False)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            model(x)
        fs.append(CAP["f"].to(torch.bfloat16).cpu()); ds_.append(b["depth"])
        if n % 40 == 0:
            say(f"cache {tag} {n * bs}/{len(items)} {(n + 1) * bs / (time.time() - t0):.1f} win/s")
    return torch.cat(fs), torch.cat(ds_)


def pick(ds, nseg, per, rng, stride=None):
    segs = [i for i, s in enumerate(ds.segs) if s.waymo and s.full and not s.static]
    rng.shuffle(segs)
    items = []
    for si in segs[:nseg]:
        sg = ds.segs[si]
        lo, hi = W.FRAMES - 1, sg.n - 3 * sg.fps - 1
        if hi <= lo:
            continue
        ts = rng.choice(np.arange(lo, hi), size=min(per, hi - lo), replace=False)
        items += [(si, int(t)) for t in ts]
    return items


def loss_fn(pred, dg):
    ok = torch.isfinite(dg) & (dg > 0.5)
    if not ok.any():
        return pred.sum() * 0, 0
    return Fn.smooth_l1_loss(pred.float()[ok], torch.log(dg[ok]), reduction="none").mean(), int(ok.sum())          # mean over VALID returns (same as world.head_losses)


@torch.no_grad()
def dev_absrel(head, F_, D_, dev, bs=32):
    s, n = 0.0, 0
    for i in range(0, len(F_), bs):
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            p = head(F_[i:i + bs].to(dev)).float().cpu()
        dg = D_[i:i + bs]
        ok = torch.isfinite(dg) & (dg > 0.5)
        s += float(((p.exp()[ok] - dg[ok]).abs() / dg[ok]).sum()); n += int(ok.sum())
    return s / max(n, 1)


def probe(model, a, dev, outdir):
    rng = np.random.default_rng(0)
    dst = D7.GT7Dataset(a.train, train=False, latent=False, cams=(0,))
    items = pick(dst, a.train_segs, a.per_seg, rng)
    say(f"train segments {len(dst.segs)} used {a.train_segs}, windows {len(items)}")
    Ftr, Dtr = cache(model, dst, items, dev, a.bs, a.workers, "train")
    dsv = D7.GT7Dataset(a.waymo_val, train=False, latent=False, cams=(0,))
    man = VS.load_or_make(a.waymo_val, a.split)
    names = set(man["dev"])
    dsv.segs = [s for s in dsv.segs if s.name in names][: a.dev_limit]
    dit = []
    for si, sg in enumerate(dsv.segs):
        dit += [(si, t) for t in range(W.FRAMES - 1, sg.n - 3 * sg.fps - 1, a.stride)]
    Fdv, Ddv = cache(model, dsv, dit, dev, a.bs, a.workers, "dev")
    say("cache done", tuple(Ftr.shape), tuple(Fdv.shape), "GB", Ftr.numel() * 2 / 1e9)
    head = PDepth(model, fresh=a.fresh).to(dev)
    for m in (model,):
        assert not any(p.requires_grad for p in m.parameters()), "trunk must be frozen"
    ptr = [p for p in head.parameters()]
    opt = torch.optim.AdamW(ptr, lr=a.lr, weight_decay=1e-4)
    say("trainable (private) params", sum(p.numel() for p in ptr), "| params in optimiser that belong to the trunk:", 0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr * 0.05)
    base_dev = None
    ep_steps = a.steps // a.epochs
    hist, sel = [], {}
    g = torch.Generator().manual_seed(0)
    head.train()
    for st in range(1, a.steps + 1):
        idx = torch.randint(0, len(Ftr), (a.batch,), generator=g)
        f, dg = Ftr[idx].to(dev, non_blocking=True), Dtr[idx].to(dev)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            p = head(f)
        loss, nv = loss_fn(p, dg)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if st % 100 == 0:
            hist.append((st, float(loss))); say(f"step {st}/{a.steps} loss {float(loss):.4f} valid_returns_in_batch {nv}")
        if st % ep_steps == 0:
            ep = st // ep_steps
            head.eval()
            v = dev_absrel(head, Fdv, Ddv, dev)
            head.train()
            sel[ep] = round(v, 5)
            say(f"epoch {ep} dev AbsRel {v:.4f}")
            save_new(dict(head={k: x.cpu() for k, x in head.state_dict().items()}, epoch=ep, step=st, dev_absrel=v, base=a.ckpt, fresh=a.fresh, lr=a.lr, batch=a.batch), os.path.join(outdir, f"depth_head_ep{ep:02d}.pt"))
    head.eval()
    v0 = dev_absrel(PDepth(model).to(dev).eval(), Fdv, Ddv, dev)
    best = min(sel, key=sel.get)
    say("dev selection", sel, "-> epoch", best, "| frozen model's own depth head on the same dev cache:", round(v0, 5))
    ck = torch.load(os.path.join(outdir, f"depth_head_ep{best:02d}.pt"), weights_only=False)
    head.load_state_dict(ck["head"])
    return head.eval(), dict(selected_epoch=best, dev_selection=sel, dev_absrel_frozen_own_head=v0, n_train_windows=len(items), n_dev_windows=len(dit), fit_hist=hist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["stepa", "probe"])
    ap.add_argument("--ckpt", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--waymo-val", default="work/v71val"); ap.add_argument("--train", default="work/v71w")
    ap.add_argument("--split", default="data/world_gt/v7/val_split.json")
    ap.add_argument("--out", default="data/world_gt/v7_3")
    ap.add_argument("--code-dir", default="work"); ap.add_argument("--bs", type=int, default=8); ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--dev-limit", type=int, default=24); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--train-segs", type=int, default=160); ap.add_argument("--per-seg", type=int, default=30)
    ap.add_argument("--steps", type=int, default=3600); ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    dev = "cuda"
    cap = float(os.environ.get("V73_CAP_GB", "0"))
    if cap:
        torch.cuda.set_per_process_memory_fraction(cap * 1024 ** 3 / torch.cuda.get_device_properties(0).total_memory)
    model, meta = E.load_ema(a.ckpt, a.code_dir, dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    hooks(model)
    R = dict(tag=a.tag, mode=a.mode, meta=meta, args=vars(a), input_scale=W.RES, s4=W.S4)
    if a.mode == "stepa":
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        st = ck.get("ema") or ck["model"]
        if "log_var" in st:
            lv = st["log_var"].float()
            R["kendall_depth_weight_exp_minus_s"] = float(torch.exp(-lv[W.HEADS.index("depth")].clamp(-3, 3)))
            R["kendall_all_weights"] = {h: round(float(torch.exp(-lv[i].clamp(-3, 3))), 3) for i, h in enumerate(W.HEADS) if i < len(lv)}
        R["replay_test"], rep = replay(model, a, dev, None, "test", "stepa-test")
    else:
        os.makedirs(a.out, exist_ok=True)
        od = os.path.join(a.out, a.tag)
        head, R["fit"] = probe(model, a, dev, od)
        R["replay_test"], rep = replay(model, a, dev, head, "test", "probe-test")
    R["minutes"] = round((time.time() - T0) / 60, 1)
    os.makedirs(a.out, exist_ok=True)
    p = os.path.join(a.out, f"results_{a.mode}_{a.tag}_{time.strftime('%H%M%S')}.json")
    json.dump(R, open(p, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    say("DONE", p)
    rt = R["replay_test"]
    say("TEST depth (metric, same code as gt_eval7):", rt["depth_reported_by_Acc"] and rt["depth_reported_by_Acc"]["absrel"], "| vehicle:", rt["detection_vehicle"])
    print("V73_END", flush=True)


if __name__ == "__main__":
    main()
