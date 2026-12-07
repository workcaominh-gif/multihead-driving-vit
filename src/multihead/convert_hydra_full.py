#!/usr/bin/env python3
"""Export the FULL one-trunk multi-head hydra (v7_ep18 trunk + v7.3 depth decoder + v7.5 private heads) as ONE fp16 Core ML mlprogram.

  python ios/tools/convert_hydra_full.py --ckpt edge/v75/v7_5.pt --res 2 --out OUT/hydra_full_r2.mlpackage [--clips a.mp4,b.mp4]

One process = one resolution (world.py reads INPUT_SCALE at import time).  Needs eval/fcw/hydra on the path (done below) and torch + coremltools.
Input  "frames" float16 [1,3,16,224,384], RGB 0..255, 16 frames at 10 fps (1.6 s, 0.1 s apart, the Waymo geometry).  The model normalises and (res 2) bilinearly up-samples x2 to
       448x768 INSIDE the graph, exactly like training (stored 224x384 frame -> x RES), so the app always feeds the 224x384 canvas.
Outputs: see docs/hydra_full_export.md (decoder spec).  Heads left out on purpose: Gaussian splats (gs*), occupancy (bev), latents, keypoints, future depth.
"""
import argparse, json, os, sys, time
HY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "eval", "fcw", "hydra")
sys.path.insert(0, os.path.abspath(HY)); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def build(ckpt_path, res):
    os.environ.update(WORLD_V7="1", INPUT_SCALE=str(res), S4="1", FUTURE_3D="1", FOCAL_HEAD="1", LATENT_MODE="grid", LATENT_DELTA="1", GS_UP="2")
    import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
    import world as W
    import convert_hydra as C
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    st = {k: v.float() for k, v in ck["ema"].items()}
    v75 = ck["v75"]; sd75 = {k: v.float() for k, v in v75["state"].items()}

    class Full(nn.Module):
        K = 64
        def __init__(s):
            super().__init__()
            s.res = res
            net = C.Net(W.GH, W.GW); net.embed_dim = 384
            s.w = W.World(net)
            miss = s.w.load_state_dict({k: v for k, v in st.items() if k in s.w.state_dict() and not k.startswith("net.head")}, strict=False)
            s.miss = [m for m in miss.missing_keys if m not in ("net.pos", "net.pos_embed") and not m.startswith(("gs", "bev", "fdepth"))]
            # v7.3 private depth decoder + v7.5 private heads
            s.d_up = nn.Sequential(nn.ConvTranspose2d(384, 192, 2, 2), nn.GroupNorm(8, 192), nn.GELU(), W.conv_gn(192, 128))
            s.d_tower = nn.Sequential(W.conv_gn(128, 128), W.conv_gn(128, 128)); s.d_depth = nn.Conv2d(128, 1, 1)
            s.d_up.load_state_dict({k[len("depth.up."):]: v for k, v in sd75.items() if k.startswith("depth.up.")}); s.d_tower.load_state_dict({k[len("depth.tower."):]: v for k, v in sd75.items() if k.startswith("depth.tower.")})
            s.d_depth.load_state_dict({k[len("depth.depth."):]: v for k, v in sd75.items() if k.startswith("depth.depth.")})
            s.focal = C.seq(896, 128, 1); s.focal.load_state_dict({k[6:]: v for k, v in sd75.items() if k.startswith("focal.")})
            s.pooled = nn.ModuleDict()
            for n, c in v75["cfg"]["pooled"].items():
                s.pooled[n] = C.PathConv() if c.get("conv") else C.Pooled(c.get("deep", False), 1)
                s.pooled[n].load_state_dict({k[len("pooled." + n) + 1:]: v for k, v in sd75.items() if k.startswith("pooled." + n + ".")})
            s.register_buffer("bcal", sd75["bcal"])
            s.register_buffer("mean", W.MEAN.clone() * 255); s.register_buffer("std", W.STD.clone() * 255)
            s.eval()

        def forward(s, frames):
            w, x = s.w, frames.float()
            x = (x - s.mean) / s.std
            if s.res != 1:
                x = F.interpolate(x.permute(0, 2, 1, 3, 4).flatten(0, 1), size=(W.ENC_H, W.ENC_W), mode="bilinear", align_corners=False).reshape(1, -1, 3, W.ENC_H, W.ENC_W).permute(0, 2, 1, 3, 4)
            tok = w.net(x)
            f = w.t_fuse(torch.cat([tok.mean(1), tok[:, -1] - tok[:, 0]], -1).permute(0, 3, 1, 2).contiguous())
            z = torch.cat([w.spat(f), f.mean((2, 3))], -1)
            d = w.tower(w.up(f))
            dd = w.s4_fuse(torch.cat([F.interpolate(d, scale_factor=2, mode="bilinear", align_corners=False), w.s4(x[:, :, -1])], 1))
            o = w.obj(dd)
            sm = w.sem(w.sem_s4(dd))
            out = {}
            # ---- detection: 3x3 peak NMS + top-K, everything gathered at the peak cell
            heat = torch.sigmoid(w.heat(dd))                                     # 1 6 H4 W4
            keep = (F.max_pool2d(heat, 3, 1, 1) == heat).float() * heat
            H4, W4 = 4 * W.GH, 4 * W.GW
            kmax, kcls = keep[0].max(0)                                          # best class per cell (one detection per cell)
            sc, idx = kmax.flatten().topk(s.K)
            idx = idx.to(torch.int32)
            b0 = W.N_OBJ_BASE
            light = torch.softmax(w.light(dd), 1)
            xm = (torch.arange(W4).float().view(1, 1, W4).expand(1, H4, W4)); ym = (torch.arange(H4).float().view(1, H4, 1).expand(1, H4, W4))
            dmap = torch.cat([F.softplus(o[:, 0:4]) * 0.1, o[:, 4:5], o[:, 5:6], o[:, 18:19], o[:, 19:20], o[:, 20:21], o[:, 21:24], o[:, 24:27], o[:, 27:29],
                              o[:, b0:b0 + W.N_SUB], light, kcls.float()[None, None], xm[None], ym[None]], 1)[0].flatten(1)       # C HW
            g = dmap.index_select(1, idx).t()                                    # K C
            cxc, cyc, cls = g[:, 26], g[:, 27], g[:, 25]
            cx, cy = (cxc + .5) / W4, (cyc + .5) / H4
            box = torch.stack([cx - g[:, 0], cy - g[:, 1], cx + g[:, 2], cy + g[:, 3]], 1)
            det = torch.cat([sc[:, None], cls[:, None], box, torch.exp(g[:, 4:5]), g[:, 5:6], torch.sigmoid(g[:, 6:7]), g[:, 7:8], g[:, 8:9], g[:, 9:12],
                             torch.exp(g[:, 12:15]), g[:, 15:17], g[:, 17:21], g[:, 21:25], cxc[:, None], cyc[:, None]], 1)
            out["det"] = det
            # ---- dense heads
            f2 = w.up  # (kept for readability)
            dp = s.d_depth(s.d_tower(s.d_up(f)))
            if dp.shape[-2:] != (28, 48):
                dp = F.interpolate(dp, size=(28, 48), mode="bilinear", align_corners=False)
            out["depth"] = torch.exp(dp[:, 0])                                   # metres, 28x48 on the 224x384 canvas
            out["seg"] = torch.cat([sm[:, :19], sm[:, 23:24]], 1).argmax(1).float()      # 20 classes (19 cityscapes + cone/barrier) -> index map (float; ints in Core ML are clumsy)
            out["drivable"] = sm[:, 19:22].argmax(1).float()                     # 0 background 1 direct 2 alternative
            out["lane"] = torch.sigmoid(sm[:, 22])                               # lane-marking probability
            out["lane_type"] = sm[:, 24:24 + W.N_LTYPE].argmax(1).float()        # BDD lane_cat - 1 (valid where lane > thr)
            # ---- global heads (v7.5 private heads + trunk heads)
            raw = w.ego(z) if hasattr(w, "ego") else None
            foc = s.focal(z)[:, 0].clamp(-1.5, 1.5).exp()
            fx = foc * 384
            kv = torch.stack([fx / 384, fx / 224, torch.full_like(fx, .5), torch.full_like(fx, .5), torch.zeros_like(fx), torch.zeros_like(fx)], 1)
            def pooled(n):
                h = s.pooled[n]
                return h.net(torch.cat([(z - h.zm) / h.zs, (kv - h.km) / h.ks], 1))[:, 0]
            sp = F.softplus(pooled("speed")) * 10.0; dec = F.softplus(pooled("decel")) * 2.0
            hor = 0.5 + 0.25 * pooled("horizon"); rol = 0.1 * pooled("roll")
            h = s.pooled["path3"]
            ff = f if s.res == 2 else F.interpolate(f, size=(28, 48), mode="bilinear", align_corners=False)
            xs = ((torch.arange(48).float() + .5) * 8).view(1, 1, 1, 48).expand(1, 1, 28, 48); ys = ((torch.arange(28).float() + .5) * 8).view(1, 1, 28, 1).expand(1, 1, 28, 48)
            rays = torch.cat([(xs - 192) / fx.view(-1, 1, 1, 1), (ys - 112) / fx.view(-1, 1, 1, 1)], 1)
            p3 = h.mlp(torch.cat([h.c2(h.c1(torch.cat([ff, rays], 1))).flatten(1), (kv - h.km) / h.ks], 1)).reshape(-1, 5, 2) * 10.0
            brk = torch.sigmoid(s.bcal[:, 0] * raw[:, 1:4] + s.bcal[:, 1])
            out.update(path3=p3[0], path_img=(w.path(z).reshape(-1, 5, 2) * 0.5 + torch.tensor([0.5, 0.7]))[0], speed=sp, brake=brk[0], decel=dec, horizon=hor, roll=rol, focal=foc,
                       motion=(w.motion(z) * torch.tensor([10, 3, 1, 0.1, 0.1, 0.3]))[0],
                       scene=torch.cat([torch.softmax(w.scene(z)[:, :4], -1), torch.softmax(w.scene(z)[:, 4:], -1)], -1)[0])
            return tuple(out[k] for k in s.NAMES)
    Full.NAMES = ["det", "depth", "seg", "drivable", "lane", "lane_type", "path3", "path_img", "speed", "brake", "decel", "horizon", "roll", "focal", "motion", "scene"]
    return Full(), W


def canvas_clip(video, start, n=16, fps=10):
    """16 frames @ fps -> [1,3,16,224,384] float RGB 0..255, the Waymo geometry (eval/fcw/hydra/gt_pack_waymo.py): centred 3:2 crop scaled to 384x256 (area), rows 16..240 kept."""
    import subprocess, numpy as np
    vf = f"fps={fps},crop='min(iw,1.5*ih)':ih,scale=384:256:flags=area"
    b = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", str(start), "-t", str(n / fps + 0.5), "-i", video, "-vf", vf, "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    a = np.frombuffer(b, np.uint8)[: n * 256 * 384 * 3].reshape(n, 256, 384, 3)[:, 16:240]
    return np.ascontiguousarray(a.transpose(3, 0, 1, 2)[None]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True); ap.add_argument("--res", type=int, default=2)
    ap.add_argument("--units", default="CPU_ONLY,ALL", help="comma list of compute units for parity/latency (ALL compiles for the ANE and can take very long at res 2)")
    ap.add_argument("--clips", default="", help="comma list of video[@start_s] for the parity check")
    a = ap.parse_args()
    import numpy as np, torch, coremltools as ct
    torch.set_num_threads(4)
    m, W = build(a.ckpt, a.res)
    print("missing keys:", m.miss[:8], len(m.miss), flush=True)
    ex = torch.rand(1, 3, 16, 224, 384) * 255
    with torch.no_grad():
        ref0 = m(ex)
        tr = torch.jit.trace(m, ex, strict=False)
    print({n: tuple(t.shape) for n, t in zip(m.NAMES, ref0)}, flush=True)
    t0 = time.time()
    ml = ct.convert(tr, inputs=[ct.TensorType("frames", shape=(1, 3, 16, 224, 384), dtype=np.float16)], outputs=[ct.TensorType(n) for n in m.NAMES],
                    compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.iOS17, convert_to="mlprogram", skip_model_load=True)
    ml.short_description = f"Hydra full v7_ep18 + v7.5 heads, res {a.res} (one trunk, all phone heads)"
    ml.user_defined_metadata.update(version="v7.5-full", res=str(a.res), fps="10", input="1x3x16x224x384 RGB 0..255 (3:2 centre crop 384x256, rows 16..240)", outputs=",".join(m.NAMES),
                                    classes=",".join(W.CLASSES), subs=",".join(W.SUBS), seg_classes="19 cityscapes + cone_barrier")
    ml.save(a.out)
    sz = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(a.out) for f in fs)
    print(f"converted in {time.time() - t0:.0f}s size {sz / 1e6:.1f} MB", flush=True)
    clips = []
    for c in [x for x in a.clips.split(",") if x]:
        v, _, s = c.partition("@"); clips.append(canvas_clip(v, float(s or 5)))
    while len(clips) < 2:
        clips.append((torch.rand(1, 3, 16, 224, 384) * 255).numpy())
    rep = dict(res=a.res, package_bytes=sz, shapes={n: list(t.shape) for n, t in zip(m.NAMES, ref0)}, parity={}, latency={})
    for cu_name, cu in [(u, getattr(ct.ComputeUnit, u)) for u in a.units.split(",")]:
        mdl = ct.models.MLModel(a.out, compute_units=cu)
        errs = {n: [] for n in m.NAMES}
        for x in clips:
            with torch.no_grad():
                ref = dict(zip(m.NAMES, [t.numpy() for t in m(torch.from_numpy(x))]))
            got = {k: np.asarray(v, np.float64) for k, v in mdl.predict({"frames": x.astype(np.float16)}).items()}
            for n in m.NAMES:
                r, g = ref[n].astype(np.float64), got[n].reshape(ref[n].shape)
                if n == "det":
                    sel = r[:, 0] > 0.3                               # confident rows; match by cell index + class
                    key = {(int(q[1]), int(q[-2]), int(q[-1])): q for q in g}
                    rows = [(q, key.get((int(q[1]), int(q[-2]), int(q[-1])))) for q in r[sel]]
                    found = [(q, p) for q, p in rows if p is not None]
                    e = dict(n_conf=int(sel.sum()), n_matched=len(found), max_abs=float(max([np.abs(q[2:-2] - p[2:-2]).max() for q, p in found] + [0])), score_max_abs=float(max([abs(q[0] - p[0]) for q, p in found] + [0])))
                    errs[n].append(e)
                elif n in ("seg", "drivable", "lane_type"):
                    errs[n].append(dict(pixel_agree=float((r == g).mean())))
                else:
                    ab = np.abs(r - g); errs[n].append(dict(max_abs=float(ab.max()), max_rel=float((ab / (np.abs(r) + 1e-3)).max()), ref_absmax=float(np.abs(r).max())))
        if cu_name == "CPU_ONLY":
            rep["parity"] = errs
        ts = []
        for _ in range(5):
            t1 = time.time(); mdl.predict({"frames": clips[0].astype(np.float16)}); ts.append(time.time() - t1)
        rep["latency"][cu_name] = dict(median_s=round(float(np.median(ts)), 3), min_s=round(float(min(ts)), 3))
        print(cu_name, rep["latency"][cu_name], flush=True)
    json.dump(rep, open(os.path.splitext(a.out)[0] + "_report.json", "w"), indent=1)
    print(json.dumps(rep["parity"], indent=0)[:3000])


if __name__ == "__main__":
    main()
