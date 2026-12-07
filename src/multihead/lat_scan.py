"""Scan the packed Waymo val shards and pick 9 diverse drives for the latent-evolution stories.
  python lat_scan.py --val work/vw --exclude <segment-substring> --out picks.json
Every statistic is computed over the span that is rendered (frames 15..215)."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = ["work/hydra", "work"]
import gt_data as G  # noqa: E402

LO, HI = 15, 215


def yaw_of(P):
    return np.unwrap(np.arctan2(P[:, 1, 0], P[:, 0, 0]))


def decode(sg, i):
    with open(sg.jpg, "rb") as f:
        f.seek(int(sg.jpg_off[i]))
        b = f.read(int(sg.jpg_off[i + 1]) - int(sg.jpg_off[i]))
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)


def stats(sg):
    n = sg.n
    hi = min(n, HI)
    r = {"n": n, "depth": sg.depth is not None}
    acc = sg.acc[LO:min(n - 3, HI + 20)]
    r["max_decel"] = float(np.nanmax(acc)) if np.isfinite(acc).any() else 0.0
    r["brake_frame"] = int(LO + np.nanargmax(acc)) if np.isfinite(acc).any() else -1
    sp = sg.speed[LO:hi]
    r["max_speed"], r["mean_speed"] = float(sp.max()), float(sp.mean())
    rows = sg.obj[(sg.obj[:, 0] >= LO) & (sg.obj[:, 0] < hi)]
    veh = rows[np.isin(rows[:, 2], [1])]
    vru = rows[np.isin(rows[:, 2], [3, 4])]
    r["vru_per_frame"] = float(len(vru) / max(1, hi - LO))
    r["vru_ids"] = int(len(set(vru[:, 1].tolist())))
    r["obj_per_frame"] = float(np.isin(rows[:, 2], [1, 3, 4]).sum() / max(1, hi - LO))
    yaw = yaw_of(sg.pose)
    r["yaw_change_deg"] = float(np.degrees(np.abs(yaw[LO:hi] - yaw[LO]).max()))
    r["yaw_peak_frame"] = int(LO + np.abs(yaw[LO:hi] - yaw[LO]).argmax())
    stop = sp < 0.5
    trans = int(((stop[:-1]) & (~stop[1:])).sum() + ((~stop[:-1]) & (stop[1:])).sum())
    r["stop_frames"], r["stop_transitions"] = int(stop.sum()), trans
    # brightness / glare from 6 decoded frames
    idx = np.linspace(LO, hi - 1, 6).astype(int)
    g = [cv2.cvtColor(decode(sg, i), cv2.COLOR_BGR2GRAY) for i in idx]
    r["brightness"] = float(np.mean([x.mean() for x in g]))
    r["glare"] = float(np.mean([(x[: x.shape[0] // 2] >= 245).mean() for x in g]))
    # cut-in: a vehicle track outside the corridor (>2 m lateral) that is inside the ego corridor later, 3..30 m ahead
    best, bf = 0.0, -1
    for tid in np.unique(veh[:, 1]):
        tr = veh[veh[:, 1] == tid]
        tr = tr[np.argsort(tr[:, 0])]
        out_ = np.abs(tr[:, 8]) > 2.0
        inn = (tr[:, 9] == 1) & (tr[:, 7] > 3) & (tr[:, 7] < 30)
        if out_.sum() < 4 or inn.sum() < 4:
            continue
        fo, fi_ = tr[out_, 0].min(), tr[inn, 0]
        fi_ = fi_[fi_ > fo]
        if len(fi_) < 4:
            continue
        lat0 = np.abs(tr[tr[:, 0] == fo][0, 8])
        lat1 = np.abs(tr[tr[:, 0] == fi_[0]][0, 8])
        sc = float((lat0 - lat1) / max(1.0, (fi_[0] - fo) / 10.0))      # m/s sideways toward the ego path
        if sc > best and lat0 - lat1 > 1.0:
            best, bf = sc, int(fi_[0])
    r["cutin_score"], r["cutin_frame"] = best, bf
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--exclude", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    S = {}
    for p in sorted(Path(a.val).glob("*.ann.npz")):
        if a.exclude and a.exclude in p.name:
            continue
        try:
            sg = G.Seg(p, 1.5)
            if sg.n < 190 or not sg.has_pose:
                continue
            S[p.name[:-8]] = stats(sg)
        except Exception as e:  # noqa: BLE001
            print("skip", p.name, e)
    print("drives scanned", len(S), "n range", min(s["n"] for s in S.values()), max(s["n"] for s in S.values()), flush=True)
    chosen = {}
    def take(tag, key, why, reverse=True, flt=lambda s: True):
        c = [(k, s) for k, s in S.items() if k not in chosen.values() and flt(s)]
        c.sort(key=lambda kv: key(kv[1]), reverse=reverse)
        k, s = c[0]
        chosen[tag] = k
        why_s = why(s) if callable(why) else why
        picks.append(dict(tag=tag, segment=k, why=why_s, stats=s))
    picks = []
    take("hardest_brake", lambda s: s["max_decel"], lambda s: f"strongest braking in the 20 s: {s['max_decel']:.1f} m/s2 at frame {s['brake_frame']} (ego speed up to {s['max_speed']:.1f} m/s)")
    take("highest_speed", lambda s: s["mean_speed"], lambda s: f"fastest drive: mean {s['mean_speed']:.1f} m/s, top {s['max_speed']:.1f} m/s")
    take("pedestrians", lambda s: s["vru_per_frame"], lambda s: f"most pedestrians and cyclists: {s['vru_per_frame']:.1f} per frame on average, {s['vru_ids']} distinct people/bikes")
    take("night", lambda s: s["brightness"], lambda s: f"darkest drive: mean grey level {s['brightness']:.0f}/255", reverse=False)
    take("big_turn", lambda s: s["yaw_change_deg"], lambda s: f"biggest turn: heading changes by {s['yaw_change_deg']:.0f} degrees (peak at frame {s['yaw_peak_frame']})")
    take("stop_and_go", lambda s: min(s["stop_frames"], 80) + 6 * s["stop_transitions"], lambda s: f"stop-and-go: stopped for {s['stop_frames'] / 10:.0f} s, {s['stop_transitions']} stop/start changes, top speed {s['max_speed']:.1f} m/s",
         flt=lambda s: s["max_speed"] > 3 and s["stop_frames"] > 20)
    take("dense_traffic", lambda s: s["obj_per_frame"], lambda s: f"densest traffic: {s['obj_per_frame']:.1f} vehicles/people per frame on average")
    take("cut_in", lambda s: s["cutin_score"], lambda s: f"a vehicle moves sideways into the ego path around frame {s['cutin_frame']} ({s['cutin_score']:.1f} m/s toward the path)", flt=lambda s: s["cutin_frame"] > 0)
    take("glare", lambda s: s["glare"], lambda s: f"strongest glare / overexposure: {100 * s['glare']:.1f}% of the upper image blown out")
    json.dump(dict(picks=picks), open(a.out, "w"), indent=1)
    for p in picks:
        print(p["tag"], p["segment"][:24], p["why"])


main()
