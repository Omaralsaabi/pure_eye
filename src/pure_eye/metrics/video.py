"""Tier 2 (video) metrics. See docs/DECISIONS.md D-007 and D-008.

Frame level: key frames become "images" and are scored exactly like Tier 1.
Track level (at an operating point):
  - a GT track is *found* if a kept prediction matches it (IoU >= 0.5) in >= 50% of its
    key frames, and *correct* if the majority label of those matches is its gender;
    track recall(c) = correct GT tracks of c / GT tracks of c.
  - each predicted track is assigned to the GT track it matches most often; among
    predicted tracks whose majority label is c: correct if that GT track is c, wrong if
    it is the other gender, false if it matches no GT track in most of its key frames.
    Predicted tracks that mostly sit on ignore regions are left out.
    track precision(c) = correct / (correct + wrong + false).
  - flip rate: changes of the online label per track per minute, counting only frames where the
    person would be shown (online score above the operating threshold), so weak detections that a
    viewer never sees do not count (D-022).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from pure_eye.metrics.detection import IOU, _iou, evaluate

T2 = Path("data/tier2")
CLASSES = ("man", "woman")


def split_videos(split: str) -> list[str]:
    """Alternate videos (sorted by #people) into dev (tune thresholds) and test (report)."""
    vids = [v.replace(".mp4", "") for v in json.loads((T2 / "selected.json").read_text())]
    import pandas as pd

    df = pd.read_csv("data/personpath22/test_videos.csv")
    order = df.set_index(df.vid.str.replace(".mp4", "")).loc[vids].sort_values("tracks").index.tolist()
    if split == "all":
        return order
    return order[0::2] if split == "dev" else order[1::2]


def load_labels(path: Path = T2 / "labels.json") -> dict:
    return json.loads(path.read_text())


def build_gt(videos: list[str], labels: dict) -> tuple[dict, dict]:
    """Returns (gt in Tier 1 format over key frames, per-GT-track info)."""
    images, anns, tracks = [], [], {}
    for v in videos:
        meta = json.loads((T2 / v / "tracks.json").read_text())
        lab = labels.get(v, {})
        for tid, tr in meta["tracks"].items():
            g = lab.get(tid, {}).get("label", "unsure") if isinstance(lab.get(tid), dict) else lab.get(tid, "unsure")
            final = "ignore" if tr["pp_ignore"] or g not in CLASSES else g
            tracks[(v, tid)] = {"label": final, "n_keys": len(tr["boxes"]), "pp_label": tr["pp_label"]}
            for f, b in tr["boxes"].items():
                anns.append({
                    "image_id": f"{v}#{f}",
                    "bbox": b[:4],
                    "label": final,
                    "attrs": {"track": tid, "pp_label": b[4], "occluded": b[4] == "severly_occluded_person",
                              "background": b[4] == "person_in_background"},
                })
        for f in meta["keyframes"]:
            images.append({"id": f"{v}#{f}", "width": meta["width"], "height": meta["height"]})
    return {"name": "tier2", "classes": list(CLASSES), "images": images, "annotations": anns}, tracks


def load_run(run_dir: Path, videos: list[str], tracker: dict | None = None) -> dict:
    """Load per-frame people (scripts/run_tier2.py) and track them now (D-016)."""
    return {v: retrack(json.loads((run_dir / f"{v}.json").read_text()), tracker or {}) for v in videos}


def _raw_row(p):
    x1, y1, x2, y2, s, pw = p
    if pw is None:
        return [x1, y1, x2, y2, "person", s]
    return [x1, y1, x2, y2, "woman", s * pw] if pw >= 0.5 else [x1, y1, x2, y2, "man", s * (1 - pw)]


def retrack(r: dict, tracker: dict) -> dict:
    from pure_eye.video.tracking import GenderTracker

    meta = json.loads((T2 / r["video"] / "tracks.json").read_text())
    keys = set(meta["keyframes"])
    gt = GenderTracker(r["fps"], **tracker)
    for f in sorted(r["people"], key=int):
        gt.update(int(f), [tuple(p) for p in r["people"][f]])
    off = gt.offline()
    frames = {}
    for f, rows in off.items():
        if f not in keys:
            continue
        frames[str(f)] = {
            "raw": [_raw_row(p) for p in r["people"][str(f)]],
            "tracked": [r_[:4] + [r_[6], r_[7], r_[8], r_[10], r_[11]] for r_ in rows],
        }
    seq: dict[int, list] = {}
    for _, rows in gt.history:
        for r_ in rows:
            seq.setdefault(r_[6], []).append((r_[7], r_[8]))
    return {"video": r["video"], "fps": r["fps"], "stride": r["stride"], "frames": frames,
            "online_seq": {str(k): v for k, v in seq.items()}, "mean_ms": r["mean_ms"],
            "classifier_calls_per_frame": gt.classifier_calls / max(1, gt.frames)}


def frame_preds(run: dict, variant: str) -> dict:
    """variant: raw | online | offline -> {image_id: [[x1,y1,x2,y2,label,score]]}"""
    out = {}
    for v, r in run.items():
        for f, fr in r["frames"].items():
            if variant == "raw":
                rows = [p[:6] for p in fr["raw"]]
            elif variant == "online":
                rows = [p[:4] + [p[5], p[6]] for p in fr["tracked"] if p[6] >= 0]  # < 0: added offline to fill a gap
            else:
                rows = [p[:4] + [p[7], p[8]] for p in fr["tracked"]]
            out[f"{v}#{f}"] = rows
    return out


def track_metrics(gt: dict, gt_tracks: dict, run: dict, thr: dict, variant: str = "offline") -> dict:
    li, si = (5, 6) if variant == "online" else (7, 8)
    by_img = defaultdict(list)
    for a in gt["annotations"]:
        by_img[a["image_id"]].append(a)
    gt_hits = defaultdict(list)  # (v,tid) -> labels predicted on it
    pred_app = defaultdict(list)  # (v,ptid) -> list of (gt key or None or 'ignore', label)
    for v, r in run.items():
        for f, fr in r["frames"].items():
            img = f"{v}#{f}"
            g = by_img.get(img, [])
            gb = np.array([a["bbox"] for a in g]).reshape(-1, 4)
            ps = [p for p in fr["tracked"] if p[si] >= thr.get(p[li], thr["person"])]
            ps.sort(key=lambda p: -p[si])
            if not ps:
                continue
            iou = _iou(np.array([p[:4] for p in ps]).reshape(-1, 4), gb)
            used = np.zeros(len(g), bool)
            for k, p in enumerate(ps):
                key = None
                if len(g):
                    real = [j for j in range(len(g)) if not used[j] and g[j]["label"] != "ignore"]
                    if real:
                        j = max(real, key=lambda j: iou[k, j])
                        if iou[k, j] >= IOU:
                            used[j] = True
                            key = (v, g[j]["attrs"]["track"])
                            gt_hits[key].append(p[li])
                    if key is None and iou[k].max() >= IOU:
                        key = "ignore"
                pred_app[(v, p[4])].append((key, p[li]))
    res = {c: Counter() for c in CLASSES}
    for key, info in gt_tracks.items():
        c = info["label"]
        if c not in CLASSES:
            continue
        hits = gt_hits.get(key, [])
        res[c]["gt"] += 1
        if len(hits) >= 0.5 * info["n_keys"]:
            res[c]["found"] += 1
            maj = Counter(h for h in hits if h in CLASSES).most_common(1)
            if maj and maj[0][0] == c:
                res[c]["correct"] += 1
    for key, apps in pred_app.items():
        labs = Counter(l for _, l in apps if l in CLASSES).most_common(1)
        if not labs:
            continue
        c = labs[0][0]
        tgt = Counter(k for k, _ in apps).most_common(1)[0][0]
        if tgt == "ignore":
            continue
        if tgt is None:
            res[c]["false_track"] += 1
        elif gt_tracks[tgt]["label"] == c:
            res[c]["pred_correct"] += 1
        else:
            res[c]["pred_wrong"] += 1
    out = {}
    for c in CLASSES:
        r = res[c]
        npred = r["pred_correct"] + r["pred_wrong"] + r["false_track"]
        out[c] = {
            **dict(r),
            "track_recall": r["correct"] / r["gt"] if r["gt"] else float("nan"),
            "track_precision": r["pred_correct"] / npred if npred else float("nan"),
        }
    # flip rate (online labels over all processed frames)
    flips, minutes = 0, 0.0
    for v, r in run.items():
        dt = r["stride"] / r["fps"] / 60
        for s in r["online_seq"].values():
            s = [lab for lab, sc in s if lab in CLASSES and sc >= thr[lab]]
            flips += sum(1 for a, b in zip(s, s[1:]) if a != b)
            minutes += len(s) * dt
    out["flips_per_track_minute"] = flips / minutes if minutes else float("nan")
    return out


def evaluate_run(run_dir: Path, labels: dict, split: str, thr: dict | None = None, tracker: dict | None = None) -> dict:
    vids = split_videos(split)
    gt, gt_tracks = build_gt(vids, labels)
    run = load_run(run_dir, vids, tracker)
    rep = {"split": split, "videos": len(vids), "frame": {}}
    for variant in ("raw", "online", "offline"):
        t = None if thr is None else thr.get(variant)
        rep["frame"][variant] = evaluate(gt, frame_preds(run, variant), thr=t,
                                         slices=["all", "small(<10%H)", "medium(10-30%H)", "large(>=30%H)"])
    tthr = (thr or {}).get("offline") or rep["frame"]["offline"]["thr"]
    tthr = dict(tthr)
    tthr.setdefault("person", min(tthr["man"], tthr["woman"]))
    rep["track_offline"] = track_metrics(gt, gt_tracks, run, tthr, "offline")
    othr = dict((thr or {}).get("online") or rep["frame"]["online"]["thr"])
    othr.setdefault("person", min(othr["man"], othr["woman"]))
    rep["track_online"] = track_metrics(gt, gt_tracks, run, othr, "online")
    rep["mean_ms"] = float(np.mean([r["mean_ms"] for r in run.values()]))
    rep["classifier_calls_per_frame"] = float(np.mean([r["classifier_calls_per_frame"] for r in run.values()]))
    rep["tracker"] = tracker or {}
    rep["n_gt_tracks"] = Counter(t["label"] for t in gt_tracks.values())
    return rep
