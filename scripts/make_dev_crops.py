"""Detector crops of labelled people from the Tier 2 *dev* videos, for judging classifiers (D-022).

  uv run python scripts/make_dev_crops.py runs/tier2_people_5fps/<model>
Up to 12 crops per track, cut from the *detector's* box as in production. Evaluation only:
these are never used for training (PersonPath22 is CC BY-NC). Output: runs/dev_crops/{*.jpg,meta.csv}
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pure_eye.metrics.detection import CLASSES, IOU, _iou
from pure_eye.metrics.video import T2, build_gt, load_labels, split_videos
from pure_eye.models.classifiers import crop

OUT = Path("runs/dev_crops")


def main() -> None:
    run, per = Path(sys.argv[1]), 12
    OUT.mkdir(parents=True, exist_ok=True)
    gt, tracks = build_gt(split_videos("dev"), load_labels())
    by = defaultdict(list)
    for a in gt["annotations"]:
        by[a["image_id"]].append(a)
    hits = defaultdict(list)
    for img, g in by.items():
        v, f = img.split("#")
        ps = json_cache(run, v)["people"].get(f, [])
        if not ps:
            continue
        iou, used = _iou(np.array([p[:4] for p in ps]), np.array([a["bbox"] for a in g])), set()
        for k in np.argsort([-p[4] for p in ps]):
            free = [j for j in range(len(g)) if j not in used]
            if not free:
                break
            j = max(free, key=lambda j: iou[k, j])
            if iou[k, j] >= IOU:
                used.add(j)
                if g[j]["label"] in CLASSES:
                    hits[v, g[j]["attrs"]["track"], g[j]["label"]].append((int(f), ps[k]))
    want, rows = defaultdict(list), []
    for (v, t, lab), xs in hits.items():
        xs.sort(key=lambda x: x[0])
        for i in np.unique(np.linspace(0, len(xs) - 1, min(per, len(xs))).astype(int)):
            want[v, xs[i][0]].append((t, lab, xs[i][1]))
    for v in sorted({v for v, _ in want}):
        cap, f, last = cv2.VideoCapture(str(T2 / "videos" / f"{v}.mp4")), 0, max(f for a, f in want if a == v)
        while f <= last and cap.grab():
            if (v, f) in want:
                img = cap.retrieve()[1]
                for t, lab, p in want[v, f]:
                    name = f"{v}_{t}_{f}.jpg"
                    cv2.imwrite(str(OUT / name), crop(img, p, 0.1), [cv2.IMWRITE_JPEG_QUALITY, 95])
                    rows.append({"file": name, "video": v, "track": t, "label": lab, "h": round(p[3] - p[1]), "score": p[4]})
            f += 1
        cap.release()
    pd.DataFrame(rows).to_csv(OUT / "meta.csv", index=False)
    print(len(rows), "crops,", len(hits), "tracks")


_C: dict = {}


def json_cache(run: Path, v: str) -> dict:
    if v not in _C:
        _C[v] = json.loads((run / f"{v}.json").read_text())
    return _C[v]


if __name__ == "__main__":
    main()
