"""Cache gender-backbone features for every stored person box in a Tier 2 run (D-022).

  uv run python scripts/cache_video_features.py runs/tier2_people_5fps/<model> --clf tinyclip39m_mlp --split dev
Writes runs/video_features/<model>__<clf>/<video>.npz: frame, det (index in people[frame]), feat (float16).
With these, trackers and heads can be tried in seconds without the GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from pure_eye.metrics.video import T2, split_videos
from pure_eye.models.classifiers import DEVICE, PureEyeGenderClf, crop

sys.path.insert(0, str(Path(__file__).parent))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--clf", default="tinyclip39m_mlp")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--bs", type=int, default=64)
    a = ap.parse_args()
    clf = PureEyeGenderClf(f"models/pure_eye/{a.clf}/best.pt")
    net = torch.nn.Sequential(clf.model.pre, clf.model.backbone).half()
    out = Path("runs/video_features") / f"{a.run.name}__{a.clf}"
    out.mkdir(parents=True, exist_ok=True)
    for v in split_videos(a.split):
        dst = out / f"{v}.npz"
        if dst.exists():
            continue
        t0 = time.time()
        people = json.loads((a.run / f"{v}.json").read_text())["people"]
        cap, f, last = cv2.VideoCapture(str(T2 / "videos" / f"{v}.mp4")), 0, max(map(int, people))
        xs, fr, dt, feats = [], [], [], []

        def flush():
            if xs:
                with torch.no_grad():
                    feats.append(net(torch.stack(xs).to(DEVICE).half()).float().cpu().numpy().astype(np.float16))
                xs.clear()

        while f <= last:
            ok = cap.grab()
            if not ok:
                break
            ps = people.get(str(f))
            if ps:
                img = cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2RGB)
                for i, p in enumerate(ps):
                    xs.append(clf.to_tensor(clf.letterbox(Image.fromarray(crop(img, p, 0.1)), clf.size)))
                    fr.append(f)
                    dt.append(i)
                    if len(xs) == a.bs:
                        flush()
            f += 1
        flush()
        cap.release()
        np.savez(dst, frame=np.array(fr, np.int32), det=np.array(dt, np.int16), feat=np.concatenate(feats))
        print(f"{v}: {len(fr)} crops, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
