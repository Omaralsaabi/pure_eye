"""Person boxes only, for trying detector settings on the Tier 2 *dev* videos (D-022).

  uv run python scripts/detect_people_video.py dfine-s@960 --split dev
Writes runs/video_people/<detector>/<video>.json in the run_tier2.py format with P(woman) = None.
Add gender afterwards with scripts/cache_video_features.py runs/video_people/<detector>.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from pure_eye.metrics.video import T2, split_videos
from pure_eye.models.dfine import DFinePerson


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("detector", help="dfine-n, dfine-s, optionally @size")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--fps", type=float, default=5.0)
    a = ap.parse_args()
    name, _, size = a.detector.partition("@")
    det = DFinePerson(name, size=int(size or 640), max_det=150)  # 60 cut people out of the most crowded video
    out = Path("runs/video_people") / det.name
    out.mkdir(parents=True, exist_ok=True)
    for v in split_videos(a.split):
        dst = out / f"{v}.json"
        if dst.exists():
            continue
        meta = json.loads((T2 / v / "tracks.json").read_text())
        stride, keys = max(1, int(round(meta["fps"] / a.fps))), set(meta["keyframes"])
        cap, f, last, people, times = cv2.VideoCapture(str(T2 / "videos" / f"{v}.mp4")), 0, max(keys), {}, []
        while f <= last and cap.grab():
            if f % stride == 0 or f in keys:
                img = cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2RGB)
                t = time.perf_counter()
                ps = det(img)
                times.append(time.perf_counter() - t)
                people[str(f)] = [[round(x, 1) for x in p[:4]] + [round(p[4], 4), None] for p in ps]
            f += 1
        cap.release()
        dst.write_text(json.dumps({"video": v, "fps": meta["fps"], "stride": stride, "people": people,
                                   "mean_ms": 1000 * sum(times) / max(1, len(times))}))
        print(f"{v}: {len(people)} frames, {1000 * sum(times) / max(1, len(times)):.0f} ms/frame", flush=True)


if __name__ == "__main__":
    main()
