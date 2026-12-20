"""Run a candidate over the Tier 2 videos with tracking + smoothing; save per-frame outputs.

  uv run python scripts/run_tier2.py --model 2s:siglip2
  uv run python scripts/run_tier2.py --model owlv2 --videos uid_vid_00067
Frames processed: every `stride` frames (~10 FPS) plus every annotated key frame.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
from tqdm import tqdm

from pure_eye.video.tracking import GenderTracker

T2 = Path("data/tier2")


def build(name: str, det_size: str):
    if name.startswith("2s:"):
        from pure_eye.models.classifiers import TwoStage
        from pure_eye.models.detectors import FaceDetector, PersonDetector

        clf = name[3:]
        if det_size.startswith(("dfine-n", "dfine-s")):
            from pure_eye.models.dfine import DFinePerson

            name, _, sz = det_size.partition("@")
            det = DFinePerson(name, size=int(sz or 640))
        else:
            det = PersonDetector(det_size)
        return TwoStage(clf, None, None, det.name, person_det=det, face_det=FaceDetector() if clf == "fairface" else None)
    if name == "owlv2":
        from pure_eye.models.onestage import OWLv2

        return OWLv2()
    if name.startswith("yolov8") and name.endswith("-oiv7"):
        from pure_eye.models.onestage import UltralyticsOIV7

        return UltralyticsOIV7(name[len("yolov8")])
    raise SystemExit(f"unknown model {name}")


def run_video(model, vid: str, target_fps: float = 5.0, refresh: int = 0) -> dict:
    """Run the model on every processed frame and store raw people
    [x1, y1, x2, y2, person_score, P(woman) or None]. Tracking and smoothing happen later,
    at scoring time (pure_eye.metrics.video.retrack), so tracker settings can be tuned
    without re-running the model (D-016)."""
    meta = json.loads((T2 / vid / "tracks.json").read_text())
    fps = meta["fps"]
    stride = max(1, int(round(fps / target_fps)))
    keys = set(meta["keyframes"])
    last = max(keys)
    people_by_frame: dict[str, list] = {}
    cap = cv2.VideoCapture(str(T2 / "videos" / f"{vid}.mp4"))
    f, times = 0, []
    while f <= last:
        ok, frame = cap.read()
        if not ok:
            break
        if f % stride == 0 or f in keys:
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            t = time.perf_counter()
            people = model.people(img)
            times.append(time.perf_counter() - t)
            people_by_frame[str(f)] = [[round(float(v), 1) for v in p[:4]] + [round(float(p[4]), 4), None if p[5] is None else round(float(p[5]), 4)]
                                       for p in people]
        f += 1
    cap.release()
    return {"video": vid, "fps": fps, "stride": stride, "people": people_by_frame,
            "mean_ms": 1000 * sum(times) / max(1, len(times))}


def _raw(p):
    s, pw = p[4], p[5]
    if pw is None:
        return ["person", s]
    return ["woman", s * pw] if pw >= 0.5 else ["man", s * (1 - pw)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--det-size", default="medium")
    ap.add_argument("--videos", nargs="*")
    ap.add_argument("--refresh", type=int, default=0, help="classify each track every N processed frames (0 = every frame)")
    ap.add_argument("--fps", type=float, default=5.0, help="processing rate; 5 = the annotation key-frame rate (D-013)")
    a = ap.parse_args()
    vids = a.videos or [v.replace(".mp4", "") for v in json.loads((T2 / "selected.json").read_text())]
    model = build(a.model, a.det_size)
    out_dir = Path(f"runs/tier2_people_{a.fps:g}fps") / model.info.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "info.json").write_text(json.dumps(model.info.__dict__))
    for v in tqdm(vids, desc=model.info.name):
        p = out_dir / f"{v}.json"
        if p.exists():
            continue
        p.write_text(json.dumps(run_video(model, v, target_fps=a.fps)))
    print(f"saved {out_dir}")


if __name__ == "__main__":
    main()
