"""Demo: blur every woman (or every man) in a video file with the Quality pipeline.

  uv run python scripts/blur_video.py data/demo_video/clip.webm
Writes to runs/demo_blur/<clip>/:
  people.json   raw model output per frame (re-used if it exists, so rendering can be repeated)
  blurred.mp4   the result, with the original sound
  compare.mp4   original on top, result below
  boxes.mp4     what the model decided: label, score and track number on every person shown

The video is pre-recorded, so labels use the whole track (offline, D-008/D-022). The score
thresholds are the ones tuned on the Tier 2 dev videos, not on the clip being blurred.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from pure_eye.video.tracking import GenderTracker

COLORS = {"woman": (180, 60, 230), "man": (230, 150, 40)}  # BGR


def frames(path: Path):
    cap = cv2.VideoCapture(str(path))
    while True:
        ok, img = cap.read()
        if not ok:
            break
        yield img
    cap.release()


def detect(video: Path, detector: str, classifier: str, limit: int | None) -> dict:
    from pure_eye.models.classifiers import TwoStage
    from pure_eye.models.dfine import DFinePerson

    name, _, size = detector.partition("@")
    det = DFinePerson(name, size=int(size or 640))
    model = TwoStage(f"pe={classifier}", None, None, det.name, person_det=det)
    people, start = [], time.perf_counter()
    for f, img in enumerate(frames(video)):
        if limit and f >= limit:
            break
        people.append([[round(float(v), 4) for v in p] for p in model.people(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))])
        if f % 100 == 99:
            print(f"{f + 1} frames, {(time.perf_counter() - start) / (f + 1):.2f} s/frame", flush=True)
    return {"model": model.info.name, "seconds": time.perf_counter() - start, "people": people}


def blur(img: np.ndarray, boxes: list, pad: float = 0.12, cells: int = 7) -> np.ndarray:
    """Blur each box so that only about `cells` blobs of colour are left across its width.
    Smallest first, each on top of the last, so a box inside a bigger one is not drawn back sharper."""
    out, (H, W) = img.copy(), img.shape[:2]
    for x1, y1, x2, y2 in sorted(boxes, key=lambda b: b[2] - b[0]):
        p = pad * (x2 - x1)
        x1, y1, x2, y2 = round(x1 - p), round(y1 - p), round(x2 + p), round(y2 + p)
        w, h = x2 - x1, y2 - y1
        if w < 6 or h < 6:
            continue
        # Rounded corners and an edge that fades out inside the padding. The shape is made before
        # cutting it at the picture's border, so people who are partly out of view are covered up to it.
        e = max(1, round(0.5 * p))
        r = max(1, min(round(0.18 * w), (w - 2 * e) // 2, (h - 2 * e) // 2))
        mask = np.zeros((h, w), np.float32)
        cv2.rectangle(mask, (e + r, e), (w - e - r, h - e), 1, -1)
        cv2.rectangle(mask, (e, e + r), (w - e, h - e - r), 1, -1)
        for cx, cy in ((e + r, e + r), (w - e - r, e + r), (e + r, h - e - r), (w - e - r, h - e - r)):
            cv2.circle(mask, (cx, cy), r, 1, -1)
        mask = cv2.blur(mask, (2 * e + 1, 2 * e + 1), borderType=cv2.BORDER_CONSTANT)
        a, b, c, d = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if c - a < 2 or d - b < 2:
            continue
        mask = mask[b - y1 : d - y1, a - x1 : c - x1, None]
        roi = out[b:d, a:c]
        size = (max(2, round(cells * (c - a) / w)), max(2, round(cells * (d - b) / w)))
        soft = cv2.resize(cv2.resize(roi, size, interpolation=cv2.INTER_AREA), (c - a, d - b), interpolation=cv2.INTER_LINEAR)
        out[b:d, a:c] = (mask * soft + (1 - mask) * roi).astype(np.uint8)
    return out


def draw(img: np.ndarray, people: list) -> np.ndarray:
    out = img.copy()
    for x1, y1, x2, y2, label, score, tid in people:
        p, q = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(out, p, q, COLORS[label], 2)
        cv2.putText(out, f"{label[0].upper()}{tid} {score:.2f}", (p[0], max(12, p[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[label], 1, cv2.LINE_AA)
    return out


class Writer:
    def __init__(self, path: Path, w: int, h: int, fps: float, sound_from: Path):
        self.p = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-",
             "-i", str(sound_from), "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-crf", "23", "-preset", "fast",
             "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)

    def add(self, img: np.ndarray) -> None:
        self.p.stdin.write(img.tobytes())

    def close(self) -> None:
        self.p.stdin.close()
        if self.p.wait():
            raise SystemExit("ffmpeg failed")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--target", default="woman", choices=["woman", "man"])
    ap.add_argument("--detector", default="dfine-s@800")
    ap.add_argument("--classifier", default="tinyclip39m_ft4")
    ap.add_argument("--limit", type=int, help="only the first N frames")
    a = ap.parse_args()
    out = Path("runs/demo_blur") / (a.video.stem + (f"_{a.limit}" if a.limit else ""))
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "people.json"
    if not cache.exists():
        cache.write_text(json.dumps(detect(a.video, a.detector, a.classifier, a.limit)))
    run = json.loads(cache.read_text())
    thr = json.loads(Path(f"results/tier2/{run['model']}.json").read_text())["dev"]["frame"]["offline"]["thr"]

    cap = cv2.VideoCapture(str(a.video))
    fps, w, h = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    tracker = GenderTracker(fps)
    for f, people in enumerate(run["people"]):
        tracker.update(f, [tuple(p) for p in people])
    shown = {f: [(*r[:4], r[10], r[11], r[6]) for r in rows if r[11] >= thr[r[10]]] for f, rows in tracker.offline().items()}

    blurred = Writer(out / "blurred.mp4", w, h, fps, a.video)
    compare = Writer(out / "compare.mp4", w // 2 * 2, h // 2 * 2, fps, a.video)
    boxes = Writer(out / "boxes.mp4", w, h, fps, a.video)
    for f, img in enumerate(frames(a.video)):
        if f not in shown:
            break
        res = blur(img, [p[:4] for p in shown[f] if p[4] == a.target])
        blurred.add(res)
        half = [cv2.resize(x, (w // 2, h // 2), interpolation=cv2.INTER_AREA) for x in (img, res)]
        strip = np.zeros((h // 2 * 2, w // 2 * 2, 3), np.uint8)
        x0 = (strip.shape[1] - w // 2) // 2
        strip[: h // 2, x0 : x0 + w // 2], strip[h // 2 :, x0 : x0 + w // 2] = half
        compare.add(strip)
        boxes.add(draw(img, shown[f]))
    for x in (blurred, compare, boxes):
        x.close()
    n = len(run["people"])
    count = {c: sum(p[4] == c for ps in shown.values() for p in ps) for c in COLORS}
    print(f"{run['model']}: {n} frames, {run['seconds'] / n:.2f} s/frame for the model, "
          f"{sum(map(len, run['people'])) / n:.1f} candidates per frame, shown per frame: "
          + ", ".join(f"{c} {k / n:.1f}" for c, k in count.items()) + f" -> {out}")


if __name__ == "__main__":
    main()
