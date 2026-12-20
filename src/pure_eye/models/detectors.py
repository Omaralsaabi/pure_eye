"""Person and face detectors shared by the two-stage baselines.

- Person: RF-DETR (Apache-2.0, COCO-pretrained), class `person`.
- Face: YuNet (OpenCV Zoo, MIT), run on the full image.
Results are cached per dataset so every classifier sees identical boxes.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import requests

MODELS = Path("models")
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"


class PersonDetector:
    def __init__(self, size: str = "medium", threshold: float = 0.15, max_det: int = 60):
        import rfdetr

        cls = {"nano": rfdetr.RFDETRNano, "small": rfdetr.RFDETRSmall, "medium": rfdetr.RFDETRMedium}[size]
        self.model = cls()
        self.threshold = threshold
        self.max_det = max_det
        self.name = f"rfdetr-{size}"

    def __call__(self, img: np.ndarray) -> list[list[float]]:
        from PIL import Image

        d = self.model.predict(Image.fromarray(img), threshold=self.threshold)
        keep = d.class_id == 1  # COCO person
        boxes, scores = d.xyxy[keep], d.confidence[keep]
        order = np.argsort(-scores)[: self.max_det]
        return [[*map(float, boxes[i]), float(scores[i])] for i in order]


class FaceDetector:
    """YuNet. Returns [x1, y1, x2, y2, score, 10 landmark coords]."""

    def __init__(self, score: float = 0.5, max_side: int = 1280):
        path = MODELS / "yunet" / "face_detection_yunet_2023mar.onnx"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(requests.get(YUNET_URL, timeout=60).content)
        self.det = cv2.FaceDetectorYN.create(str(path), "", (320, 320), score, 0.3, 5000)
        self.max_side = max_side
        self.name = "yunet"

    def __call__(self, img: np.ndarray) -> list[list[float]]:
        h, w = img.shape[:2]
        s = min(1.0, self.max_side / max(h, w))
        im = cv2.resize(img, (int(w * s), int(h * s))) if s < 1 else img
        bgr = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
        self.det.setInputSize((bgr.shape[1], bgr.shape[0]))
        _, faces = self.det.detect(bgr)
        out = []
        if faces is not None:
            for f in faces:
                x, y, fw, fh = f[:4] / s
                lm = (f[4:14] / s).tolist()
                out.append([float(x), float(y), float(x + fw), float(y + fh), float(f[14]), *lm])
        return out


def cached(name: str, split_root: Path, fn, images: list[dict], root: Path) -> dict:
    """Run fn over every image once and cache the result as runs/cache/<name>__<set>.json."""
    import os

    cache = Path("runs/cache") / f"{name}__{split_root.name}.json"
    if cache.exists() and os.environ.get("PE_RECACHE") != name:
        return json.loads(cache.read_text())
    cache.parent.mkdir(parents=True, exist_ok=True)
    out = {}
    from tqdm import tqdm

    for im in tqdm(images, desc=name):
        img = cv2.cvtColor(cv2.imread(str(root / im["file"])), cv2.COLOR_BGR2RGB)
        out[im["id"]] = fn(img)
    cache.write_text(json.dumps(out))
    return out


def assign_faces(persons: list[list[float]], faces: list[list[float]]) -> list[list[float] | None]:
    """Give each person at most one face: the face must sit mostly inside the person box,
    in its upper 60%. Highest-scoring persons choose first."""
    res: list[list[float] | None] = [None] * len(persons)
    used = set()
    for pi in sorted(range(len(persons)), key=lambda i: -persons[i][4]):
        px1, py1, px2, py2 = persons[pi][:4]
        best, best_s = None, 0.0
        for fi, f in enumerate(faces):
            if fi in used:
                continue
            fx1, fy1, fx2, fy2 = f[:4]
            ix = max(0, min(px2, fx2) - max(px1, fx1))
            iy = max(0, min(py2, fy2) - max(py1, fy1))
            fa = max((fx2 - fx1) * (fy2 - fy1), 1e-9)
            inside = ix * iy / fa
            cy = (fy1 + fy2) / 2
            if inside < 0.7 or cy > py1 + 0.6 * (py2 - py1):
                continue
            # prefer faces that are large relative to the person and centred horizontally
            rel = (fx2 - fx1) / max(px2 - px1, 1e-9)
            cx_off = abs((fx1 + fx2) / 2 - (px1 + px2) / 2) / max(px2 - px1, 1e-9)
            s = inside * f[4] * (1 - cx_off) * min(rel * 4, 1)
            if s > best_s:
                best, best_s = fi, s
        if best is not None:
            used.add(best)
            res[pi] = faces[best]
    return res
