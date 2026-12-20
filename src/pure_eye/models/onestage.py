"""One-stage baselines that output gendered person boxes directly."""

from __future__ import annotations

import numpy as np
import torch

from pure_eye.data.format import Det
from pure_eye.models.base import Model, ModelInfo, nms_merge

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def merge_gendered(dets: list[Det], iou: float = 0.6) -> list[Det]:
    """Cluster overlapping person boxes. If any box in a cluster is gendered, the cluster
    takes the best gendered label and score; otherwise it stays `person`."""
    if not dets:
        return []
    dets = sorted(dets, key=lambda d: -d.score)
    b = np.array([[d.x1, d.y1, d.x2, d.y2] for d in dets])
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    taken = np.zeros(len(dets), bool)
    out = []
    for i in range(len(dets)):
        if taken[i]:
            continue
        xx1 = np.maximum(b[i, 0], b[:, 0]); yy1 = np.maximum(b[i, 1], b[:, 1])
        xx2 = np.minimum(b[i, 2], b[:, 2]); yy2 = np.minimum(b[i, 3], b[:, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        o = inter / np.maximum(area[i] + area - inter, 1e-9)
        members = np.where((o >= iou) & ~taken)[0]
        taken[members] = True
        g = [dets[j] for j in members if dets[j].label in ("man", "woman")]
        best = max(g, key=lambda d: d.score) if g else dets[i]
        out.append(Det(dets[i].x1, dets[i].y1, dets[i].x2, dets[i].y2, best.label, best.score))
    return out


class UltralyticsOIV7(Model):
    """Ultralytics YOLOv8 trained on Open Images V7 (600 classes). AGPL-3.0: reference only.
    Note: trained on Open Images train, so Tier 1 (Open Images test) is in-distribution for it."""

    OI = {"Man": "man", "Boy": "man", "Woman": "woman", "Girl": "woman", "Person": "person"}

    def __init__(self, size: str = "m", conf: float = 0.03):
        from pathlib import Path

        from ultralytics import YOLO
        from ultralytics.utils.downloads import attempt_download_asset

        path = Path(f"models/ultralytics/yolov8{size}-oiv7.pt")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model = YOLO(attempt_download_asset(str(path)))
        names = self.model.names
        self.ids = {i: self.OI[n] for i, n in names.items() if n in self.OI}
        self.conf = conf
        self.info = ModelInfo(f"yolov8{size}-oiv7", "one-stage", "AGPL-3.0", False, "in-distribution on Tier 1")

    def predict(self, img, image_id=None):
        r = self.model.predict(img[:, :, ::-1], conf=self.conf, classes=list(self.ids), max_det=200, verbose=False, device=DEVICE)[0]
        dets = [
            Det(*map(float, xyxy), self.ids[int(c)], float(s))
            for xyxy, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())
        ]
        return merge_gendered(dets)


class OWLv2(Model):
    """Open-vocabulary detector (Apache-2.0) prompted with 'man' / 'woman'. Zero-shot."""

    def __init__(self, ckpt: str = "google/owlv2-base-patch16-ensemble", thr: float = 0.03):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.proc = Owlv2Processor.from_pretrained(ckpt)
        self.model = Owlv2ForObjectDetection.from_pretrained(ckpt).to(DEVICE).eval()
        self.queries = [["a photo of a man", "a photo of a woman"]]
        self.thr = thr
        self.info = ModelInfo("owlv2-base", "zero-shot one-stage", "Apache-2.0", True, params_m=155)

    @torch.no_grad()
    def predict(self, img, image_id=None):
        h, w = img.shape[:2]
        x = self.proc(text=self.queries, images=img, return_tensors="pt").to(DEVICE)
        out = self.model(**x)
        s = max(h, w)  # OWLv2 pads to a square
        pp = getattr(self.proc, "post_process_object_detection", None) or self.proc.post_process_grounded_object_detection
        res = pp(out, threshold=self.thr, target_sizes=torch.tensor([[s, s]]))[0]
        labs = ["man", "woman"]
        dets = [
            Det(*map(float, b), labs[int(l)], float(sc))
            for b, l, sc in zip(res["boxes"].cpu().numpy(), res["labels"].cpu().numpy(), res["scores"].cpu().numpy())
        ]
        dets = [Det(max(0, d.x1), max(0, d.y1), min(w, d.x2), min(h, d.y2), d.label, d.score) for d in dets]
        return nms_merge(dets, 0.5)
