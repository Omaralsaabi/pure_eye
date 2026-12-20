"""Model interface used by every benchmark candidate."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pure_eye.data.format import Det


@dataclass
class ModelInfo:
    name: str
    approach: str  # "face", "body", "face+body", "one-stage", "zero-shot"
    license: str  # license of the weights actually used
    shippable: bool  # usable under our Apache-2.0 release (D-001)
    notes: str = ""
    params_m: float | None = None
    extra: dict = field(default_factory=dict)


class Model:
    info: ModelInfo

    def predict(self, img: np.ndarray, image_id: str | None = None) -> list[Det]:
        """img: HxWx3 uint8 RGB. Returns detections in pixel xyxy."""
        raise NotImplementedError

    def people(self, img: np.ndarray, image_id: str | None = None) -> list[tuple]:
        """[(x1, y1, x2, y2, person_score, p_woman or None)] for trackers.
        Default for one-stage models: the label's confidence becomes a soft P(woman)."""
        out = []
        for d in self.predict(img, image_id):
            if d.label == "woman":
                pw = 0.5 + 0.5 * d.score
            elif d.label == "man":
                pw = 0.5 - 0.5 * d.score
            else:
                pw = None
            out.append((d.x1, d.y1, d.x2, d.y2, d.score, pw))
        return out


def nms_merge(dets: list[Det], iou: float = 0.6) -> list[Det]:
    """Class-agnostic NMS for person boxes that may carry different gender labels."""
    if not dets:
        return []
    dets = sorted(dets, key=lambda d: -d.score)
    b = np.array([[d.x1, d.y1, d.x2, d.y2] for d in dets])
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    keep, removed = [], np.zeros(len(dets), bool)
    for i in range(len(dets)):
        if removed[i]:
            continue
        keep.append(dets[i])
        xx1 = np.maximum(b[i, 0], b[:, 0])
        yy1 = np.maximum(b[i, 1], b[:, 1])
        xx2 = np.minimum(b[i, 2], b[:, 2])
        yy2 = np.minimum(b[i, 3], b[:, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        o = inter / np.maximum(area[i] + area - inter, 1e-9)
        removed |= o >= iou
    return keep
