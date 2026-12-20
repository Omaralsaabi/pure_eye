"""pure_eye data formats.

Ground truth (gt.json):
    {"name", "classes": ["man", "woman"],
     "images": [{"id", "file", "width", "height", ...}],
     "annotations": [{"image_id", "bbox": [x1, y1, x2, y2] (pixels),
                      "label": "man" | "woman" | "ignore", "attrs": {...}}]}

Predictions (preds.json):
    {"model", "dataset", "images": {image_id: [[x1, y1, x2, y2, label, score], ...]},
     "timing": {...}}
    label is "man", "woman" or "person" (person = detected, gender unsure).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

LABELS = ("man", "woman", "person")


@dataclass
class Det:
    x1: float
    y1: float
    x2: float
    y2: float
    label: str
    score: float

    def row(self) -> list:
        return [round(self.x1, 2), round(self.y1, 2), round(self.x2, 2), round(self.y2, 2), self.label, round(float(self.score), 5)]


def load_gt(path: str | Path) -> dict:
    gt = json.loads(Path(path).read_text())
    gt["_root"] = str(Path(path).parent)
    return gt


def load_preds(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())
