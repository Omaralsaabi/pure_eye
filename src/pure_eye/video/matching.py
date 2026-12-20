"""Linking people across frames by position (docs/DECISIONS.md D-022).

Two rounds, as in ByteTrack: confident detections claim tracks first, weak ones take what is
left. Unlike ByteTrack, every detection gets a track id, so tracking can never remove a person
from the output: a track only pools evidence about gender. Matching on appearance as well was
tried and dropped; on the dev videos it was no better than position alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment


def _inter(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    h = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    return np.clip(w, 0, None) * np.clip(h, 0, None)


def _area(a: np.ndarray) -> np.ndarray:
    return np.maximum((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]), 1e-9)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    i = _inter(a, b)
    return i / np.maximum(_area(a)[:, None] + _area(b)[None] - i, 1e-9)


def covered(boxes: np.ndarray) -> np.ndarray:
    """Largest share of each box hidden by one person standing in front (their feet are lower)."""
    if len(boxes) < 2:
        return np.zeros(len(boxes))
    share = _inter(boxes, boxes) / _area(boxes)[:, None]
    share[boxes[None, :, 3] <= boxes[:, None, 3]] = 0
    np.fill_diagonal(share, 0)
    return share.max(1)


def dedupe(boxes: np.ndarray, scores: np.ndarray, iou: float) -> np.ndarray:
    """Indices to keep, in input order, after removing near-identical boxes (NMS)."""
    m, keep = iou_matrix(boxes, boxes), []
    for i in np.argsort(-scores, kind="stable"):
        if all(m[i, j] < iou for j in keep):
            keep.append(int(i))
    return np.array(sorted(keep), int)


@dataclass
class _Track:
    tid: int
    box: np.ndarray
    t: float
    vel: np.ndarray = field(default_factory=lambda: np.zeros(4))

    def predict(self, t: float, max_dt: float = 0.6) -> np.ndarray:
        return self.box + self.vel * min(t - self.t, max_dt)

    def update(self, box: np.ndarray, t: float) -> None:
        v = (box - self.box) / max(t - self.t, 1e-3)
        v[2:] = v[:2] = (v[:2] + v[2:]) / 2  # centre motion only; box size changes are noisy
        self.vel = 0.5 * self.vel + 0.5 * v
        self.box, self.t = box, t


class PositionTracker:
    """assign(boxes, scores, t_seconds) -> a track id for every detection."""

    def __init__(self, high: float = 0.4, iou_high: float = 0.5, iou_low: float = 0.45,
                 gate: float = 0.7, buffer_s: float = 1.0):
        self.high, self.iou_high, self.iou_low, self.gate, self.buffer_s = high, iou_high, iou_low, gate, buffer_s
        self.tracks: list[_Track] = []
        self._next = 0

    def _affinity(self, tr: list[_Track], boxes: np.ndarray, t: float) -> np.ndarray:
        pb = np.stack([k.predict(t) for k in tr])
        a = iou_matrix(pb, boxes)
        h = np.maximum(pb[:, 3] - pb[:, 1], 1.0)[:, None]
        cx = np.abs((pb[:, None, 0] + pb[:, None, 2]) - (boxes[None, :, 0] + boxes[None, :, 2])) / 2 / h
        cy = np.abs((pb[:, None, 1] + pb[:, None, 3]) - (boxes[None, :, 1] + boxes[None, :, 3])) / 2 / h
        size = np.abs(np.log(np.maximum(boxes[None, :, 3] - boxes[None, :, 1], 1) / h))
        a[(np.hypot(cx, cy) >= self.gate) | (size >= 0.5)] = -1e3  # moved too far or changed size too much
        return a

    def assign(self, boxes: np.ndarray, scores: np.ndarray, t: float) -> np.ndarray:
        ids = np.full(len(boxes), -1, int)
        self.tracks = [k for k in self.tracks if t - k.t <= self.buffer_s]
        if len(boxes) == 0:
            return ids
        free = list(range(len(self.tracks)))
        for sel, need in ((np.where(scores >= self.high)[0], self.iou_high), (np.where(scores < self.high)[0], self.iou_low)):
            if not len(sel) or not free:
                continue
            a = self._affinity([self.tracks[i] for i in free], boxes[sel], t)
            used = set()
            for i, j in zip(*linear_sum_assignment(-a)):
                if a[i, j] >= need:
                    k = self.tracks[free[i]]
                    k.update(boxes[sel[j]], t)
                    ids[sel[j]] = k.tid
                    used.add(free[i])
            free = [i for i in free if i not in used]
        for d in np.where(ids < 0)[0]:
            self.tracks.append(_Track(self._next, boxes[d], t))
            ids[d] = self._next
            self._next += 1
        return ids
