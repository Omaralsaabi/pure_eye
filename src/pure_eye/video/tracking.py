"""Tracking + temporal gender smoothing (docs/DECISIONS.md D-008, reworked in D-022).

Per frame the model gives people as (box, person_score, P(woman) or None). `PositionTracker`
links them into tracks using boxes and the *person* score only, so the gender model can't
break tracks. Each track accumulates evidence as a weighted mean of log-odds of P(woman):

    online  : at frame t, only frames <= t count (live viewer)
    offline : every frame of the track counts (pre-processed video)

A frame weighs more when the person is clearly detected, not hidden behind someone, and large.
Output label = sign of the mean log-odds; output score = person score x confidence. Offline,
the person score is also blended with the track's mean, and short gaps in a track are filled.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from pure_eye.video.matching import PositionTracker, covered, dedupe, iou_matrix


def _logit(p: float) -> float:
    p = min(max(p, 0.02), 0.98)
    return math.log(p / (1 - p))


def _label(lbar: float | None, s: float) -> tuple[str, float]:
    if lbar is None:
        return "person", s
    p = 1 / (1 + math.exp(-lbar))
    return ("woman", s * p) if p >= 0.5 else ("man", s * (1 - p))


class _Evidence:
    __slots__ = ("wl", "w", "s", "n")

    def __init__(self):
        self.wl = self.w = self.s = 0.0  # sum of weight*logit, of weight, of person score
        self.n = 0

    @property
    def mean(self) -> float | None:
        return self.wl / self.w if self.w > 0 else None


class GenderTracker:
    """fps: the rate `frame_idx` counts at (for a video file, its own frame rate, even if only
    some frames are processed). Defaults were chosen on the Tier 2 dev videos (D-022)."""

    def __init__(self, fps: float, refresh: int = 0, min_score: float = 0.0, dup_iou: float = 0.9,
                 blend: float = 0.3, fill_s: float = 1.0, **matching):
        """refresh > 0 emulates the speed mode (D-009): gender evidence from a track is used only
        when it is new or was last used >= `refresh` processed frames ago. min_score drops weaker
        people before anything else. `matching` goes to PositionTracker."""
        self.fps, self.refresh, self.min_score, self.dup_iou = fps, refresh, min_score, dup_iou
        self.blend, self.fill_s = blend, fill_s
        self.matcher = PositionTracker(**matching)
        self.ev: dict[int, _Evidence] = defaultdict(_Evidence)
        self.history: list[tuple[int, list]] = []  # (frame, rows)
        self._last_used: dict[int, int] = {}
        self.classifier_calls = self.frames = 0

    def _track(self, frame_idx: int, people: list) -> tuple[list, np.ndarray, np.ndarray]:
        """Clean up and link one frame: (people kept, their track ids, their evidence weights)."""
        people = [p for p in people if p[4] >= self.min_score]
        self.frames += 1
        if not people:
            self.matcher.assign(np.zeros((0, 4)), np.zeros(0), frame_idx / self.fps)
            return [], np.zeros(0, int), np.zeros(0)
        a = np.array([p[:5] for p in people], float)
        keep = dedupe(a[:, :4], a[:, 4], self.dup_iou)
        a, people = a[keep], [people[i] for i in keep]
        ids = self.matcher.assign(a[:, :4], a[:, 4], frame_idx / self.fps)
        height = np.clip((a[:, 3] - a[:, 1]) / 100, 0.1, 3) ** 0.5
        for t, s in zip(ids, a[:, 4]):
            self.ev[int(t)].s += float(s)
            self.ev[int(t)].n += 1
        return people, ids, a[:, 4] * np.clip(1 - covered(a[:, :4]), 0.05, None) * height

    def _due(self, tid: int) -> bool:
        return self.refresh <= 0 or self.frames - self._last_used.get(tid, -10**9) >= self.refresh

    def _add(self, tid: int, pw: float | None, w: float) -> None:
        self._last_used[tid] = self.frames
        self.classifier_calls += 1
        if pw is not None:
            self.ev[tid].wl += w * _logit(pw)
            self.ev[tid].w += w

    def _rows(self, frame_idx: int, people: list, ids: np.ndarray, pws: list) -> list[list]:
        rows = []
        for p, t, pw in zip(people, ids, pws):
            s = float(p[4])
            rows.append([*map(float, p[:4]), *_label(None if pw is None else _logit(pw), s), int(t),
                         *_label(self.ev[int(t)].mean, s), s])
        self.history.append((frame_idx, rows))
        return rows

    def update(self, frame_idx: int, people: list[tuple]) -> list[list]:
        """people: (x1, y1, x2, y2, person_score, P(woman) or None).
        Returns rows [x1, y1, x2, y2, raw_label, raw_score, tid, online_label, online_score, person_score]."""
        people, ids, ws = self._track(frame_idx, people)
        pws = []
        for p, t, w in zip(people, ids, ws):
            pw = p[5] if self._due(int(t)) else None  # None = the classifier is not run here
            if pw is not None:
                self._add(int(t), float(pw), float(w))
            pws.append(pw)
        return self._rows(frame_idx, people, ids, pws)

    def update_refresh(self, frame_idx: int, img, persons: list[list[float]], classify, every: int) -> list[list]:
        """Speed mode (D-009): track first, then run the gender classifier only on tracks that are
        new or were last classified >= `every` processed frames ago. classify(img, boxes) -> [P(woman)|None]."""
        self.refresh = every
        people, ids, ws = self._track(frame_idx, persons)
        pws: list = [None] * len(people)
        due = [i for i, t in enumerate(ids) if self._due(int(t))]
        if due:
            for i, pw in zip(due, classify(img, [list(people[i][:5]) for i in due])):
                self._add(int(ids[i]), pw, float(ws[i]))
                pws[i] = pw
        return self._rows(frame_idx, people, ids, pws)

    def offline(self) -> dict[int, list[list]]:
        """Re-label every frame with whole-track evidence. Returns {frame: rows + [off_label, off_score]}.
        People added to fill a gap have online_label None and online_score -1: a live viewer never saw them."""
        out, path = {}, defaultdict(list)
        for f, rows in self.history:
            out[f] = []
            for r in rows:
                e = self.ev[r[6]]
                s = (1 - self.blend) * r[9] + self.blend * e.s / e.n
                out[f].append(r + list(_label(e.mean, s)))
                path[r[6]].append((f, r))
        frames = np.array([f for f, _ in self.history])
        for tid, p in path.items():
            for (f0, r0), (f1, r1) in zip(p, p[1:]):
                if (f1 - f0) / self.fps > self.fill_s:
                    continue
                for f in frames[(frames > f0) & (frames < f1)]:
                    z = (f - f0) / (f1 - f0)
                    box = [(1 - z) * a + z * b for a, b in zip(r0[:4], r1[:4])]
                    seen = np.array([r[:4] for r in out[int(f)] if r[8] >= 0]).reshape(-1, 4)
                    if len(seen) and iou_matrix(np.array([box]), seen).max() > 0.6:
                        continue  # someone is already there
                    s = 0.5 * min(r0[9], r1[9])
                    out[int(f)].append([*box, "person", s, tid, None, -1.0, s, *_label(self.ev[tid].mean, s)])
        return out
