"""Detection + gender metrics for pure_eye (see docs/DECISIONS.md D-006).

For each class c in {man, woman}, predictions labelled c are matched greedily
(highest score first) at IoU >= 0.5 to ground truth of class c. An unmatched
prediction is:
  - `confusion` if it overlaps (IoU >= 0.5) a box of the *other* gender,
  - `ignored` if it overlaps an ignore region (IoU >= 0.5, or >= 0.5 of the
    prediction lies inside a group box), or a duplicate of an ignored box,
  - otherwise a false positive (`fp`; duplicates of matched boxes are `dup`).
From the ranked list we compute AP50 (COCO 101-point), the PR curve, the
best-F1 threshold, and precision/recall at any threshold.

Separately we report gender-agnostic person AP50 (all labels collapsed) to
split "didn't find the person" from "found them but got the gender wrong",
and, at an operating point, a confusion matrix over GT {man, woman} x
outcome {man, woman, person(unsure), missed}.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Callable

import numpy as np

CLASSES = ("man", "woman")
IOU = 0.5


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def _ioa(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fraction of each box in a that lies inside each box in b."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    return inter / np.maximum(aa[:, None], 1e-9)


def _arr(boxes: list) -> np.ndarray:
    return np.array(boxes, dtype=np.float64).reshape(-1, 4)


# ---------------------------------------------------------------- slices
# A slice says which gendered GT boxes count; the rest become ignore regions.
SliceFn = Callable[[dict, dict], bool]  # (annotation, image) -> include?


def _rel_h(a: dict, im: dict) -> float:
    return (a["bbox"][3] - a["bbox"][1]) / im["height"]


SLICES: dict[str, SliceFn] = {
    "all": lambda a, im: not a["attrs"].get("depiction", False),
    "small(<10%H)": lambda a, im: not a["attrs"].get("depiction", False) and _rel_h(a, im) < 0.10,
    "medium(10-30%H)": lambda a, im: not a["attrs"].get("depiction", False) and 0.10 <= _rel_h(a, im) < 0.30,
    "large(>=30%H)": lambda a, im: not a["attrs"].get("depiction", False) and _rel_h(a, im) >= 0.30,
    "occluded": lambda a, im: not a["attrs"].get("depiction", False) and a["attrs"].get("occluded", False),
    "truncated": lambda a, im: not a["attrs"].get("depiction", False) and a["attrs"].get("truncated", False),
    "oi_boy_girl": lambda a, im: not a["attrs"].get("depiction", False) and a["attrs"].get("oi_label") in ("Boy", "Girl"),
    "depiction": lambda a, im: a["attrs"].get("depiction", False),
}
SIZE_SLICES = {"small(<10%H)": (0, 0.10), "medium(10-30%H)": (0.10, 0.30), "large(>=30%H)": (0.30, 9)}


def _split_gt(gt: dict, slice_fn: SliceFn):
    ims = {im["id"]: im for im in gt["images"]}
    per = defaultdict(lambda: {"man": [], "woman": [], "ignore": [], "group": [], "excluded": []})
    for a in gt["annotations"]:
        im = ims[a["image_id"]]
        d = per[a["image_id"]]
        if a["label"] == "ignore":
            (d["group"] if a["attrs"].get("group") else d["ignore"]).append(a["bbox"])
        elif slice_fn(a, im):
            d[a["label"]].append(a["bbox"])
        else:
            d["excluded"].append(a["bbox"])  # gendered but outside the slice
    return ims, per


def _ap101(tp: np.ndarray, n_gt: int) -> float:
    if n_gt == 0:
        return float("nan")
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    # monotone precision envelope
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    rs = np.linspace(0, 1, 101)
    idx = np.searchsorted(rec, rs, side="left")
    return float(np.mean([prec[i] if i < len(prec) else 0.0 for i in idx]))


def match_class(gt: dict, preds: dict, cls: str, slice_name: str = "all") -> dict:
    """Return ranked records for one class: arrays score, kind (tp/fp/confusion/dup/ignored), n_gt."""
    slice_fn = SLICES[slice_name]
    size_rng = SIZE_SLICES.get(slice_name)
    ims, per = _split_gt(gt, slice_fn)
    other = "woman" if cls == "man" else "man"
    scores, kinds = [], []
    n_gt = 0
    for img_id, im in ims.items():
        d = per[img_id]
        g = _arr(d[cls])
        n_gt += len(g)
        o = _arr(d[other])
        ign = _arr(d["ignore"] + d["excluded"])
        grp = _arr(d["group"])
        ps = [p for p in preds.get(img_id, []) if p[4] == cls]
        if not ps:
            continue
        ps.sort(key=lambda p: -p[5])
        pb = _arr([p[:4] for p in ps])
        iou_g, iou_o, iou_i, ioa_grp = _iou(pb, g), _iou(pb, o), _iou(pb, ign), _ioa(pb, grp)
        used = np.zeros(len(g), bool)
        for k, p in enumerate(ps):
            kind = None
            if len(g):
                cand = np.where(~used)[0]
                if len(cand):
                    j = cand[np.argmax(iou_g[k, cand])]
                    if iou_g[k, j] >= IOU:
                        used[j] = True
                        kind = "tp"
                if kind is None and iou_g[k].max() >= IOU:
                    kind = "dup"
            if kind is None and len(o) and iou_o[k].max() >= IOU:
                kind = "confusion"
            if kind is None and ((len(ign) and iou_i[k].max() >= IOU) or (len(grp) and ioa_grp[k].max() >= 0.5)):
                kind = "ignored"
            if kind is None and size_rng is not None:
                rh = (p[3] - p[1]) / im["height"]
                if not (size_rng[0] <= rh < size_rng[1]):
                    kind = "ignored"  # COCO-style: unmatched preds outside the size range don't count
            if kind is None:
                kind = "fp"
            if kind != "ignored":
                scores.append(p[5])
                kinds.append(kind)
    order = np.argsort(-np.array(scores), kind="stable") if scores else np.array([], int)
    return {
        "score": np.array(scores)[order] if scores else np.zeros(0),
        "kind": np.array(kinds)[order] if kinds else np.array([], dtype="<U9"),
        "n_gt": n_gt,
    }


def summarize_class(rec: dict, thr: float | None = None) -> dict:
    tp = (rec["kind"] == "tp").astype(float)
    n_gt = rec["n_gt"]
    out = {"n_gt": n_gt, "AP50": _ap101(tp, n_gt)}
    if len(tp) and n_gt:
        ctp = np.cumsum(tp)
        prec = ctp / np.arange(1, len(tp) + 1)
        rec_ = ctp / n_gt
        f1 = 2 * prec * rec_ / np.maximum(prec + rec_, 1e-9)
        b = int(np.argmax(f1))
        out.update(best_f1=float(f1[b]), best_f1_thr=float(rec["score"][b]), best_f1_P=float(prec[b]), best_f1_R=float(rec_[b]))
        # precision at recall 0.9 / recall at precision 0.9
        hi_r = np.where(rec_ >= 0.9)[0]
        out["P@R90"] = float(prec[hi_r].max()) if len(hi_r) else 0.0
        hi_p = np.where(prec >= 0.9)[0]
        out["R@P90"] = float(rec_[hi_p].max()) if len(hi_p) else 0.0
    if thr is not None:
        keep = rec["score"] >= thr
        k = rec["kind"][keep]
        ntp = int((k == "tp").sum())
        npred = int(keep.sum())
        P = ntp / npred if npred else 0.0
        R = ntp / n_gt if n_gt else float("nan")
        out.update(
            thr=thr,
            P=P,
            R=R,
            F1=2 * P * R / (P + R) if (P + R) else 0.0,
            fp=int((k == "fp").sum()),
            confusion=int((k == "confusion").sum()),
            dup=int((k == "dup").sum()),
        )
    return out


def person_ap(gt: dict, preds: dict, slice_name: str = "all") -> dict:
    """Gender-agnostic: every prediction is a 'person', every gendered GT is a person."""
    g2 = dict(gt)
    g2["annotations"] = [dict(a, label="man" if a["label"] in CLASSES else a["label"]) for a in gt["annotations"]]
    p2 = {k: [p[:4] + ["man", p[5]] for p in v] for k, v in preds.items()}
    return summarize_class(match_class(g2, p2, "man", slice_name))


def confusion_at(gt: dict, preds: dict, thr: dict, slice_name: str = "all") -> dict:
    """At an operating point thr={'man':t,'woman':t,'person':t}: what happened to each GT person."""
    slice_fn = SLICES[slice_name]
    ims, per = _split_gt(gt, slice_fn)
    M = {g: {"man": 0, "woman": 0, "person": 0, "missed": 0} for g in CLASSES}
    for img_id in ims:
        d = per[img_id]
        gts = [(b, "man") for b in d["man"]] + [(b, "woman") for b in d["woman"]]
        ps = [p for p in preds.get(img_id, []) if p[5] >= thr.get(p[4], 1.1)]
        ps.sort(key=lambda p: -p[5])
        if not gts:
            continue
        g = _arr([b for b, _ in gts])
        used = np.zeros(len(g), bool)
        out = ["missed"] * len(gts)
        if ps:
            iou = _iou(_arr([p[:4] for p in ps]), g)
            for k, p in enumerate(ps):
                cand = np.where(~used)[0]
                if not len(cand):
                    break
                j = cand[np.argmax(iou[k, cand])]
                if iou[k, j] >= IOU:
                    used[j] = True
                    out[j] = p[4]
        for (b, lab), o in zip(gts, out):
            M[lab][o] += 1
    res = {"matrix": M}
    for c in CLASSES:
        n = sum(M[c].values())
        det = n - M[c]["missed"]
        other = "woman" if c == "man" else "man"
        res[c] = {
            "n": n,
            "detected_rate": det / n if n else float("nan"),
            "correct_rate": M[c][c] / n if n else float("nan"),
            "wrong_gender_rate_of_detected": M[c][other] / det if det else float("nan"),
            "unsure_rate_of_detected": M[c]["person"] / det if det else float("nan"),
        }
    return res


def evaluate(gt: dict, preds: dict, thr: dict | None = None, slices=None) -> dict:
    """Full report. thr: per-class operating thresholds (e.g. tuned on val); if None use best-F1 per class."""
    slices = slices or list(SLICES)
    report = {"classes": {}, "person": person_ap(gt, preds), "slices": {}}
    recs = {c: match_class(gt, preds, c) for c in CLASSES}
    if thr is None:
        thr = {c: summarize_class(recs[c]).get("best_f1_thr", 0.5) for c in CLASSES}
        report["thr_source"] = "best-F1 on this set"
    else:
        report["thr_source"] = "given"
    thr = dict(thr)
    thr.setdefault("person", min(thr["man"], thr["woman"]))
    report["thr"] = thr
    for c in CLASSES:
        report["classes"][c] = summarize_class(recs[c], thr[c])
    report["confusion"] = confusion_at(gt, preds, thr)
    for s in slices:
        if s == "all":
            continue
        cs = {}
        for c in CLASSES:
            r = summarize_class(match_class(gt, preds, c, s), thr[c])
            cs[c] = {k: r.get(k) for k in ("n_gt", "AP50", "R", "P")} if s in SIZE_SLICES else {k: r.get(k) for k in ("n_gt", "R")}
        conf = confusion_at(gt, preds, thr, s)
        for c in CLASSES:
            cs[c]["wrong_gender_rate"] = conf[c]["wrong_gender_rate_of_detected"]
        report["slices"][s] = cs
    return report
