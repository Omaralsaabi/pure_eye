"""How sure are we that one pipeline beats another? Paired bootstrap of AP50.

  uv run python scripts/bootstrap_ap50.py tier1     # resamples images
  uv run python scripts/bootstrap_ap50.py tier2     # resamples whole videos, frames on their own
  uv run python scripts/bootstrap_ap50.py tier2 offline   # or online: after smoothing
Writes results/<tier>/bootstrap_ap50[_<variant>].json: AP50, its 95% interval, and the 95% interval of
(our quality pipeline - this model). An interval that contains 0 means "no clear winner".
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from pure_eye.data.format import load_gt, load_preds
from pure_eye.metrics.detection import CLASSES, _ap101, match_class
from pure_eye.metrics.video import build_gt, frame_preds, load_labels, load_run, split_videos

OURS = "dfine-s@800+pe-tinyclip39m_ft4"
N_BOOT = 1000


def tier1_records() -> tuple[list, dict]:
    gt = load_gt("data/tier1/test/gt.json")
    anns = defaultdict(list)
    for a in gt["annotations"]:
        anns[a["image_id"]].append(a)
    units = [im["id"] for im in gt["images"]]
    rec = {}
    for p in sorted(Path("results/tier1").glob("*.json")):
        run = Path("runs/tier1") / f"{p.stem}__test.json"
        if "deim-n" in p.stem or not run.exists():
            continue
        preds = load_preds(run)["images"]
        for im in gt["images"]:
            g = {**gt, "images": [im], "annotations": anns[im["id"]]}
            for c in CLASSES:
                rec[p.stem, im["id"], c] = match_class(g, preds, c)
    return units, rec


def tier2_records(variant: str = "raw") -> tuple[list, dict]:
    vids, labels = split_videos("test"), load_labels()
    gts = {v: build_gt([v], labels)[0] for v in vids}
    rec = {}
    for d in sorted(p for p in Path("runs/tier2_people_5fps").iterdir() if p.is_dir()):
        if not all((d / f"{v}.json").exists() for v in split_videos("all")):
            continue
        preds = frame_preds(load_run(d, vids), variant)
        for v in vids:
            for c in CLASSES:
                rec[d.name, v, c] = match_class(gts[v], preds, c)
    return vids, rec


def main() -> None:
    tier = sys.argv[1]
    variant = sys.argv[2] if len(sys.argv) > 2 else "raw"
    units, rec = tier1_records() if tier == "tier1" else tier2_records(variant)
    models = sorted({k[0] for k in rec})
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(units), (N_BOOT, len(units)))

    def scorer(m: str, c: str):
        rs = [rec[m, u, c] for u in units]
        score = np.concatenate([r["score"] for r in rs])
        tp = np.concatenate([(r["kind"] == "tp").astype(float) for r in rs])
        unit = np.concatenate([np.full(len(r["score"]), i) for i, r in enumerate(rs)]).astype(int)
        n_gt = np.array([r["n_gt"] for r in rs])
        order = np.argsort(-score, kind="stable")
        tp, unit = tp[order], unit[order]

        def ap(draw=None) -> float:
            w = np.ones(len(units), int) if draw is None else np.bincount(draw, minlength=len(units))
            return _ap101(np.repeat(tp, w[unit]), int((n_gt * w).sum()))

        return ap

    boot, full = {}, {}
    for m in models:
        for c in CLASSES:
            ap = scorer(m, c)
            full[m, c] = ap()
            boot[m, c] = np.array([ap(d) for d in draws])

    def ci(x) -> list[float]:
        return [round(float(100 * q), 1) for q in np.nanpercentile(x, [2.5, 97.5])]

    out = {}
    for m in models:
        out[m] = {}
        for c in CLASSES:
            out[m][c] = {"ap50": round(100 * full[m, c], 1), "ci95": ci(boot[m, c])}
            if m != OURS:
                out[m][c]["ours_minus_this_ci95"] = ci(boot[OURS, c] - boot[m, c])
        print(m, json.dumps(out[m]))
    Path(f"results/{tier}/bootstrap_ap50{'' if variant == 'raw' else '_' + variant}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
