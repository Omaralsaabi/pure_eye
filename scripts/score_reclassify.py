"""Accuracy on the Tier 2 test videos when gender is classified every 5th frame per tracklet, for every two-stage model (D-023).

  uv run python scripts/score_reclassify.py
Uses stored outputs (no GPU). Thresholds come from the dev videos, as everywhere. Writes results/tier2/reclassify5.json.
"""

from __future__ import annotations

import json
from pathlib import Path

from pure_eye.metrics.video import CLASSES, evaluate_run, load_labels

RUNS = Path("runs/tier2_people_5fps")
MODELS = ["dfine-s@800+pe-tinyclip39m_ft4", "dfine-s+pe-tinyclip39m_ft4", "dfine-n+pe-tinyclip8m_ft6", "rfdetr-medium+siglip2-zeroshot", "rfdetr-medium+fairface-res34"]


def main() -> None:
    labels, out = load_labels(), {}
    for m in MODELS:
        for every in (0, 5):
            tr = {"refresh": every}
            dev = evaluate_run(RUNS / m, labels, "dev", tracker=tr)
            thr = {v: dev["frame"][v]["thr"] for v in ("raw", "online", "offline")}
            t = evaluate_run(RUNS / m, labels, "test", thr=thr, tracker=tr)
            row = {v: {g: {k: round(100 * t["frame"][v]["classes"][g][k], 1) for k in ("AP50", "P", "R", "F1")} for g in CLASSES} for v in ("online", "offline")}
            row["classifications_per_frame"] = round(t["classifier_calls_per_frame"], 2)
            out.setdefault(m, {})["every_frame" if every == 0 else "every_5th"] = row
            print(m, every, {v: [row[v][g]["AP50"] for g in CLASSES] for v in ("online", "offline")}, row["classifications_per_frame"], flush=True)
    Path("results/tier2/reclassify5.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
