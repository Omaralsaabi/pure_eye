"""Check tracker and smoothing settings on the Tier 2 *dev* videos only (D-018, D-022).

  uv run python scripts/tune_tracker.py runs/tier2_people_5fps/<model>
Changes one setting at a time around the defaults in pure_eye.video.tracking, which are the
settings used everywhere. Writes results/tracker_tuning.json; the test half is untouched.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from pure_eye.metrics.detection import evaluate
from pure_eye.metrics.video import CLASSES, build_gt, frame_preds, load_labels, load_run, split_videos

TRIALS = [
    {}, {"iou_high": 0.3}, {"iou_high": 0.4}, {"iou_high": 0.6}, {"iou_low": 0.3}, {"high": 0.3},
    {"buffer_s": 0.6}, {"buffer_s": 1.5}, {"buffer_s": 2.5}, {"dup_iou": 0.8}, {"dup_iou": 1.1},
    {"blend": 0.0}, {"blend": 0.6}, {"fill_s": 0.0}, {"fill_s": 0.5},
]


def main() -> None:
    run_dir, labels, vids = Path(sys.argv[1]), load_labels(), split_videos("dev")
    gt, _ = build_gt(vids, labels)
    rows = []
    for tr in TRIALS:
        run, row = load_run(run_dir, vids, tr), {"changed": tr}
        for variant in ("raw", "online", "offline") if not tr else ("online", "offline"):
            c = evaluate(gt, frame_preds(run, variant), slices=["all"])["classes"]
            row[variant] = {**{f"ap50_{g}": round(100 * c[g]["AP50"], 1) for g in CLASSES},
                            "mean_f1": round(50 * sum(c[g]["best_f1"] for g in CLASSES), 1)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    Path("results/tracker_tuning.json").write_text(json.dumps({"model": run_dir.name, "dev_videos": vids, "trials": rows}, indent=1))


if __name__ == "__main__":
    main()
