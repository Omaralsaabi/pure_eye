"""Score Tier 2 (video) runs: thresholds tuned on the dev videos, reported on the test videos.

  uv run python scripts/eval_tier2.py            # every model in runs/tier2/
Writes results/tier2/<model>.json and results/tier2/SUMMARY.md.
"""

from __future__ import annotations

import json
from pathlib import Path

from pure_eye.metrics.video import evaluate_run, load_labels, split_videos

import os

RUNS = Path(os.environ.get("PE_TIER2_RUNS", "runs/tier2_people_5fps"))
OUT = Path("results/tier2")


def pct(x) -> str:
    return "–" if x is None or x != x else f"{100 * x:.1f}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    labels = load_labels()
    need = set(split_videos("all"))
    rows = []
    for d in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        have = {p.stem for p in d.glob("uid_vid_*.json")}
        if not need <= have:
            print(f"skip {d.name}: {len(need - have)} videos missing")
            continue
        info = json.loads((d / "info.json").read_text())
        dev = evaluate_run(d, labels, "dev")
        thr = {v: dev["frame"][v]["thr"] for v in ("raw", "online", "offline")}
        test = evaluate_run(d, labels, "test", thr=thr)
        (OUT / f"{d.name}.json").write_text(json.dumps({"model": d.name, "info": info, "dev": dev, "test": test}, indent=1, default=float))
        f, to, tn = test["frame"], test["track_offline"], test["track_online"]
        rows.append((
            f["offline"]["classes"]["man"]["F1"] + f["offline"]["classes"]["woman"]["F1"],
            f"| {d.name} | {info.get('license', '')} | {'yes' if info.get('shippable') else 'no'} "
            f"| {pct(f['raw']['classes']['man']['AP50'])} / {pct(f['raw']['classes']['woman']['AP50'])} "
            f"| {pct(f['online']['classes']['man']['P'])} / {pct(f['online']['classes']['man']['R'])} "
            f"| {pct(f['online']['classes']['woman']['P'])} / {pct(f['online']['classes']['woman']['R'])} "
            f"| {pct(f['offline']['classes']['man']['P'])} / {pct(f['offline']['classes']['man']['R'])} "
            f"| {pct(f['offline']['classes']['woman']['P'])} / {pct(f['offline']['classes']['woman']['R'])} "
            f"| {pct(to['man']['track_precision'])} / {pct(to['man']['track_recall'])} "
            f"| {pct(to['woman']['track_precision'])} / {pct(to['woman']['track_recall'])} "
            f"| {tn['flips_per_track_minute']:.2f} | {test['mean_ms']:.0f} |",
        ))
        print(f"{d.name}: offline F1 man {pct(f['offline']['classes']['man']['F1'])} woman {pct(f['offline']['classes']['woman']['F1'])}")
    rows.sort(key=lambda r: -r[0])
    n = sum(1 for _ in split_videos("test"))
    md = [
        f"# Tier 2 results: PersonPath22 video, test half ({n} videos)",
        "",
        "Thresholds tuned on the dev half (best F1 per class), applied unchanged here. P / R = precision / recall.",
        "*Raw* = each frame alone; *online* = tracked and smoothed with past frames only (live);",
        "*offline* = smoothed over the whole track (pre-processed video). Track P / R follow D-007/D-008.",
        "Flips = online label changes per track per minute, while the person is shown. Time = PyTorch on Apple M4 per processed frame.",
        "",
        "| Model | License | Shippable | Raw AP50 man / woman | Online man P / R | Online woman P / R | Offline man P / R | Offline woman P / R | Track man P / R | Track woman P / R | Flips | ms/frame |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
        *[r[1] for r in rows],
    ]
    (OUT / "SUMMARY.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
