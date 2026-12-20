"""Tier 2 video benchmark built on PersonPath22 (Amazon, ECCV 2022; CC BY-NC 4.0, evaluation only).

PersonPath22 already has every person boxed and tracked (key frames at 5 FPS).
We add one gender label per track (man / woman / unsure); see docs/DECISIONS.md D-007.

Steps:
  select   pick a diverse subset of the test split that is in the core videos.zip
  fetch    extract only those videos from the 12 GB remote zip (HTTP range requests)
  convert  write data/tier2/<vid>/tracks.json in pure_eye format
  crops    save up to 6 crops per track for labelling
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path("data/personpath22")
OUT = Path("data/tier2")
ZIP_URL = "https://tracking-dataset-eccv-2022.s3.amazonaws.com/dataset/raw_data/videos.zip"
# PersonPath22 entity labels we never score (no individual person to judge)
IGNORE_PP = {"crowd", "reflection", "person_in_vehicle"}


def select(every: int = 2, max_tracks: int = 140) -> list[str]:
    df = pd.read_csv(ROOT / "test_videos.csv")
    df = df[df.MB > 0].sort_values("tracks").reset_index(drop=True)
    pick = df.iloc[::every]
    # keep at most one very crowded video so labelling stays tractable
    crowded = pick[pick.tracks > max_tracks]
    pick = pd.concat([pick[pick.tracks <= max_tracks], crowded.head(1)])
    print(f"selected {len(pick)} videos, {pick.tracks.sum()} tracks, {pick.MB.sum():.0f} MB")
    return sorted(pick.vid)


def fetch(vids: list[str]) -> None:
    from remotezip import RemoteZip

    (OUT / "videos").mkdir(parents=True, exist_ok=True)
    with RemoteZip(ZIP_URL) as z:
        names = {i.filename.split("/")[-1]: i.filename for i in z.infolist()}
        for v in vids:
            dst = OUT / "videos" / v
            if dst.exists():
                continue
            data = z.read(names[v])
            dst.write_bytes(data)
            print(f"  {v} {len(data) / 1e6:.0f} MB")


def convert(vid: str) -> dict:
    d = json.loads((ROOT / "annotation" / "anno_visible_2022" / f"{vid}.json").read_text())
    m = d["metadata"]
    tracks: dict[int, dict] = {}
    for e in d["entities"]:
        x, y, w, h = e["bb"]
        lab = next(iter(e["labels"]))
        t = tracks.setdefault(e["id"], {"boxes": {}, "pp_labels": Counter()})
        t["boxes"][e["blob"]["frame_idx"]] = [x, y, x + w, y + h, lab]
        t["pp_labels"][lab] += 1
    keyframes = sorted({f for t in tracks.values() for f in t["boxes"]})
    out = {
        "video": vid,
        "fps": m["fps"],
        "width": int(m["resolution"]["width"]),
        "height": int(m["resolution"]["height"]),
        "num_frames": int(m["number_of_frames"]),
        "keyframes": keyframes,
        "tracks": {
            str(tid): {
                "boxes": {str(f): b for f, b in sorted(t["boxes"].items())},
                "pp_label": t["pp_labels"].most_common(1)[0][0],
                "pp_ignore": all(l in IGNORE_PP for l in t["pp_labels"]),
            }
            for tid, t in tracks.items()
        },
        "source": "PersonPath22 (CC BY-NC 4.0), anno_visible_2022",
    }
    p = OUT / vid.replace(".mp4", "") / "tracks.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out))
    return out


def crops(vid: str, per_track: int = 6, min_h: int = 24) -> None:
    """Save up to `per_track` crops per track, preferring the tallest boxes, spread in time."""
    t = json.loads((OUT / vid.replace(".mp4", "") / "tracks.json").read_text())
    want: dict[int, list[tuple[str, list]]] = {}
    for tid, tr in t["tracks"].items():
        if tr["pp_ignore"]:
            continue
        items = sorted(tr["boxes"].items(), key=lambda kv: -(kv[1][3] - kv[1][1]))
        items = [kv for kv in items if kv[1][3] - kv[1][1] >= min_h] or items[:1]
        # spread: take the tallest from each of `per_track` time bins
        frames = sorted(int(f) for f, _ in items)
        if len(frames) > per_track:
            bins = [frames[int(i * len(frames) / per_track): int((i + 1) * len(frames) / per_track)] for i in range(per_track)]
            chosen = []
            for b in bins:
                cand = [kv for kv in items if int(kv[0]) in set(b)]
                chosen.append(max(cand, key=lambda kv: kv[1][3] - kv[1][1]))
            items = chosen
        for f, b in items[:per_track]:
            want.setdefault(int(f), []).append((tid, b))
    out_dir = OUT / vid.replace(".mp4", "") / "crops"
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(OUT / "videos" / vid))
    f = 0
    last = max(want) if want else -1
    while f <= last:
        ok, frame = cap.read()
        if not ok:
            break
        for tid, b in want.get(f, []):
            x1, y1, x2, y2 = [int(round(v)) for v in b[:4]]
            ph, pw = int(0.08 * (y2 - y1)), int(0.15 * (x2 - x1))
            c = frame[max(0, y1 - ph): y2 + ph, max(0, x1 - pw): x2 + pw]
            if c.size:
                cv2.imwrite(str(out_dir / f"t{tid}_f{f}.jpg"), c, [cv2.IMWRITE_JPEG_QUALITY, 92])
        f += 1
    cap.release()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["select", "fetch", "convert", "crops", "all"])
    a = ap.parse_args()
    sel_file = OUT / "selected.json"
    if a.step in ("select", "all"):
        OUT.mkdir(parents=True, exist_ok=True)
        sel_file.write_text(json.dumps(select(), indent=1))
    vids = json.loads(sel_file.read_text())
    if a.step in ("fetch", "all"):
        fetch(vids)
    if a.step in ("convert", "all"):
        for v in vids:
            convert(v)
    if a.step in ("crops", "all"):
        for v in vids:
            crops(v)
            print(f"  crops {v}")


if __name__ == "__main__":
    main()
