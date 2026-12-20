"""Build the Tier 1 still-image benchmark from Open Images V7 validation/test.

Protocol (see docs/DECISIONS.md D-005):
- Keep only images where Man, Woman, Boy and Girl were all human-verified
  (present or absent). On those images the boxes for these four classes are
  exhaustive, so an unmatched `man`/`woman` prediction really is a false positive.
- Man/Boy -> `man`, Woman/Girl -> `woman`.
- `Person` boxes (gender not annotated) and any `IsGroupOf` box -> `ignore`.
- `IsDepiction` boxes keep their gender label but are flagged; the main metric
  treats them as ignore and they are scored as a separate slice.

Output: a GT json in the pure_eye format (see pure_eye.data.format) and the images.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import io
import json
import random
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

CLASSES = {
    "/m/04yx4": "Man",
    "/m/03bt1vf": "Woman",
    "/m/01bl7v": "Boy",
    "/m/05r655": "Girl",
    "/m/01g317": "Person",
}
GENDER_MAP = {"Man": "man", "Boy": "man", "Woman": "woman", "Girl": "woman"}
S3 = "https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg"


def select_images(ann_dir: Path, split: str) -> tuple[list[str], pd.DataFrame, pd.DataFrame]:
    labels = pd.read_csv(ann_dir / f"{split}-annotations-human-imagelabels-boxable.csv")
    labels = labels[labels.LabelName.isin(CLASSES)]
    piv = labels.pivot_table(index="ImageID", columns="LabelName", values="Confidence", aggfunc="max")
    piv.columns = [CLASSES[c] for c in piv.columns]
    gender_cols = ["Man", "Woman", "Boy", "Girl"]
    verified = piv[gender_cols].notna().all(axis=1)
    any_pos = (piv[gender_cols + ["Person"]] == 1).any(axis=1)
    ids = sorted(piv.index[verified & any_pos])
    boxes = pd.read_csv(ann_dir / f"{split}-annotations-bbox.csv")
    boxes = boxes[boxes.ImageID.isin(set(ids)) & boxes.LabelName.isin(CLASSES)]
    meta = pd.read_csv(ann_dir / f"{split}-images-with-rotation.csv")
    meta = meta[meta.ImageID.isin(set(ids))].set_index("ImageID")
    return ids, boxes, meta


def rotate_box(x1: float, y1: float, x2: float, y2: float, rot: float) -> tuple[float, float, float, float]:
    """Open Images boxes are normalised to the *unrotated* S3 image. We store the image
    rotated upright (PIL rotate = counter-clockwise), so move the box the same way.
    Verified visually on validation images with Rotation 90/180/270."""
    r = int(round(rot)) % 360
    if r == 90:
        return y1, 1 - x2, y2, 1 - x1
    if r == 180:
        return 1 - x2, 1 - y2, 1 - x1, 1 - y1
    if r == 270:
        return 1 - y2, x1, 1 - y1, x2
    return x1, y1, x2, y2


def _iou1(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def dedupe(anns: list[dict], thr: float = 0.8) -> tuple[list[dict], dict]:
    """The same person is sometimes boxed under two labels (Woman + Girl, Man + Boy,
    or even Man + Woman). Same gender -> keep one box. Conflicting genders -> the
    annotators disagreed, so the box becomes an ignore region."""
    out, stats = [], {"same_gender_merged": 0, "conflict_to_ignore": 0}
    by_img: dict[str, list[dict]] = {}
    for a in anns:
        by_img.setdefault(a["image_id"], []).append(a)
    for items in by_img.values():
        g = [a for a in items if a["label"] in ("man", "woman")]
        rest = [a for a in items if a["label"] not in ("man", "woman")]
        drop = set()
        for i in range(len(g)):
            if i in drop:
                continue
            for j in range(i + 1, len(g)):
                if j in drop or _iou1(g[i]["bbox"], g[j]["bbox"]) < thr:
                    continue
                if g[i]["label"] == g[j]["label"]:
                    drop.add(j)
                    stats["same_gender_merged"] += 1
                else:
                    g[i] = dict(g[i], label="ignore", attrs=dict(g[i]["attrs"], conflict=True))
                    drop.add(j)
                    stats["conflict_to_ignore"] += 1
                    break
        out += [a for k, a in enumerate(g) if k not in drop] + rest
    return out, stats


def fetch(split: str, image_id: str, rotation: float, out: Path) -> tuple[int, int] | None:
    if out.exists():
        with Image.open(out) as im:
            return im.size
    r = requests.get(S3.format(split=split, image_id=image_id), timeout=60)
    if r.status_code != 200:
        return None
    im = Image.open(io.BytesIO(r.content)).convert("RGB")
    if rotation and rotation == rotation:  # not NaN
        im = im.rotate(rotation, expand=True)
    im.save(out, quality=95)
    return im.size


def build(ann_dir: Path, out_root: Path, split: str, limit: int | None, seed: int) -> Path:
    ids, boxes, meta = select_images(ann_dir, split)
    if limit and limit < len(ids):
        ids = sorted(random.Random(seed).sample(ids, limit))
    img_dir = out_root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    sizes: dict[str, tuple[int, int]] = {}
    with cf.ThreadPoolExecutor(16) as ex:
        futs = {
            ex.submit(fetch, split, i, float(meta.loc[i, "Rotation"]) if i in meta.index else 0.0, img_dir / f"{i}.jpg"): i
            for i in ids
        }
        for n, f in enumerate(cf.as_completed(futs), 1):
            i = futs[f]
            s = f.result()
            if s:
                sizes[i] = s
            if n % 500 == 0:
                print(f"  downloaded {n}/{len(ids)}")

    images, anns = [], []
    for i in ids:
        if i not in sizes:
            continue
        w, h = sizes[i]
        m = meta.loc[i] if i in meta.index else None
        images.append(
            {
                "id": i,
                "file": f"images/{i}.jpg",
                "width": w,
                "height": h,
                "license": None if m is None else m["License"],
                "author": None if m is None else m["Author"],
                "source_url": None if m is None else m["OriginalLandingURL"],
            }
        )
        rot = float(m["Rotation"]) if m is not None and m["Rotation"] == m["Rotation"] else 0.0
        for _, b in boxes[boxes.ImageID == i].iterrows():
            oi = CLASSES[b.LabelName]
            group = int(b.IsGroupOf) == 1
            label = "ignore" if (oi == "Person" or group) else GENDER_MAP[oi]
            x1, y1, x2, y2 = rotate_box(b.XMin, b.YMin, b.XMax, b.YMax, rot)
            anns.append(
                {
                    "image_id": i,
                    "bbox": [x1 * w, y1 * h, x2 * w, y2 * h],
                    "label": label,
                    "attrs": {
                        "oi_label": oi,
                        "occluded": int(b.IsOccluded) == 1,
                        "truncated": int(b.IsTruncated) == 1,
                        "group": group,
                        "depiction": int(b.IsDepiction) == 1,
                        "inside": int(b.IsInside) == 1,
                    },
                }
            )
    anns, stats = dedupe(anns)
    print(f"  dedupe: {stats}")
    gt = {
        "name": f"openimages_v7_{split}_gender_verified",
        "classes": ["man", "woman"],
        "images": images,
        "annotations": anns,
        "license_note": "Annotations CC BY 4.0 (Google LLC). Images listed as CC BY 2.0; see per-image license/author.",
    }
    path = out_root / "gt.json"
    path.write_text(json.dumps(gt))
    n_lab = pd.Series([a["label"] for a in anns]).value_counts().to_dict()
    print(f"{split}: {len(images)} images, labels {n_lab}")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann-dir", type=Path, default=Path("data/openimages/annotations"))
    ap.add_argument("--out", type=Path, default=Path("data/tier1"))
    ap.add_argument("--split", choices=["validation", "test"], required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    build(a.ann_dir, a.out / ("val" if a.split == "validation" else "test"), a.split, a.limit, a.seed)


if __name__ == "__main__":
    main()
