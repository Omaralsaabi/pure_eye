"""Person crops with gender labels from Open Images V7 *train* (for the gender classifier).

Labels are human (Man/Boy -> man, Woman/Girl -> woman), CC BY 4.0. Images listed CC BY 2.0.
Train split only, so nothing overlaps the Tier 1 benchmark (validation/test splits).
Drawings (IsDepiction) and crowd boxes (IsGroupOf) are skipped; occluded/truncated people
are kept on purpose (hard cases). Same-person duplicates are merged and gender
conflicts dropped (docs/DECISIONS.md D-005).

Output: data/oi_crops/images/<imageid>_<k>.jpg (long side <= 256 px) and data/oi_crops/meta.csv
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import io
import random
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

from pure_eye.data.openimages import GENDER_MAP, rotate_box

ANN = Path("data/openimages/annotations")
OUT = Path("data/oi_crops")
IDS = {"/m/04yx4": "Man", "/m/03bt1vf": "Woman", "/m/01bl7v": "Boy", "/m/05r655": "Girl"}
S3 = "https://open-images-dataset.s3.amazonaws.com/train/{}.jpg"


def load_boxes() -> pd.DataFrame:
    cache = ANN / "train-gender-boxes.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    parts = []
    cols = ["ImageID", "LabelName", "XMin", "XMax", "YMin", "YMax", "IsOccluded", "IsTruncated", "IsGroupOf", "IsDepiction"]
    for ch in pd.read_csv(ANN / "oidv6-train-annotations-bbox.csv", usecols=cols, chunksize=2_000_000):
        parts.append(ch[ch.LabelName.isin(IDS)])
    df = pd.concat(parts)
    df["oi"] = df.LabelName.map(IDS)
    df.to_parquet(cache)
    return df


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def clean(g: pd.DataFrame) -> list[dict]:
    """Per image: drop groups/drawings, merge same-gender duplicates, drop gender conflicts."""
    rows = [r for r in g.itertuples() if r.IsGroupOf != 1 and r.IsDepiction != 1]
    items = [{"box": (r.XMin, r.YMin, r.XMax, r.YMax), "label": GENDER_MAP[r.oi], "oi": r.oi,
              "occ": r.IsOccluded == 1, "trunc": r.IsTruncated == 1} for r in rows]
    keep = [True] * len(items)
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if keep[i] and keep[j] and _iou(items[i]["box"], items[j]["box"]) >= 0.8:
                if items[i]["label"] == items[j]["label"]:
                    keep[j] = False
                else:
                    keep[i] = keep[j] = False
    return [it for it, k in zip(items, keep) if k]


def fetch_and_crop(image_id: str, items: list[dict], rot: float, pad: float = 0.1, max_side: int = 256) -> list[dict]:
    try:
        r = requests.get(S3.format(image_id), timeout=60)
        if r.status_code != 200:
            return []
        im = Image.open(io.BytesIO(r.content)).convert("RGB")
    except Exception:
        return []
    try:
        if rot:
            im = im.rotate(rot, expand=True)
    except Exception:
        return []
    W, H = im.size
    out = []
    for k, it in enumerate(items):
        x1, y1, x2, y2 = rotate_box(*it["box"], rot)
        x1, x2, y1, y2 = x1 * W, x2 * W, y1 * H, y2 * H
        bw, bh = x2 - x1, y2 - y1
        if bh < 32 or bw < 12:
            continue
        c = im.crop((max(0, x1 - pad * bw), max(0, y1 - pad * bh), min(W, x2 + pad * bw), min(H, y2 + pad * bh)))
        c.thumbnail((max_side, max_side))
        name = f"{image_id}_{k}.jpg"
        c.save(OUT / "images" / name, quality=90)
        out.append({"file": name, "image_id": image_id, "label": it["label"], "oi": it["oi"], "occluded": it["occ"],
                    "truncated": it["trunc"], "box_h_px": round(bh), "box_w_px": round(bw), "rel_h": round(bh / H, 4)})
    return out


def _rot(meta: pd.DataFrame, image_id: str) -> float:
    if image_id not in meta.index:
        return 0.0
    r = meta.Rotation.get(image_id)
    return float(r) if r == r and r is not None else 0.0  # NaN -> 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    df = load_boxes()
    print(flush=True)
    print(f"train gendered boxes: {len(df):,} on {df.ImageID.nunique():,} images; {df.oi.value_counts().to_dict()}")
    ids = sorted(df.ImageID.unique())
    random.Random(a.seed).shuffle(ids)
    ids = set(ids[: a.images])
    meta = pd.read_csv(ANN / "train-images-boxable-with-rotation.csv", usecols=["ImageID", "Rotation", "License", "Author"])
    meta = meta[meta.ImageID.isin(ids)].set_index("ImageID")
    groups = {i: clean(g) for i, g in df[df.ImageID.isin(ids)].groupby("ImageID")}
    rows = []
    with cf.ThreadPoolExecutor(24) as ex:
        futs = [ex.submit(fetch_and_crop, i, it, _rot(meta, i)) for i, it in groups.items() if it]
        for n, f in enumerate(cf.as_completed(futs), 1):
            rows += f.result()
            if n % 2000 == 0:
                print(f"  {n}/{len(futs)} images, {len(rows)} crops", flush=True)
    m = pd.DataFrame(rows)
    # hold out 5% of *images* for classifier validation
    rng = random.Random(a.seed + 1)
    val_imgs = {i for i in m.image_id.unique() if rng.random() < 0.05}
    m["split"] = m.image_id.map(lambda i: "val" if i in val_imgs else "train")
    m = m.merge(meta[["License", "Author"]], left_on="image_id", right_index=True, how="left")
    m.to_csv(OUT / "meta.csv", index=False)
    print(m.groupby(["split", "label"]).size())


if __name__ == "__main__":
    main()
