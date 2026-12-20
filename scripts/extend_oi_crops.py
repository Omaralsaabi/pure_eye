"""More Open Images *train* crops, chosen to look like video: groups, smaller figures (D-022).

  uv run python scripts/extend_oi_crops.py --images 30000
Adds crops to data/oi_crops/images and writes data/oi_crops/meta_extra.csv (all training data;
the held-out crops in meta.csv are unchanged, and images already used there are skipped).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import random

import pandas as pd

from pure_eye.data.oi_crops import ANN, OUT, _rot, clean, fetch_and_crop, load_boxes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, default=30000)
    ap.add_argument("--max-per-image", type=int, default=8)
    a = ap.parse_args()
    used = set(pd.read_csv(OUT / "meta.csv", usecols=["image_id"]).image_id)
    # image ids sampled for meta.csv whose crops were all dropped are harmless to revisit
    df = load_boxes()
    df = df[~df.ImageID.isin(used) & (df.IsGroupOf != 1) & (df.IsDepiction != 1)]
    h = df.YMax - df.YMin
    df = df.assign(mid=((h > 0.12) & (h < 0.6)).astype(int), woman=df.oi.isin(["Woman", "Girl"]).astype(int))
    g = df.groupby("ImageID").agg(n=("mid", "size"), mid=("mid", "sum"), w=("woman", "sum"))
    g = g[(g.mid >= 2) & (g.w >= 1)]
    ids = sorted(g.index)
    random.Random(7).shuffle(ids)
    ids = set(ids[: a.images])
    print(f"{len(g):,} candidate images, taking {len(ids):,}", flush=True)
    meta = pd.read_csv(ANN / "train-images-boxable-with-rotation.csv", usecols=["ImageID", "Rotation", "License", "Author"])
    meta = meta[meta.ImageID.isin(ids)].set_index("ImageID")
    rng, groups = random.Random(8), {}
    for i, x in df[df.ImageID.isin(ids)].groupby("ImageID"):
        items = clean(x)
        rng.shuffle(items)
        groups[i] = items[: a.max_per_image]
    rows = []
    with cf.ThreadPoolExecutor(24) as ex:
        futs = [ex.submit(fetch_and_crop, i, it, _rot(meta, i)) for i, it in groups.items() if it]
        for n, f in enumerate(cf.as_completed(futs), 1):
            rows += f.result()
            if n % 2000 == 0:
                print(f"  {n}/{len(futs)} images, {len(rows)} crops", flush=True)
    m = pd.DataFrame(rows)
    m["split"] = "train"
    m = m.merge(meta[["License", "Author"]], left_on="image_id", right_index=True, how="left")
    m.to_csv(OUT / "meta_extra.csv", index=False)
    print(m.groupby("label").size())


if __name__ == "__main__":
    main()
