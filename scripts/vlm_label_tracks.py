"""Label Tier 2 tracks with Qwen3-VL-4B-Instruct (Apache-2.0), a model that is not a benchmark candidate.

  uv run python scripts/vlm_label_tracks.py
Each track's crops (up to 4, tallest first) are shown side by side as one image.
Output: data/tier2/prelabels_qwen3vl.json {video: {track: {"answer": man|woman|unsure, "raw": str}}}
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

T2 = Path("data/tier2")
import os

# 4B (~9 GB fp16) thrashed the 16 GB Mac next to other jobs; 2B (~4.5 GB) is the default (D-010).
CKPT = os.environ.get("PE_VLM", "Qwen/Qwen3-VL-2B-Instruct")
PROMPT = (
    "These are several frames of the same person from a video; the person is the one in the centre of each frame. "
    "Judging from appearance only, is this person a man or a woman? If the person is too small, blurred or hidden "
    "to tell, answer unsure. Answer with exactly one word: man, woman, or unsure."
)


def track_image(v: str, tid: str, h: int = 320, k: int = 4) -> Image.Image | None:
    ps = list((T2 / v / "crops").glob(f"t{tid}_f*.jpg"))
    ims = [cv2.imread(str(p)) for p in ps]
    ims = [i for i in ims if i is not None and i.size]
    if not ims:
        return None
    ims = sorted(ims, key=lambda i: -i.shape[0])[:k]
    row = [cv2.resize(i, (max(8, int(i.shape[1] * h / i.shape[0])), h)) for i in ims]
    sep = np.full((h, 6, 3), 255, np.uint8)
    out = row[0]
    for r in row[1:]:
        out = np.hstack([out, sep, r])
    if out.shape[1] > 1400:
        s = 1400 / out.shape[1]
        out = cv2.resize(out, (1400, int(h * s)))
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))


def main() -> None:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained(CKPT)
    model = AutoModelForImageTextToText.from_pretrained(CKPT, dtype=torch.float16).to(dev).eval()
    plan = json.loads((T2 / "label_plan.json").read_text())
    out_p = T2 / f"prelabels_{CKPT.split('/')[-1]}.json"
    out = json.loads(out_p.read_text()) if out_p.exists() else {}
    for v, d in plan.items():
        res = out.setdefault(v, {})
        for tid, e in d.items():
            if tid in res or e["how"] == "too-small":
                continue
            im = track_image(v, tid)
            if im is None:
                continue
            msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": PROMPT}]}]
            x = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(dev)
            with torch.no_grad():
                g = model.generate(**x, max_new_tokens=4, do_sample=False)
            txt = proc.batch_decode(g[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip().lower()
            m = re.search(r"\b(man|woman|unsure)\b", txt)
            res[tid] = {"answer": m.group(1) if m else "unsure", "raw": txt, "model": CKPT}
        out_p.write_text(json.dumps(out))
        print(f"  {v}: {len(res)} tracks", flush=True)


if __name__ == "__main__":
    main()
