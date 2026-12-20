"""D-FINE / DEIM (Apache-2.0) person detector wrapper, COCO-pretrained, person class only.

Uses the official code in third_party/D-FINE (cloned by hand, see README).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

DFINE = Path("third_party/D-FINE").resolve()
CFGS = {
    "dfine-n": ("configs/dfine/dfine_hgnetv2_n_coco.yml", "models/dfine/dfine_n_coco.pth"),
    "dfine-s": ("configs/dfine/objects365/dfine_hgnetv2_s_obj2coco.yml", "models/dfine/dfine_s_obj2coco.pth"),
    # DEIM-N (deim_dfine_n_coco.pth) needs DEIM's own config; with D-FINE's it outputs nothing. Not used.
}


def load_dfine(name: str, device: str = "cpu", size: int = 640) -> nn.Module:
    if str(DFINE) not in sys.path:
        sys.path.insert(0, str(DFINE))
    from src.core import YAMLConfig  # type: ignore

    cfg_path, ckpt = CFGS[name]
    cfg = YAMLConfig(str(DFINE / cfg_path), resume=ckpt)
    # positional embeddings and anchors are precomputed for eval_spatial_size, so set it before building
    cfg.yaml_cfg["eval_spatial_size"] = [size, size]
    for k in ("HybridEncoder", "DFINETransformer"):
        if k in cfg.yaml_cfg and "eval_spatial_size" in cfg.yaml_cfg[k]:
            cfg.yaml_cfg[k]["eval_spatial_size"] = [size, size]
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    st = torch.load(ckpt, map_location="cpu")
    state = st["ema"]["module"] if "ema" in st else st["model"]
    if size != 640:
        # anchors / valid_mask are buffers derived from the input size: rebuild them for this size
        state = {k: v for k, v in state.items() if not k.endswith(("decoder.anchors", "decoder.valid_mask"))}
        missing, unexpected = cfg.model.load_state_dict(state, strict=False)
        assert all(k.endswith(("anchors", "valid_mask")) for k in missing) and not unexpected, (missing, unexpected)
    else:
        cfg.model.load_state_dict(state)

    class Deployed(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cfg.model.deploy()
            self.post = cfg.postprocessor.deploy()

        def forward(self, images, orig_sizes):
            return self.post(self.model(images), orig_sizes)

    m = Deployed().to(device).eval()
    # The deployed postprocessor returns contiguous COCO indices: person = 0.
    # (Verified on Tier 1 images; the config's remap flag does not apply to deploy().)
    m.person_id = 0
    return m


class DFinePerson:
    """Callable like detectors.PersonDetector: img RGB uint8 -> [[x1, y1, x2, y2, score]]."""

    def __init__(self, name: str = "dfine-n", threshold: float = 0.15, max_det: int = 150, size: int = 640):
        self.dev = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = load_dfine(name, self.dev, size)
        self.threshold, self.max_det, self.size = threshold, max_det, size
        self.name = name if size == 640 else f"{name}@{size}"

    @torch.no_grad()
    def __call__(self, img: np.ndarray) -> list[list[float]]:
        import cv2

        h, w = img.shape[:2]
        x = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(x).permute(2, 0, 1).float().div(255).unsqueeze(0).to(self.dev)
        labels, boxes, scores = self.model(x, torch.tensor([[w, h]], device=self.dev))
        labels, boxes, scores = labels[0].cpu().numpy(), boxes[0].cpu().numpy(), scores[0].cpu().numpy()
        keep = (labels == self.model.person_id) & (scores >= self.threshold)
        boxes, scores = boxes[keep], scores[keep]
        order = np.argsort(-scores)[: self.max_det]
        return [[*map(float, boxes[i]), float(scores[i])] for i in order]
