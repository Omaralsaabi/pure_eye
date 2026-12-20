"""Export every benchmarked model to ONNX FP32 (opset 17) so speed can be compared in one runtime (D-023).

  uv run --all-groups python scripts/export_baselines_onnx.py
Writes web/models/bench/*.onnx. Each export is checked against its PyTorch model on a real video frame
or person crops: the numbers only mean something if the exported graph does the same work.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
OUT = Path("web/models/bench")


def frame() -> np.ndarray:
    cap = cv2.VideoCapture("web/samples/sample.mp4")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 60)
    return cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2RGB)


def to_onnx(model: nn.Module, args: tuple, path: Path, names: list[str], dynamic: dict | None = None) -> None:
    torch.onnx.export(model.eval(), args, str(path), input_names=["input"], output_names=names,
                      opset_version=17, dynamic_axes=dynamic, dynamo=False)


def check(path: Path, model: nn.Module, x: torch.Tensor) -> None:
    got = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"input": x.numpy()})
    with torch.no_grad():
        ref = model(x)
    ref = ref if isinstance(ref, (tuple, list)) else (ref,)
    print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB, max abs diff",
          [f"{np.abs(r.numpy() - g).max():.1e}" for r, g in zip(ref, got)], flush=True)


class SigLIPImage(nn.Module):
    """Image encoder + the two stored text embeddings -> P(woman)."""

    def __init__(self):
        super().__init__()
        from pure_eye.models.classifiers import SigLIP2ZeroShot

        z = SigLIP2ZeroShot()
        self.v = z.model.vision_model.cpu().float()
        self.register_buffer("text", z.text.cpu().float())
        self.register_buffer("scale", z.scale.detach().cpu().float())

    def forward(self, x):
        e = self.v(pixel_values=x).pooler_output
        e = e / e.norm(dim=-1, keepdim=True)
        return torch.softmax(self.scale * e @ self.text.T, -1)[:, 1]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    img = frame()
    h, w = img.shape[:2]
    crops = np.stack([cv2.resize(img[:, i * w // 5 : i * w // 5 + w // 5], (224, 224)) for i in range(4)])
    c = torch.from_numpy(crops).permute(0, 3, 1, 2).float() / 255
    batch = {"input": {0: "n"}, "p_woman": {0: "n"}}

    p = OUT / "siglip2-b16.onnx"
    if not p.exists():
        m = SigLIPImage()
        to_onnx(m, ((c - 0.5) / 0.5,), p, ["p_woman"], batch)
        check(p, m, (c - 0.5) / 0.5)

    p = OUT / "fairface-res34.onnx"
    if not p.exists():
        from pure_eye.models.classifiers import FairFaceRes34

        m = FairFaceRes34().model.cpu().float()
        to_onnx(m, (c,), p, ["p_woman"], batch)
        check(p, m, c)

    from ultralytics import YOLO

    for k in ("x", "s"):
        p = OUT / f"yolov8{k}-oiv7_640.onnx"
        if not p.exists():
            y = YOLO(f"models/ultralytics/yolov8{k}-oiv7.pt")
            src = Path(y.export(format="onnx", imgsz=640, opset=17, dynamic=False, simplify=False, device="cpu"))
            shutil.move(src, p)
            print(p.name, f"{p.stat().st_size / 1e6:.1f} MB", [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in onnx.load(str(p)).graph.input], flush=True)

    p = OUT / "rfdetr-m_576.onnx"
    if not p.exists():
        import rfdetr

        out = rfdetr.RFDETRMedium().export(output_dir="runs/rfdetr_export", opset_version=17, verbose=False)
        shutil.copy(out, p)
        print(p.name, f"{p.stat().st_size / 1e6:.1f} MB", [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in onnx.load(str(p)).graph.input], flush=True)

    shutil.copy("models/yunet/face_detection_yunet_2023mar.onnx", OUT / "yunet_640.onnx")


if __name__ == "__main__":
    main()
