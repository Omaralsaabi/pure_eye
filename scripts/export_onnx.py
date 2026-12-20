"""Export pure_eye models to ONNX for browser / edge runtimes.

  uv run python scripts/export_onnx.py detector --name dfine-n --size 640
  uv run python scripts/export_onnx.py classifier --ckpt models/pure_eye/<name>/best.pt
Outputs go to web/models/. Each export is checked against PyTorch with ONNX Runtime (CPU).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

OUT = Path("web/models")


class DetectorForExport(nn.Module):
    """D-FINE deploy model + postprocessor, person-only outputs are filtered in JS.
    Input: images float32 [1,3,S,S] in [0,1]; orig_target_sizes int64 [1,2] (w,h)."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, images, orig_target_sizes):
        labels, boxes, scores = self.m(images, orig_target_sizes)
        return labels, boxes, scores


def export(model: nn.Module, args: tuple, path: Path, input_names, output_names, dynamic=None, opset=17) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.onnx.export(model, args, str(path), input_names=input_names, output_names=output_names,
                          opset_version=opset, dynamic_axes=dynamic, dynamo=False)
    except Exception as e:  # TorchScript-based exporter unavailable on very new torch
        print(f"legacy exporter failed ({type(e).__name__}: {str(e)[:120]}); trying dynamo exporter")
        prog = torch.onnx.export(model, args, input_names=input_names, output_names=output_names,
                                 opset_version=max(opset, 18), dynamo=True,
                                 dynamic_shapes=None)
        prog.save(str(path))
    print(f"saved {path} ({path.stat().st_size / 1e6:.1f} MB)")


def check(path: Path, model: nn.Module, args: tuple) -> None:
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    feeds = {i.name: a.numpy() for i, a in zip(sess.get_inputs(), args)}
    onnx_out = sess.run(None, feeds)
    with torch.no_grad():
        ref = model(*args)
    ref = ref if isinstance(ref, (tuple, list)) else (ref,)
    for r, o in zip(ref, onnx_out):
        r = r.float().numpy() if r.dtype.is_floating_point else r.numpy()
        if np.issubdtype(o.dtype, np.floating):
            print(f"  max abs diff {np.abs(r - o).max():.2e}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["detector", "classifier"])
    ap.add_argument("--name", default="dfine-n")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--ckpt")
    a = ap.parse_args()
    if a.what == "detector":
        from pure_eye.models.dfine import load_dfine

        m = DetectorForExport(load_dfine(a.name, "cpu", a.size)).eval()
        args = (torch.rand(1, 3, a.size, a.size), torch.tensor([[a.size, a.size]], dtype=torch.int64))
        path = OUT / f"{a.name}_{a.size}.onnx"
        export(m, args, path, ["images", "orig_target_sizes"], ["labels", "boxes", "scores"])
        check(path, m, args)
    else:
        import sys

        sys.path.insert(0, "scripts")
        from train_gender_clf import build_model

        st = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        m = build_model(st["arch"])
        m.load_state_dict(st["state"])

        class WithSigmoid(nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, x):
                return torch.sigmoid(self.m(x))

        w = WithSigmoid(m).eval()
        args = (torch.rand(4, 3, st["size"], st["size"]),)
        path = OUT / f"{Path(a.ckpt).parent.name}.onnx"
        export(w, args, path, ["crops"], ["p_woman"], dynamic={"crops": {0: "n"}, "p_woman": {0: "n"}})
        check(path, w, args)
        # smaller variants: INT8 (weights, for CPU/WASM) and FP16 (for WebGPU)
        import onnx
        from onnxconverter_common import float16
        from onnxruntime.quantization import QuantType, quantize_dynamic

        q = path.with_name(path.stem + "_int8.onnx")
        quantize_dynamic(str(path), str(q), weight_type=QuantType.QInt8)
        # FP16: export the half-precision PyTorch model directly (the onnxconverter float16
        # pass hangs or breaks on these graphs); inputs/outputs stay float32 via casts.
        class Half(nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m.half()

            def forward(self, x):
                return torch.sigmoid(self.m(x.half()).float())

        h = path.with_name(path.stem + "_fp16.onnx")
        import copy

        export(Half(copy.deepcopy(m)).eval(), args, h, ["crops"], ["p_woman"], dynamic={"crops": {0: "n"}, "p_woman": {0: "n"}})
        for v in (q, h):
            print(f"saved {v} ({v.stat().st_size / 1e6:.1f} MB)")
            check(v, w, args)


if __name__ == "__main__":
    main()
