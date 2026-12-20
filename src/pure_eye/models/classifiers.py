"""Gender classifiers that work on a crop of one detected person (two-stage baselines).

Each classifier returns, per person, P(woman) in [0, 1], or None when it cannot
decide (e.g. a face model on a person with no visible face). The two-stage model
turns that into a detection: label = argmax, score = person_score * P(label).
A person with None becomes label `person` (detected, gender unsure).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import requests
import torch

from pure_eye.data.format import Det
from pure_eye.models.base import Model, ModelInfo

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MODELS = Path("models")


def crop(img: np.ndarray, box, pad: float = 0.05) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box[:4]
    bw, bh = x2 - x1, y2 - y1
    x1, x2 = int(max(0, x1 - pad * bw)), int(min(w, x2 + pad * bw))
    y1, y2 = int(max(0, y1 - pad * bh)), int(min(h, y2 + pad * bh))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return np.zeros((8, 8, 3), np.uint8)
    return img[y1:y2, x1:x2]


def _feat(o):
    """transformers >= 5 returns a model output object instead of a tensor."""
    return o if isinstance(o, torch.Tensor) else o.pooler_output


class SigLIP2ZeroShot:
    """Zero-shot body classifier: SigLIP 2 (Apache-2.0) with text prompts."""

    def __init__(self, ckpt: str = "google/siglip2-base-patch16-224"):
        from transformers import AutoModel, AutoProcessor

        self.proc = AutoProcessor.from_pretrained(ckpt)
        self.model = AutoModel.from_pretrained(ckpt).to(DEVICE).eval()
        prompts = {
            "man": ["a photo of a man.", "a photo of a boy.", "a photo of a male person."],
            "woman": ["a photo of a woman.", "a photo of a girl.", "a photo of a female person."],
        }
        texts = prompts["man"] + prompts["woman"]
        t = self.proc(text=texts, padding="max_length", max_length=64, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            e = _feat(self.model.get_text_features(**t))
        e = e / e.norm(dim=-1, keepdim=True)
        self.text = torch.stack([e[:3].mean(0), e[3:].mean(0)])
        self.text = self.text / self.text.norm(dim=-1, keepdim=True)
        self.scale = self.model.logit_scale.exp()
        self.ckpt = ckpt

    @torch.no_grad()
    def __call__(self, img, persons, faces):
        if not persons:
            return []
        crops = [crop(img, p) for p in persons]
        x = self.proc(images=crops, return_tensors="pt").to(DEVICE)
        e = _feat(self.model.get_image_features(**x))
        e = e / e.norm(dim=-1, keepdim=True)
        logits = self.scale * e @ self.text.T
        return torch.softmax(logits, dim=-1)[:, 1].float().cpu().tolist()


class OpenVINOCrossroad0238:
    """Intel Open Model Zoo person-attributes-recognition-crossroad-0238 (Apache-2.0)."""

    BASE = "https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/person-attributes-recognition-crossroad-0238/FP32/"

    def __init__(self):
        import openvino as ov

        d = MODELS / "openvino-0238"
        d.mkdir(parents=True, exist_ok=True)
        for ext in ("xml", "bin"):
            f = d / f"person-attributes-recognition-crossroad-0238.{ext}"
            if not f.exists():
                f.write_bytes(requests.get(self.BASE + f.name, timeout=120).content)
        core = ov.Core()
        self.model = core.compile_model(str(d / "person-attributes-recognition-crossroad-0238.xml"), "CPU")
        self.inp = self.model.input(0)
        shape = list(self.inp.shape)  # [1, 3, 160, 80]
        self.h, self.w = int(shape[2]), int(shape[3])

    def __call__(self, img, persons, faces):
        out = []
        for p in persons:
            c = cv2.cvtColor(crop(img, p, 0.0), cv2.COLOR_RGB2BGR)
            c = cv2.resize(c, (self.w, self.h)).transpose(2, 0, 1)[None].astype(np.float32)
            r = self.model([c])[self.model.output(0)].reshape(-1)
            out.append(1.0 - float(r[0]))  # r[0] = is_male
        return out


_ALLOWED_GLOBALS = {"collections OrderedDict", "torch FloatStorage", "torch LongStorage", "torch._utils _rebuild_tensor_v2"}


def _convert_legacy_checkpoint(src: Path, dst: Path) -> None:
    """FairFace ships a pre-2017 (non-zip) torch pickle that PyTorch's safe loader can't read.
    Audit every global the pickle references against a small allowlist, load once, and
    re-save in the modern format so later loads use weights_only=True."""
    import io
    import pickletools

    data = src.read_bytes()
    f, refs = io.BytesIO(data), set()
    for _ in range(5):  # legacy format = magic, protocol, sys_info, the object, storage keys
        strs = []
        for op, arg, _pos in pickletools.genops(f):
            if op.name == "GLOBAL":
                refs.add(arg)
            elif op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE"):
                strs.append(arg)
            elif op.name == "STACK_GLOBAL":
                refs.add(" ".join(strs[-2:]))
            elif op.name == "STOP":
                break
    bad = refs - _ALLOWED_GLOBALS
    if bad:
        raise RuntimeError(f"refusing to load {src}: unexpected pickle globals {bad}")
    state = torch.load(src, map_location="cpu", weights_only=False)  # audited above
    torch.save(dict(state), dst)


class FairFaceRes34:
    """Face-only classifier: FairFace ResNet-34 (CC BY 4.0). Needs a visible face."""

    GDRIVE_ID = "11y0Wi3YQf21a_VcspUV4FwqzhMcfaVAB"  # res34_fair_align_multi_7_20190809.pt

    def __init__(self, min_face: int = 12):
        import torchvision

        path = MODELS / "fairface" / "res34_fair_align_multi_7_20190809.pt"
        if not path.exists():
            import gdown

            path.parent.mkdir(parents=True, exist_ok=True)
            gdown.download(id=self.GDRIVE_ID, output=str(path), quiet=True)
        safe = path.with_suffix(".converted.pt")
        if not safe.exists():
            _convert_legacy_checkpoint(path, safe)
        m = torchvision.models.resnet34()
        m.fc = torch.nn.Linear(m.fc.in_features, 18)
        m.load_state_dict(torch.load(safe, map_location="cpu", weights_only=True))
        self.model = m.to(DEVICE).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
        self.min_face = min_face

    @torch.no_grad()
    def __call__(self, img, persons, faces):
        out: list[float | None] = [None] * len(persons)
        idx, batch = [], []
        for i, f in enumerate(faces):
            if f is None or min(f[2] - f[0], f[3] - f[1]) < self.min_face:
                continue
            c = cv2.resize(crop(img, f, 0.25), (224, 224))
            batch.append(torch.from_numpy(c).permute(2, 0, 1))
            idx.append(i)
        if batch:
            x = torch.stack(batch).float().to(DEVICE) / 255.0
            logits = self.model((x - self.mean) / self.std)[:, 7:9]  # [male, female]
            pw = torch.softmax(logits, -1)[:, 1].cpu().tolist()
            for i, p in zip(idx, pw):
                out[i] = p
        return out


class SigLIP2Probe(SigLIP2ZeroShot):
    """The distillation teacher (D-012): SigLIP 2 base image features + our logistic regression
    trained on Open Images human labels. Apache-2.0, but ~93M params: a reference, not shippable."""

    def __init__(self, head: str = "models/pure_eye/teacher_siglip2-base-patch16-224.joblib"):
        super().__init__("google/siglip2-base-patch16-224")
        import joblib

        self.head = joblib.load(head)

    @torch.no_grad()
    def __call__(self, img, persons, faces):
        if not persons:
            return []
        from PIL import Image

        crops = [Image.fromarray(crop(img, p, 0.1)) for p in persons]
        x = self.proc(images=crops, return_tensors="pt").to(DEVICE)
        e = _feat(self.model.get_image_features(**x))
        e = torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()
        return self.head.predict_proba(e)[:, 1].tolist()


class PureEyeGenderClf:
    """Our trained classifier (scripts/train_gender_clf.py). ckpt: models/pure_eye/<name>/best.pt"""

    def __init__(self, ckpt: str):
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
        from train_gender_clf import build_model, letterbox, to_tensor  # type: ignore

        st = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.model = build_model(st["arch"])
        if hasattr(self.model, "pretrained_cfg"):
            pass
        self.model.load_state_dict(st["state"])
        self.model = self.model.to(DEVICE).eval()
        self.size = st["size"]
        self.letterbox, self.to_tensor = letterbox, to_tensor

    @torch.no_grad()
    def __call__(self, img, persons, faces):
        from PIL import Image

        if not persons:
            return []
        x = torch.stack([self.to_tensor(self.letterbox(Image.fromarray(crop(img, p, 0.1)), self.size)) for p in persons])
        return torch.sigmoid(self.model(x.to(DEVICE)).float().view(-1)).cpu().tolist()


CLASSIFIERS = {
    "siglip2": (SigLIP2ZeroShot, ModelInfo("siglip2-zeroshot", "zero-shot body", "Apache-2.0", True, params_m=375)),
    "ov0238": (OpenVINOCrossroad0238, ModelInfo("openvino-0238", "body", "Apache-2.0", True, "Intel OMZ person attributes (is_male)")),
    "siglip2probe": (SigLIP2Probe, ModelInfo("siglip2-probe", "body (teacher)", "Apache-2.0", False, "too large to ship (~93M params)", params_m=93)),
    "fairface": (FairFaceRes34, ModelInfo("fairface-res34", "face", "CC BY 4.0", True, "needs a visible face (YuNet)", params_m=21.3)),
}


class TwoStage(Model):
    """Person detector + optional face detector + a crop classifier.
    Tier 1 passes cached boxes (persons/faces dicts keyed by image id); video passes live detectors."""

    def __init__(self, classifier: str, persons: dict | None, faces: dict | None, det_name: str, person_det=None, face_det=None):
        if classifier.startswith("pe="):
            ck = classifier[3:]
            self.clf = PureEyeGenderClf(f"models/pure_eye/{ck}/best.pt")
            info = ModelInfo(f"pe-{ck}", "body (ours)", "Apache-2.0", True)
        else:
            cls, info = CLASSIFIERS[classifier]
            self.clf = cls()
        self.persons, self.faces = persons, faces
        self.person_det, self.face_det = person_det, face_det
        self.needs_faces = classifier in ("fairface",)
        self.info = ModelInfo(f"{det_name}+{info.name}", info.approach, info.license, info.shippable, info.notes, info.params_m)

    def people(self, img, image_id=None):
        """[(x1, y1, x2, y2, person_score, p_woman or None)]"""
        from pure_eye.models.detectors import assign_faces

        ps = self.persons[image_id] if self.persons is not None else self.person_det(img)
        if self.needs_faces:
            fs_all = self.faces[image_id] if self.faces is not None else self.face_det(img)
            fs = assign_faces(ps, fs_all)
        else:
            fs = [None] * len(ps)
        pw = self.clf(img, ps, fs)
        return [(*p[:4], p[4], w) for p, w in zip(ps, pw)]

    def predict(self, img, image_id=None):
        dets = []
        for x1, y1, x2, y2, s, w in self.people(img, image_id):
            if w is None:
                dets.append(Det(x1, y1, x2, y2, "person", s))
            else:
                lab, conf = ("woman", w) if w >= 0.5 else ("man", 1 - w)
                dets.append(Det(x1, y1, x2, y2, lab, s * conf))
        return dets
