"""Zero-Shot CJK Glyph Locator: detect -> glyph-template matching -> optimal 1-to-1 assignment.

    python -m glyph_locator.infer --image scene.png --text 甲乙丙
    python -m glyph_locator.infer --image canvas600x300.png --text 甲乙丙 --native-size
    python -m glyph_locator.infer --image scene.png --text 甲乙丙 --backend torch     # uses the .pt checkpoints

By default any input is resized to 320x100 (the training resolution) and coordinates are mapped back.
--native-size runs the dynamic-shape detector at the input resolution (edge-padded to a multiple of 4).
Use it for larger canvases whose glyphs keep roughly their 20-34 px size, not for plain upscales.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from .common import REPO_DIR, H, W, default_template_font, font_spec, render_template
from .detector import decode
from .matcher import det_crop


class _OnnxBackend:
    def __init__(self, model_dir, providers=("CPUExecutionProvider",)):
        import onnxruntime as ort

        so = ort.SessionOptions()
        d = Path(model_dir)
        self.det = ort.InferenceSession(str(d / "detector.onnx"), so, providers=list(providers))
        self.ms = ort.InferenceSession(str(d / "matcher_scene.onnx"), so, providers=list(providers))
        self.mt = ort.InferenceSession(str(d / "matcher_template.onnx"), so, providers=list(providers))

    def detect(self, x):
        return self.det.run(None, {"image": x})

    def embed_scene(self, crops):
        return self.ms.run(None, {"crops": crops})[0]

    def embed_tmpl(self, t):
        return self.mt.run(None, {"templates": t})[0]


class _TorchBackend:
    def __init__(self, model_dir, device="cpu"):
        import torch

        from .detector import CenterDetector
        from .matcher import GlyphMatcher

        d = Path(model_dir)
        self.torch, self.dev = torch, torch.device(device)
        det, mat = CenterDetector(), GlyphMatcher()
        det.load_state_dict(torch.load(d / "detector_best.pt", map_location="cpu", weights_only=True)["model"])
        mat.load_state_dict(torch.load(d / "matcher_best.pt", map_location="cpu", weights_only=True)["model"])
        self.det, self.mat = det.to(self.dev).eval(), mat.to(self.dev).eval()

    def _run(self, f, x):
        with self.torch.no_grad():
            out = f(self.torch.from_numpy(x).to(self.dev))
        return [o.cpu().numpy() for o in out] if isinstance(out, tuple) else out.cpu().numpy()

    def detect(self, x):
        return self._run(self.det, x)

    def embed_scene(self, crops):
        return self._run(self.mat.scene, crops)

    def embed_tmpl(self, t):
        return self._run(self.mat.tmpl, t)


class GlyphLocator:
    """Locate the query characters `text` in an image (path, PIL image or uint8 RGB array), in query order.

    det_thresh: candidate heatmap cut (v2 default 0.5); at least len(text) candidates are always kept.
    """

    def __init__(self, model_dir=None, backend="onnx", device="cpu", font_path=None, font_index=0,
                 det_thresh=0.5, max_cands=12, native_size=False, providers=("CPUExecutionProvider",)):
        model_dir = Path(model_dir or REPO_DIR)
        self.be = _OnnxBackend(model_dir, providers) if backend == "onnx" else _TorchBackend(model_dir, device)
        self.font = font_spec(font_path, font_index) if font_path else default_template_font()
        self.det_thresh, self.max_cands, self.native_size = det_thresh, max_cands, native_size

    def preprocess(self, image):
        if isinstance(image, np.ndarray):  # uint8 HxWx3 RGB
            image = Image.fromarray(image)
        im = (image if isinstance(image, Image.Image) else Image.open(image)).convert("RGB")
        ow, oh = im.size
        if self.native_size:
            sx = sy = 1.0
            img = np.asarray(im)
            ph, pw = -oh % 4, -ow % 4
            if ph or pw:
                img = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="edge")
        else:
            sx, sy = ow / W, oh / H
            img = np.asarray(im.resize((W, H), Image.BILINEAR) if im.size != (W, H) else im)
        return img, (ow, oh), (sx, sy)

    def locate(self, image, text, n_fallback=6, return_maps=False):
        chars = list(text or "")
        if not chars:
            raise ValueError("text must contain at least one query character")
        t0 = time.perf_counter()
        img, (ow, oh), (sx, sy) = self.preprocess(image)
        x = (img.astype(np.float32) / 255.0).transpose(2, 0, 1)[None].copy()
        hm, off, wh = self.be.detect(x)
        t1 = time.perf_counter()
        cands = decode(hm[0], off[0], wh[0], thresh=self.det_thresh, k=self.max_cands, min_keep=len(chars))
        crops = np.stack([det_crop(img, c) for c in cands]).astype(np.float32).transpose(0, 3, 1, 2) / 255.0
        tm = np.stack([render_template(ch, self.font) for ch in chars])[:, None].astype(np.float32)
        t2 = time.perf_counter()
        zs = self.be.embed_scene(np.ascontiguousarray(crops))
        zt = self.be.embed_tmpl(tm)
        t3 = time.perf_counter()
        sim = zt @ zs.T                      # (len(text), N) cosine similarities
        r, c = linear_sum_assignment(-sim)   # Hungarian, 1-to-1
        assign = c[np.argsort(r)].tolist()
        logp = _log_softmax(sim * 20.0)
        conf = [float(np.exp(logp[i, j])) for i, j in enumerate(assign)]
        margins = []
        for i, j in enumerate(assign):
            others = np.delete(sim[i], j)
            margins.append(float(sim[i, j] - (others.max() if len(others) else -1)))

        def to_px(j):
            return (int(np.clip(round(cands[j]["cx"] * sx), 0, ow - 1)), int(np.clip(round(cands[j]["cy"] * sy), 0, oh - 1)))

        pts = [to_px(j) for j in assign]
        t4 = time.perf_counter()
        out = dict(
            coords=pts,
            coords_str=";".join(f"{x},{y}" for x, y in pts),
            confidences=conf,
            similarities=[float(sim[i, j]) for i, j in enumerate(assign)],
            margin=float(min(margins)),
            margins=margins,
            assignment=assign,
            candidates=[dict(c, cx=round(c["cx"], 1), cy=round(c["cy"], 1)) for c in cands],
            scale=(sx, sy),
            sim_matrix=sim.round(4).tolist(),
            fallbacks=[dict(assignment=list(p), logp=float(lp), coords=[to_px(j) for j in p])
                       for p, lp in _ranked_perms(logp, n_fallback)],
            latency_ms=dict(detect=(t1 - t0) * 1e3, crop_render=(t2 - t1) * 1e3, embed=(t3 - t2) * 1e3,
                            assign=(t4 - t3) * 1e3, total=(t4 - t0) * 1e3),
        )
        if return_maps:
            out["heatmap"] = hm[0, 0]
        return out


def _log_softmax(a):
    m = a.max(1, keepdims=True)
    return a - m - np.log(np.exp(a - m).sum(1, keepdims=True))


def _ranked_perms(logp, k):
    """Top-k injective assignments by summed per-target log-prob (exhaustive; fine for N<=12, <=4 targets)."""
    n_t, n_c = logp.shape
    if n_c < n_t:
        return []
    allp = [(p, sum(logp[i, j] for i, j in enumerate(p))) for p in itertools.permutations(range(n_c), n_t)]
    allp.sort(key=lambda t: -t[1])
    return allp[:k]


def main():
    ap = argparse.ArgumentParser(description="Zero-Shot CJK Glyph Locator")
    ap.add_argument("--image", required=True)
    ap.add_argument("--text", required=True, help="query characters, e.g. 甲乙丙")
    ap.add_argument("--model-dir", default=None, help="dir with *.onnx / *.pt (default: repo root)")
    ap.add_argument("--backend", choices=["onnx", "torch"], default="onnx")
    ap.add_argument("--device", default="cpu", help="torch backend only: cpu / cuda / mps")
    ap.add_argument("--det-thresh", type=float, default=0.5)
    ap.add_argument("--native-size", action="store_true")
    ap.add_argument("--font-path", default=None, help="template font file (.ttf/.ttc/.otf)")
    ap.add_argument("--font-index", type=int, default=0)
    a = ap.parse_args()
    loc = GlyphLocator(a.model_dir, a.backend, a.device, a.font_path, a.font_index, det_thresh=a.det_thresh,
                       native_size=a.native_size)
    res = loc.locate(a.image, a.text)
    slim = {k: res[k] for k in ("coords", "coords_str", "confidences", "similarities", "margin", "latency_ms")}
    slim["n_candidates"] = len(res["candidates"])
    print(json.dumps(slim, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
