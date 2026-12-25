"""Stage B: zero-shot glyph-template dual encoder.

scene encoder:    RGB crop (N,3,40,40)  -> 128-d L2-normalized
template encoder: clean glyph (N,1,40,40) -> 128-d L2-normalized
Trained with symmetric InfoNCE (CLIP-style) and a learnable logit scale.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

try:  # torch is optional (ONNX Runtime path does not need it)
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None

from .common import GLYPH

EMB = 128


if torch is not None:
    class Block(nn.Module):
        def __init__(self, ci, co, s):
            super().__init__()
            self.c1 = nn.Conv2d(ci, co, 3, s, 1, bias=False)
            self.b1 = nn.BatchNorm2d(co)
            self.c2 = nn.Conv2d(co, co, 3, 1, 1, bias=False)
            self.b2 = nn.BatchNorm2d(co)
            self.sc = None if (ci == co and s == 1) else nn.Sequential(nn.Conv2d(ci, co, 1, s, bias=False), nn.BatchNorm2d(co))

        def forward(self, x):
            y = self.b2(self.c2(F.relu(self.b1(self.c1(x)))))
            return F.relu(y + (x if self.sc is None else self.sc(x)))


    class Encoder(nn.Module):
        def __init__(self, cin, widths=(32, 48, 96, 192)):
            super().__init__()
            self.stem = nn.Sequential(nn.Conv2d(cin, widths[0], 3, 1, 1, bias=False), nn.BatchNorm2d(widths[0]), nn.ReLU(True))
            layers, c = [], widths[0]
            for i, w in enumerate(widths[1:]):
                layers += [Block(c, w, 2), Block(w, w, 1)]
                c = w
            self.body = nn.Sequential(*layers)  # 40 -> 5
            side = GLYPH // 8
            self.fc = nn.Sequential(nn.Flatten(), nn.Linear(c * side * side, 384), nn.ReLU(True), nn.Linear(384, EMB))

        def forward(self, x):
            x = (x - 0.5) / 0.25
            return F.normalize(self.fc(self.body(self.stem(x))), dim=-1)


    class GlyphMatcher(nn.Module):
        def __init__(self):
            super().__init__()
            self.scene = Encoder(3)
            self.tmpl = Encoder(1)
            self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

        def forward(self, crops, templates):
            return self.scene(crops), self.tmpl(templates)


# ----------------------------------------------------------------------------- cropping
def crop_square(img: np.ndarray, cx: float, cy: float, side: float, out: int = GLYPH) -> np.ndarray:
    """Square crop centered at (cx,cy) via affine warp (border reflect). img uint8 HxWx3 -> uint8 out x out x 3."""
    s = out / max(side, 4.0)
    M = np.array([[s, 0, out / 2 - s * cx], [0, s, out / 2 - s * cy]], np.float32)
    return cv2.warpAffine(img, M, (out, out), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


CROP_SCALE = 1.25  # inference crop side = CROP_SCALE * max(w,h)


def det_crop(img, c):
    side = CROP_SCALE * max(c["w"], c["h"], 16.0)
    return crop_square(img, c["cx"], c["cy"], side)
