"""Stage A: CenterNet-lite glyph-center detector, stride 4 (3xHxW -> H/4 x W/4 maps; trained at 100x320).

The torch model is only needed for the .pt checkpoint; ONNX inference only uses `decode`.

Heads: heatmap (1, sigmoid, focal loss), offset (2, sub-cell dx,dy in [0,1)), size (2, w,h in px/32).
"""
from __future__ import annotations

import math

import numpy as np

try:  # torch is optional (ONNX Runtime path does not need it)
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None

STRIDE = 4
OH, OW = 25, 80
MEAN = None if torch is None else torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1)
STD = None if torch is None else torch.tensor([0.25, 0.25, 0.25]).view(1, 3, 1, 1)


if torch is not None:
    def cbr(ci, co, s=1, d=1):
        return nn.Sequential(nn.Conv2d(ci, co, 3, s, d, dilation=d, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True))


    class Res(nn.Module):
        def __init__(self, c, d=1):
            super().__init__()
            self.a, self.b = cbr(c, c, 1, d), nn.Sequential(nn.Conv2d(c, c, 3, 1, d, dilation=d, bias=False),
                                                            nn.BatchNorm2d(c))

        def forward(self, x):
            return F.relu(x + self.b(self.a(x)))


    class CenterDetector(nn.Module):
        def __init__(self, c=64):
            super().__init__()
            self.stem = nn.Sequential(cbr(3, 24, 2), cbr(24, 32))                       # 50x160
            self.down = nn.Sequential(cbr(32, c, 2), Res(c))                             # 25x80
            self.ctx = nn.Sequential(Res(c, 2), Res(c, 4), Res(c, 8), Res(c, 1))
            self.skip = nn.Sequential(nn.Conv2d(32, c, 1, bias=False), nn.BatchNorm2d(c))

            def head(co):
                return nn.Sequential(cbr(c, 48), nn.Conv2d(48, co, 1))

            self.hm, self.off, self.wh = head(1), head(2), head(2)
            self.hm[-1].bias.data.fill_(-2.19)

        def forward(self, x):
            """x: float [0,1] RGB (N,3,H,W), H and W divisible by 4 (trained at 100x320). Returns sigmoid heatmap,
            offset, wh (all N,C,H/4,W/4). Pure conv/pool + broadcast MEAN/STD, so ONNX export can keep H,W dynamic."""
            x = (x - MEAN.to(x.device)) / STD.to(x.device)
            s = self.stem(x)
            f = self.ctx(self.down(s))
            f = F.relu(f + self.skip(F.avg_pool2d(s, 2)))
            return torch.sigmoid(self.hm(f)), torch.sigmoid(self.off(f)), F.softplus(self.wh(f))


# ----------------------------------------------------------------------------- decoding
def decode(hm, off, wh, thresh=0.2, k=12, min_dist=10.0, min_keep=3):
    """Numpy decode for a single image (arrays shaped (1,OH,OW),(2,..),(2,..)).
    3x3 max-pool peak NMS -> top-k -> pixel-space min-distance suppression.
    Returns list of dict(cx,cy,w,h,score) sorted by score desc."""
    h = hm[0]
    oh, ow = h.shape  # 25x80 at 320x100; any (H/4, W/4) with a dynamic-shape detector
    pad = np.pad(h, 1, constant_values=-1)
    win = np.stack([pad[dy:dy + oh, dx:dx + ow] for dy in range(3) for dx in range(3)])
    peaks = (h >= win.max(0)) & (h > 0.02)
    ys, xs = np.nonzero(peaks)
    sc = h[ys, xs]
    order = np.argsort(-sc)
    out = []
    for j in order:
        y, x, s = ys[j], xs[j], float(sc[j])
        if s < thresh and len(out) >= min_keep:
            break
        cx, cy = (x + off[0, y, x]) * STRIDE, (y + off[1, y, x]) * STRIDE
        if any(math.hypot(cx - o["cx"], cy - o["cy"]) < min_dist for o in out):
            continue
        out.append(dict(cx=float(cx), cy=float(cy), w=float(wh[0, y, x] * 32), h=float(wh[1, y, x] * 32), score=s))
        if len(out) >= k:
            break
    return out
