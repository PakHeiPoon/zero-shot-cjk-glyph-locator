"""Procedural synthetic scene generator (320x100, 7 non-overlapping CJK glyphs per image).

This is the generator family the model was trained on (training drew only from the 19,096 training chars).
By default scenes here use the 1,500 *held-out* characters in `unseen_chars.txt`, which the model never saw.

    from glyph_locator.synth import make_scene
    img, labels, query_idx = make_scene(np.random.default_rng(0), family="waves")
"""
from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np
from scipy.spatial import Delaunay

from .common import PKG_DIR, H, W, font_cmap, render_glyph_mask, scene_fonts

N_CHARS = 7


@lru_cache(maxsize=None)
def unseen_chars() -> str:
    """Held-out chars (never used in training) that at least one local scene font can render."""
    chars = (PKG_DIR / "unseen_chars.txt").read_text("utf-8").strip()
    specs = [s for s, _ in scene_fonts()]
    return "".join(ch for ch in chars if any(ord(ch) in font_cmap(s["path"], s["index"]) for s in specs))


@lru_cache(maxsize=None)
def _fonts():
    fs = scene_fonts()
    return [s for s, _ in fs], np.array([w for _, w in fs], dtype=np.float64)


def pick_font(rng, ch):
    specs, w = _fonts()
    ok = np.array([ord(ch) in font_cmap(s["path"], s["index"]) for s in specs])
    p = w * ok
    return specs[rng.choice(len(specs), p=p / p.sum())]


# ----------------------------------------------------------------------------- color helpers
def rand_color(rng, lo=0, hi=255):
    return rng.uniform(lo, hi, 3)


def hsv_color(rng, s=(0.5, 1.0), v=(0.4, 1.0), h=None):
    hh = rng.uniform(0, 180) if h is None else float(h) % 180
    c = np.uint8([[[hh, rng.uniform(*s) * 255, rng.uniform(*v) * 255]]])
    return cv2.cvtColor(c, cv2.COLOR_HSV2RGB)[0, 0].astype(np.float32)


def lin_gradient(rng, h, w, colors, angle=None):
    ang = rng.uniform(0, 2 * math.pi) if angle is None else angle
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = xx * math.cos(ang) + yy * math.sin(ang)
    t = (t - t.min()) / (np.ptp(t) + 1e-6)
    k = len(colors) - 1
    seg = np.clip((t * k).astype(int), 0, k - 1)
    f = (t * k - seg)[..., None]
    c = np.stack(colors).astype(np.float32)
    return c[seg] * (1 - f) + c[seg + 1] * f


def value_noise(rng, h, w, cell):
    g = rng.uniform(-1, 1, (h // cell + 2, w // cell + 2)).astype(np.float32)
    return cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)


# ----------------------------------------------------------------------------- backgrounds
def bg_gradient(rng):
    cols = [hsv_color(rng, (0.2, 1), (0.15, 1)) for _ in range(rng.integers(2, 4))]
    img = lin_gradient(rng, H, W, cols)
    img += value_noise(rng, H, W, int(rng.integers(8, 40)))[..., None] * rng.uniform(5, 30)
    return img


def bg_waves(rng):
    """Horizontal water/scanline texture."""
    hue = rng.uniform(85, 125) if rng.random() < 0.6 else rng.uniform(0, 180)
    top, bot = hsv_color(rng, (0.6, 1), (0.25, 0.6), hue), hsv_color(rng, (0.6, 1), (0.6, 1), hue + rng.uniform(-10, 10))
    img = lin_gradient(rng, H, W, [top, bot], angle=math.pi / 2 + rng.uniform(-0.3, 0.3))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    period = rng.uniform(1.8, 5)
    wav = np.sin(2 * math.pi * yy / period + rng.uniform(0.5, 4) * np.sin(2 * math.pi * xx / rng.uniform(20, 120)
                                                                          + rng.uniform(0, 6)))
    wav += 0.5 * value_noise(rng, H, W, 6) + 0.6 * value_noise(rng, H, W, 2) * (rng.random() < 0.5)
    lum = wav[..., None] * rng.uniform(10, 40)
    img = img + lum
    # occasional white streaks / foam
    if rng.random() < 0.5:
        for _ in range(rng.integers(3, 15)):
            y, x = rng.integers(0, H), rng.integers(0, W)
            cv2.line(img, (int(x), int(y)), (int(x + rng.integers(10, 60)), int(y)), (200, 230, 255), 1)
    return img


def bg_lowpoly(rng):
    """Low-poly Delaunay triangle mosaic over a multi-stop gradient."""
    n = int(rng.integers(40, 160))
    pts = np.c_[rng.uniform(-10, W + 10, n), rng.uniform(-10, H + 10, n)]
    border = np.array([[-20, -20], [W + 20, -20], [-20, H + 20], [W + 20, H + 20]])
    pts = np.vstack([pts, border])
    tri = Delaunay(pts)
    cols = [hsv_color(rng, (0.4, 1), (0.5, 1)) for _ in range(rng.integers(2, 4))]
    grad = lin_gradient(rng, H, W, cols)
    img = np.zeros((H, W, 3), np.float32)
    jit = rng.uniform(5, 30)
    for s in tri.simplices:
        p = pts[s]
        cx, cy = np.clip(p.mean(0), [0, 0], [W - 1, H - 1]).astype(int)
        c = grad[cy, cx] + rng.normal(0, jit, 3)
        cv2.fillConvexPoly(img, np.round(p).astype(np.int32), c.tolist(), lineType=cv2.LINE_AA)
    return img


def bg_ribbons(rng):
    """Glossy dark abstract ribbons."""
    base = hsv_color(rng, (0.3, 1), (0.0, 0.15))
    img = np.ones((H, W, 3), np.float32) * base
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    hue = rng.uniform(100, 130) if rng.random() < 0.7 else rng.uniform(0, 180)
    for _ in range(rng.integers(2, 6)):
        c = hsv_color(rng, (0.2, 0.8), (0.5, 1.0), hue + rng.uniform(-15, 15))
        yc = rng.uniform(-20, H + 20) + rng.uniform(10, 60) * np.sin(2 * math.pi * xx / rng.uniform(120, 500)
                                                                       + rng.uniform(0, 6))
        yc += rng.uniform(-0.4, 0.4) * xx
        width = rng.uniform(4, 30)
        d = (yy - yc) / width
        band = np.exp(-d ** 2) * (0.5 + 0.5 * np.exp(-(d - rng.uniform(-0.8, 0.8)) ** 2 * 8))  # glossy highlight
        img += band[..., None] * c * rng.uniform(0.3, 1.0)
    return cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 2.5))


def bg_rays(rng):
    """Rainbow / blue sunburst rays from a corner or off-image point."""
    ox, oy = rng.choice([-30, W + 30, rng.uniform(0, W)]), rng.choice([-20, H + 20, rng.uniform(-40, H + 40)])
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ang = np.arctan2(yy - oy, xx - ox)
    k = rng.uniform(4, 30)
    if rng.random() < 0.6:  # rainbow
        hue = ((ang * k / (2 * math.pi) + rng.uniform(0, 1)) % 1.0) * 180
        hsv = np.stack([hue, np.full_like(hue, rng.uniform(150, 255)), np.full_like(hue, rng.uniform(180, 255))], -1)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    else:  # monochrome light-speed rays
        base = bg_gradient(rng)
        st = 0.5 + 0.5 * np.sin(ang * k * 6 + value_noise(rng, H, W, 30) * 3)
        img = base * (0.6 + 0.6 * st[..., None])
    return img


def bg_circles(rng):
    """Concentric dot spirals / polka dots / bokeh."""
    img = bg_gradient(rng) * rng.uniform(0.5, 1.0)
    mode = rng.integers(3)
    if mode == 0:  # dot spiral tunnel
        cx, cy = rng.uniform(0, W), rng.uniform(0, H)
        for r in np.arange(4, 260, rng.uniform(5, 10)):
            n = int(2 * math.pi * r / (r * 0.35 + 4)) + 6
            for t in np.linspace(0, 2 * math.pi, n, endpoint=False) + r * 0.05:
                x, y = cx + r * math.cos(t), cy + r * 0.8 * math.sin(t)
                if -20 < x < W + 20 and -20 < y < H + 20:
                    c = hsv_color(rng, (0.6, 1), (0.7, 1), (r * 0.7 + rng.uniform(-8, 8)) % 180)
                    cv2.circle(img, (int(x), int(y)), int(r * 0.15 + 2), c.tolist(), -1, cv2.LINE_AA)
    elif mode == 1:  # polka dot grid
        step, rad = rng.uniform(8, 16), rng.uniform(2, 5)
        c = hsv_color(rng, (0, 0.6), (0.2, 0.9))
        for y in np.arange(0, H + step, step):
            for x in np.arange((y / step % 2) * step / 2, W + step, step):
                cv2.circle(img, (int(x), int(y)), int(rad), c.tolist(), -1, cv2.LINE_AA)
    else:  # bokeh
        ov = img.copy()
        for _ in range(rng.integers(20, 60)):
            c = hsv_color(rng, (0.2, 0.9), (0.5, 1))
            cv2.circle(ov, (int(rng.uniform(0, W)), int(rng.uniform(0, H))), int(rng.uniform(8, 30)), c.tolist(), -1,
                       cv2.LINE_AA)
        img = cv2.GaussianBlur(img * 0.4 + ov * 0.6, (0, 0), rng.uniform(0.5, 2))
    return img


def bg_lines(rng):
    """Hex / network-node / circuit line art over a soft gradient."""
    img = bg_gradient(rng)
    if rng.random() < 0.5:
        img = img * 0.4 + 255 * 0.6 * (rng.random() < 0.5) + img * 0.0
    lc = (hsv_color(rng, (0, 0.4), (0.7, 1))).tolist()
    mode = rng.integers(3)
    if mode == 0:  # hexagons
        r = rng.uniform(10, 25)
        for cy in np.arange(-r, H + r, r * 1.5):
            for cx in np.arange(-r, W + r, r * 1.73):
                ox = (cy / (r * 1.5) % 2) * r * 0.87
                pts = np.array([[cx + ox + r * math.cos(t), cy + r * math.sin(t)] for t in np.arange(6) * math.pi / 3 + math.pi / 6])
                if rng.random() < 0.6:
                    cv2.polylines(img, [pts.astype(np.int32)], True, lc, 1, cv2.LINE_AA)
    elif mode == 1:  # network
        pts = np.c_[rng.uniform(0, W, 30), rng.uniform(0, H, 30)].astype(int)
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                if np.hypot(*(pts[i] - pts[j])) < 70:
                    cv2.line(img, tuple(map(int, pts[i])), tuple(map(int, pts[j])), lc, 1, cv2.LINE_AA)
            cv2.circle(img, tuple(map(int, pts[i])), 2, lc, -1)
    else:  # circuit traces
        for _ in range(rng.integers(20, 60)):
            x, y = int(rng.uniform(0, W)), int(rng.uniform(0, H))
            for _ in range(3):
                dx, dy = [(1, 0), (0, 1), (1, 1), (1, -1)][rng.integers(4)]
                L = int(rng.uniform(5, 30))
                cv2.line(img, (x, y), (x + dx * L, y + dy * L), lc, 1)
                x, y = x + dx * L, y + dy * L
            cv2.circle(img, (x, y), 2, lc, 1)
    return img


def bg_light_flow(rng):
    """Bright light-blue flowing translucent curves / diagonal glossy stripes."""
    if rng.random() < 0.5:
        hue = rng.uniform(95, 115) if rng.random() < 0.7 else rng.uniform(0, 180)
        img = lin_gradient(rng, H, W, [hsv_color(rng, (0.3, 0.9), (0.6, 1), hue), hsv_color(rng, (0.3, 0.9), (0.6, 1), hue)])
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        for _ in range(rng.integers(3, 8)):
            yc = rng.uniform(-30, H + 30) + rng.uniform(10, 50) * np.sin(2 * math.pi * xx / rng.uniform(150, 600) + rng.uniform(0, 6))
            d = np.abs(yy - yc)
            img += (np.exp(-(d / rng.uniform(1, 4)) ** 2) * rng.uniform(40, 120))[..., None]
        return img
    img = np.zeros((H, W, 3), np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    t = (xx * rng.uniform(0.5, 1.5) + yy) / rng.uniform(10, 40)
    hue = ((t + value_noise(rng, H, W, 40)) % 6) * 30
    hsv = np.stack([hue, np.full_like(hue, rng.uniform(100, 255)), 120 + 120 * np.abs(np.sin(t * 2))], -1)
    return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)


BG_FAMILIES = [(bg_waves, 0.13), (bg_lowpoly, 0.12), (bg_ribbons, 0.14), (bg_gradient, 0.1), (bg_rays, 0.12),
               (bg_circles, 0.13), (bg_lines, 0.12), (bg_light_flow, 0.14)]


BG_BY_NAME = {f.__name__[3:]: f for f, _ in BG_FAMILIES}  # waves, lowpoly, ribbons, gradient, rays, circles, lines, light_flow


def make_background(rng, family=None):
    fns, ps = zip(*BG_FAMILIES)
    if family is not None:
        return np.clip(BG_BY_NAME[family](rng), 0, 255)
    img = fns[rng.choice(len(fns), p=np.array(ps) / sum(ps))](rng)
    if rng.random() < 0.15:  # blend in a second family for diversity
        img2 = fns[rng.integers(len(fns))](rng)
        img = img * 0.65 + img2 * 0.35
    return np.clip(img, 0, 255)


# ----------------------------------------------------------------------------- glyph transform + fill
def glyph_mask(rng, ch, spec, size, rot=None):
    m = render_glyph_mask(ch, spec, size)
    a = np.asarray(m)
    r = rng.random()
    if r < 0.12:
        a = cv2.dilate(a, np.ones((2, 2), np.uint8))
    elif r < 0.20 and size > 26:
        a = cv2.erode(a, np.ones((2, 2), np.uint8))
    # rotation + shear via a single affine
    ang = math.radians(rng.uniform(-12, 12) if rng.random() < 0.85 else rng.uniform(-25, 25)) if rng.random() < 0.85 else 0.0
    if rot is not None:  # explicit rotation range in degrees
        ang = math.radians(rng.uniform(-rot, rot))
    sh = rng.uniform(-0.15, 0.15) if rng.random() < 0.3 else 0.0
    sx = rng.uniform(0.9, 1.1)
    h, w = a.shape
    pad = int(max(h, w) * 0.5) + 2
    a = cv2.copyMakeBorder(a, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    c = np.array([a.shape[1] / 2, a.shape[0] / 2])
    R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]]) @ np.array([[sx, sh], [0, 1]])
    M = np.c_[R, c - R @ c]
    a = cv2.warpAffine(a, M, (a.shape[1], a.shape[0]), flags=cv2.INTER_LINEAR)
    ys, xs = np.nonzero(a > 64)
    if len(xs) < 15:
        return None
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32) / 255.0


FILL_MODES = ("solid", "linear", "radial", "texture", "lowcon")


def make_fill(rng, h, w, bg_patch, bg_full, x, y, mode=None):
    local = bg_patch.reshape(-1, 3).mean(0)
    mode = mode or rng.choice(["solid", "linear", "radial", "texture", "lowcon"], p=[0.2, 0.46, 0.08, 0.13, 0.13])
    if mode == "lowcon":  # low-contrast: shift local bg luminance
        sign = 1 if local.mean() < 128 else -1
        if rng.random() < 0.25:
            sign = -sign
        c = np.clip(local + sign * rng.uniform(45, 90) + rng.normal(0, 25, 3), 0, 255)
        return np.ones((h, w, 3), np.float32) * c
    if mode == "texture":  # shifted / inverted background as fill
        sh = np.roll(bg_full, (int(rng.integers(-40, 40)), int(rng.integers(-100, 100))), (0, 1))
        p = sh[y:y + h, x:x + w].astype(np.float32)
        if rng.random() < 0.5 or np.abs(p.mean() - local.mean()) < 40:
            p = 255 - p
        return p
    c1 = hsv_color(rng, (0.4, 1), (0.45, 1))
    if mode == "solid":
        return np.ones((h, w, 3), np.float32) * c1
    c2 = hsv_color(rng, (0.4, 1), (0.45, 1))
    if mode == "linear":
        ang = math.pi / 2 + rng.uniform(-0.6, 0.6) if rng.random() < 0.6 else rng.uniform(0, 2 * math.pi)
        return lin_gradient(rng, h, w, [c1, c2], angle=ang)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot(yy - rng.uniform(0, h), xx - rng.uniform(0, w))
    t = (r / (r.max() + 1e-6))[..., None]
    return c1 * (1 - t) + c2 * t


def place_boxes(rng, sizes, gap=1):
    boxes = []
    for (h, w) in sizes:
        for _ in range(300):
            x, y = int(rng.integers(0, W - w + 1)), int(rng.integers(0, H - h + 1))
            if all(x + w + gap <= bx or bx + bw + gap <= x or y + h + gap <= by or by + bh + gap <= y
                   for bx, by, bw, bh in boxes):
                boxes.append((x, y, w, h))
                break
        else:
            return None
    return boxes


def make_scene(rng, chars_src: str | None = None, n_chars: int = N_CHARS, family=None, fill_mode=None, rot=None):
    """-> (uint8 HxWx3 image, per-char labels [dict(char,cx,cy,x1,y1,x2,y2)], 3 query indices).
    chars_src defaults to the 1,500 held-out (never trained) characters shipped in unseen_chars.txt."""
    chars_src = chars_src or unseen_chars()
    for _attempt in range(20):
        idx = rng.choice(len(chars_src), n_chars, replace=False)
        chars = [chars_src[i] for i in idx]
        base = rng.uniform(21, 32)
        masks = []
        for ch in chars:
            size = int(np.clip(base + rng.normal(0, 2.5), 20, 34))
            m = glyph_mask(rng, ch, pick_font(rng, ch), size, rot)
            masks.append(m)
        if any(m is None for m in masks):
            continue
        boxes = place_boxes(rng, [m.shape for m in masks])
        if boxes is not None:
            break
    else:
        raise RuntimeError("placement failed")
    bg = make_background(rng, family)
    img = bg.copy()
    bg_u8 = bg.astype(np.uint8)
    labels = []
    for ch, m, (x, y, w, h) in zip(chars, masks, boxes):
        patch = img[y:y + h, x:x + w]
        fill = make_fill(rng, h, w, bg[y:y + h, x:x + w], bg_u8, x, y, fill_mode)
        alpha = rng.uniform(0.55, 1.0)
        if rng.random() < 0.15:  # subtle outline / drop shadow
            sm = cv2.dilate(m, np.ones((3, 3), np.uint8)) if rng.random() < 0.5 else np.roll(m, (1, 1), (0, 1))
            sc = np.zeros(3) if rng.random() < 0.7 else np.full(3, 255.0)
            a_s = (sm * rng.uniform(0.3, 0.7))[..., None]
            patch[:] = patch * (1 - a_s) + sc * a_s
        a = (m * alpha)[..., None]
        patch[:] = patch * (1 - a) + fill * a
        ys, xs = np.nonzero(m > 0.25)
        if len(xs) == 0:
            ys, xs = np.nonzero(m > 0)
        x1, y1, x2, y2 = x + xs.min(), y + ys.min(), x + xs.max() + 1, y + ys.max() + 1
        labels.append(dict(char=ch, cx=round((x1 + x2) / 2, 2), cy=round((y1 + y2) / 2, 2),
                           x1=int(x1), y1=int(y1), x2=int(x2), y2=int(y2)))
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 0.8))
    if rng.random() < 0.5:
        img = img + rng.normal(0, rng.uniform(1, 6), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    q = rng.choice(n_chars, 3, replace=False)
    return img, labels, [int(i) for i in q]
