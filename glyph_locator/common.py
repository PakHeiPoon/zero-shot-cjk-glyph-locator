"""Shared constants, cross-platform CJK font discovery and clean glyph-template rendering.

Template font resolution order:
  1. $GLYPH_LOCATOR_FONT="path[:index]"  (or GlyphLocator(font_path=..., font_index=...))
  2. the best-ranked serif face found in standard macOS / Linux / Windows font dirs
     (Songti SC Regular > SimSong / SimSun > Noto Serif CJK SC / Source Han Serif SC > Ming faces > sans fallbacks)
Extra search dirs: $GLYPH_LOCATOR_FONT_DIRS (os.pathsep-separated).
"""
from __future__ import annotations

import logging
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PKG_DIR = Path(__file__).resolve().parent
REPO_DIR = PKG_DIR.parent  # model repo root: *.onnx, *.pt, config.json live here

W, H = 320, 100          # default (training) input resolution
CJK_RANGE = (0x4E00, 0x9FFF)
GLYPH = 40               # template / crop side in px

OS_FONT_DIRS = [
    "/System/Library/Fonts", "/System/Library/Fonts/Supplemental", "/Library/Fonts", "~/Library/Fonts",
    "/System/Library/AssetsV2/com_apple_MobileAsset_Font7",
    "/usr/share/fonts", "/usr/local/share/fonts", "~/.fonts", "~/.local/share/fonts",
    "C:/Windows/Fonts",
]

# (filename regex, face-name regex or None, scene weight, template priority (lower = better) or None)
FONT_RULES = [
    (r"^Songti\.ttc$", r"^Songti SC Regular$", 4.0, 1),
    (r"^Songti\.ttc$", r"^Songti TC Regular$", 2.0, None),
    (r"^Songti\.ttc$", r"^Songti SC Light$", 1.5, None),
    (r"^Songti\.ttc$", r"^Songti SC Bold$", 1.5, None),
    (r"^Songti\.ttc$", r"^STSong$", 2.0, None),
    (r"^SimSong\.ttc$", r"^SimSong Regular$", 3.0, 2),
    (r"^SimSong\.ttc$", r"^SimSong Bold$", 1.0, None),
    (r"(?i)^simsun\.tt[cf]$", None, 4.0, 2),
    (r"(?i)^NotoSerifCJK.*-Regular\.(ttc|ttf|otf)$", r"SC", 4.0, 3),
    (r"(?i)^NotoSerifCJK.*-(Light|Medium|SemiBold|Bold)\.(ttc|otf)$", r"SC", 1.0, None),
    (r"(?i)^SourceHanSerif.*-Regular\.(ttc|otf)$", r"SC|CN", 4.0, 3),
    (r"(?i)^(uming|FandolSong.*|mingliu|PMingLiU)\.(ttc|ttf|otf)$", None, 2.0, 5),
    (r"^LiSongPro\.ttf$", None, 1.0, None),
    (r"^STFANGSO\.ttf$", None, 1.0, None),
    (r"^Arial Unicode\.ttf$", None, 0.5, 9),
    (r"^Hiragino Sans GB\.ttc$", r"W3$", 0.5, None),
    (r"^STHeiti Light\.ttc$", r"SC", 0.4, None),
    (r"(?i)^NotoSansCJK.*-Regular\.(ttc|otf)$", r"SC", 0.5, 8),
    (r"(?i)^SourceHanSans.*-Regular\.(ttc|otf)$", r"SC|CN", 0.5, 8),
    (r"(?i)^wqy-(zenhei|microhei)\.ttc$", None, 0.4, 10),
    (r"^Kaiti\.ttc$", r"^Kaiti SC Regular$", 0.3, None),
    (r"(?i)^ukai\.ttc$", None, 0.3, None),
]


def font_spec(path, index=0):
    return {"path": str(path), "index": int(index)}


def font_dirs():
    extra = [d for d in os.environ.get("GLYPH_LOCATOR_FONT_DIRS", "").split(os.pathsep) if d]
    return [os.path.expanduser(d) for d in extra + OS_FONT_DIRS]


def _face_names(path):
    from fontTools.ttLib import TTCollection, TTFont

    if path.lower().endswith((".ttc", ".otc")):
        return [f["name"].getDebugName(4) or "" for f in TTCollection(path, lazy=True).fonts]
    return [TTFont(path, lazy=True)["name"].getDebugName(4) or ""]


@lru_cache(maxsize=1)
def discover_fonts():
    """-> list of (spec, scene_weight, template_priority), deterministic order."""
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    files = {}
    for d in font_dirs():
        if not os.path.isdir(d):
            continue
        for root, _, fs in os.walk(d):
            for fn in fs:
                if fn.lower().endswith((".ttf", ".ttc", ".otf", ".otc")):
                    files.setdefault(fn, os.path.join(root, fn))
    out, seen = [], set()
    for fre, face_re, w, prio in FONT_RULES:
        for fn in sorted(files):
            if not re.search(fre, fn):
                continue
            path = files[fn]
            try:
                names = _face_names(path)
            except Exception:
                continue
            idxs = [i for i, n in enumerate(names) if face_re is None or re.search(face_re, n)][:1]
            for i in idxs:
                if (path, i) not in seen:
                    seen.add((path, i))
                    out.append((font_spec(path, i), w, prio))
    return out


@lru_cache(maxsize=1)
def default_template_font():
    env = os.environ.get("GLYPH_LOCATOR_FONT")
    if env:
        p, _, idx = env.rpartition(":") if env.rsplit(":", 1)[-1].isdigit() else (env, "", "0")
        return font_spec(p, int(idx or 0))
    ranked = sorted([f for f in discover_fonts() if f[2] is not None], key=lambda f: f[2])
    if ranked:
        return ranked[0][0]
    raise FileNotFoundError("no CJK serif font found: install e.g. Noto Serif CJK SC, or set GLYPH_LOCATOR_FONT=path[:index]")


@lru_cache(maxsize=1)
def scene_fonts():
    out = [(s, w) for s, w, _ in discover_fonts()]
    return out or [(default_template_font(), 1.0)]


@lru_cache(maxsize=64)
def font_cmap(path: str, index: int = 0) -> frozenset:
    from fontTools.ttLib import TTCollection, TTFont

    f = TTCollection(path).fonts[index] if path.lower().endswith((".ttc", ".otc")) else TTFont(path, lazy=True)
    return frozenset(f.getBestCmap().keys())


@lru_cache(maxsize=512)
def pil_font(path: str, index: int, size: int):
    return ImageFont.truetype(path, size, index=index)


def has_glyph(ch: str, spec) -> bool:
    return ord(ch) in font_cmap(spec["path"], spec["index"])


def render_glyph_mask(ch: str, spec, size: int) -> Image.Image:
    """Tight-cropped 'L' mask of one glyph rendered at pixel size `size`."""
    f = pil_font(spec["path"], spec["index"], size)
    pad = size
    im = Image.new("L", (size * 2 + pad, size * 2 + pad), 0)
    ImageDraw.Draw(im).text((pad // 2, pad // 2), ch, font=f, fill=255)
    bb = im.getbbox()
    return im.crop(bb) if bb else Image.new("L", (1, 1), 0)


def normalize_to_square(mask: Image.Image, out: int = GLYPH, fill: float = 0.82) -> np.ndarray:
    """Fit a tight mask into fill*out keeping aspect, centered on an out x out canvas -> float32 [0,1]."""
    w, h = mask.size
    s = fill * out / max(w, h, 1)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    can = Image.new("L", (out, out), 0)
    can.paste(mask.resize((nw, nh), Image.BILINEAR), ((out - nw) // 2, (out - nh) // 2))
    return np.asarray(can, dtype=np.float32) / 255.0


@lru_cache(maxsize=8192)
def _template_cached(ch: str, path: str, index: int, out: int) -> np.ndarray:
    return normalize_to_square(render_glyph_mask(ch, {"path": path, "index": index}, 96), out)


def render_template(ch: str, spec=None, out: int = GLYPH) -> np.ndarray:
    """Clean 40x40 template (white glyph on black, float32 [0,1]). Never renders a .notdef/tofu box."""
    spec = spec or default_template_font()
    if not has_glyph(ch, spec):
        for alt, _ in scene_fonts():
            if has_glyph(ch, alt):
                spec = alt
                break
        else:
            raise ValueError(f"no installed font covers {ch!r} (U+{ord(ch):04X})")
    return _template_cached(ch, spec["path"], spec["index"], out)
