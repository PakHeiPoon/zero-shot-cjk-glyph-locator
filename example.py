"""End-to-end demo on a freshly generated synthetic scene (or your own image).

    python example.py                                   # synthetic scene of held-out characters, ONNX Runtime CPU
    python example.py --image my.png --text 甲乙丙       # your own image + query characters
    python example.py --seed 3 --family ribbons --out demo.png
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
from PIL import Image, ImageDraw

from glyph_locator import GlyphLocator


def draw(img: Image.Image, res: dict, text: str) -> Image.Image:
    s = 3
    big = img.convert("RGB").resize((img.width * s, img.height * s), Image.LANCZOS)
    d = ImageDraw.Draw(big)
    sx, sy = res["scale"]
    for c in res["candidates"]:
        x1, y1 = (c["cx"] - c["w"] / 2) * sx * s, (c["cy"] - c["h"] / 2) * sy * s
        x2, y2 = (c["cx"] + c["w"] / 2) * sx * s, (c["cy"] + c["h"] / 2) * sy * s
        d.rectangle([x1, y1, x2, y2], outline=(255, 220, 0), width=2)
    for i, (x, y) in enumerate(res["coords"]):
        d.ellipse([x * s - 14, y * s - 14, x * s + 14, y * s + 14], outline=(255, 60, 60), width=4)
        d.text((x * s - 4, y * s - 7), str(i + 1), fill=(255, 255, 255))
    return big


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None)
    ap.add_argument("--text", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--family", default=None,
                    help="waves | lowpoly | ribbons | gradient | rays | circles | lines | light_flow")
    ap.add_argument("--native-size", action="store_true")
    ap.add_argument("--out", default="example_out.png")
    a = ap.parse_args()

    gt = None
    if a.image:
        if not a.text:
            ap.error("--text is required with --image")
        img, text = Image.open(a.image), a.text
    else:
        from glyph_locator.synth import make_scene

        arr, labels, q = make_scene(np.random.default_rng(a.seed), family=a.family)
        img = Image.fromarray(arr)
        text = "".join(labels[j]["char"] for j in q)
        gt = [(labels[j]["cx"], labels[j]["cy"]) for j in q]
        img.save("example_input.png")

    loc = GlyphLocator(backend="onnx", native_size=a.native_size)
    res = loc.locate(img, text)
    out = {"query": text, "coords": res["coords"], "similarities": [round(v, 3) for v in res["similarities"]],
           "confidences": [round(v, 3) for v in res["confidences"]], "margin": round(res["margin"], 3),
           "n_candidates": len(res["candidates"]), "latency_ms": round(res["latency_ms"]["total"], 1)}
    if gt:
        err = [math.hypot(px - gx, py - gy) for (px, py), (gx, gy) in zip(res["coords"], gt)]
        out["ground_truth"] = [(round(x, 1), round(y, 1)) for x, y in gt]
        out["error_px"] = [round(e, 2) for e in err]
        out["all_hit@10px"] = all(e <= 10 for e in err)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    draw(img, res, text).save(a.out)
    print(f"overlay -> {a.out}")


if __name__ == "__main__":
    main()
