# Zero-Shot CJK Glyph Locator

<p align="center">
  <a href="https://huggingface.co/Pakhei/zero-shot-cjk-glyph-locator"><img src="https://img.shields.io/badge/🤗%20Model%20Weights-Hugging%20Face-yellow" alt="Hugging Face"/></a>
  <img src="https://img.shields.io/badge/ONNX%20Runtime-CPU%2017.3ms-blue" alt="ONNX CPU"/>
  <img src="https://img.shields.io/badge/CJK%20Coverage-U%2B4E00..U%2B9FFF%20(~20k)-green" alt="CJK"/>
  <img src="https://img.shields.io/badge/License-Apache--2.0-lightgrey" alt="License"/>
</p>

<p align="center">
  <img src="assets/demo.gif" alt="Zero-Shot CJK Glyph Locator animated demo" width="760"/>
</p>


![ONNX](https://img.shields.io/badge/ONNX-opset%2017-005CED?logo=onnx&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-checkpoints-EE4C2C?logo=pytorch&logoColor=white)
![Zero-Shot](https://img.shields.io/badge/zero--shot-open%20vocabulary-4F46E5)
![CJK](https://img.shields.io/badge/CJK-U%2B4E00..U%2B9FFF%20%C2%B7%20~20k-0D9488)
![License](https://img.shields.io/badge/license-Apache--2.0-D97706)

A lightweight two-stage model that finds where given Chinese characters appear in an image and returns their
centers **in query order**. A stage-A detector proposes glyph centers, and a stage-B dual encoder compares each
candidate crop with a template rendered from a standard font. Any character the font covers can be queried,
including characters that never appeared in training. The model was trained only on procedurally generated
synthetic images.

![Predictions on synthetic scenes of held-out characters](assets/hero_predictions.png)

*All six scenes are procedurally generated and use only characters held out from training. Numbered dots are
the predicted locations of the 1st, 2nd and 3rd query character.*

## Key highlights

- **Open vocabulary.** Queries are matched against rendered glyph templates instead of a fixed class head, so any of
  the ~20k CJK Unified Ideographs (U+4E00..U+9FFF) can be located without retraining.
- **Strict zero-leak evaluation.** 19,096 characters for training and 1,500 held-out
  characters for validation/test. Test scenes use only held-out characters.
- **99.4% all-3-hit @10px** and **99.73% per-character hit** on
  500 synthetic test scenes (1,500 targets), with median error 0.5 px.
- **Small and fast.** 0.48 M + 6.9 M parameters, about 29 MB of ONNX in total. End-to-end
  17.3 ms mean on ONNX Runtime CPU and 4.6 ms on PyTorch MPS (batch 1).
- **Dynamic resolution.** The detector ONNX graph has dynamic `n × 3 × h × w` input; parity with PyTorch is
  ≤ 1.1e-05 max abs diff at 320×100 and 600×300.
- **Deployable on CPU.** Runtime deps are `onnxruntime`, `numpy`, `scipy`, `opencv-python-headless`, `pillow`
  and `fonttools`. PyTorch is optional.

## Architecture

![Architecture](assets/architecture.png)

| Stage | Component | Input → output | Params | File (size) |
|---|---|---|---|---|
| A | **CenterDetector**, CenterNet-lite (dilated residual context, stride 4) | `n×3×h×w` RGB in [0,1] → heatmap `n×1×h/4×w/4`, offset `n×2×…`, size `n×2×…` | 0.48 M | `detector.onnx` (1.8 MB) |
| A' | Decoding: 3×3 peak NMS, `det_thresh=0.5`, ≤12 candidates, 10 px min distance, ≥ len(query) kept | maps → candidate centers + w×h | none | `glyph_locator/detector.py` |
| B | **Scene encoder**, ResNet-lite | `n×3×40×40` crop → 128-d, L2-normalized | 3.45 M | `matcher_scene.onnx` (13 MB) |
| B | **Template encoder**, ResNet-lite | `n×1×40×40` rendered glyph → 128-d, L2-normalized | 3.45 M | `matcher_template.onnx` (13 MB) |
| C | **Assignment**: Hungarian on the query × candidate cosine matrix | ordered points, confidence `p`, margin, ranked fallbacks | none | `glyph_locator/infer.py` |

Confidence `p` is the per-query softmax over candidates at temperature 1/20. `margin` is the cosine gap between the
assigned candidate and the runner-up; it is the most useful single signal for rejecting uncertain predictions.

## Training procedure and synthetic data

**No collected, scraped or third-party images were used to train this model.** Every training image is generated on the fly:

- **Scenes.** 320×100 canvases with 7 non-overlapping glyphs each. Backgrounds come from eight procedural families:
  water waves, low-poly Delaunay mosaics, glossy ribbons, gradient + value noise, sunburst rays, dot spirals / polka
  dots / bokeh, hex / network / circuit line art, and flowing light stripes. 15% of scenes blend two families.
- **Glyphs.** 20–34 px. Rotation is ±12° (±25° for 15% of glyphs), with shear, horizontal scale and dilate/erode.
  Fills are solid, linear or radial gradients, shifted/inverted background texture, or low-contrast; alpha is
  0.55–1.0, and 15% get an outline or drop shadow. Blur and Gaussian noise are applied per scene, and 30% of
  samples get color augmentation.
- **Fonts.** Scene glyphs are sampled from several serif CJK faces (Songti SC/TC Regular/Light/Bold, STSong, SimSong,
  LiSong, FangSong), plus a small share of sans and kai faces for robustness. Templates always come from one clean
  serif face.
- **Character split.** All template-font-covered characters in U+4E00..U+9FFF that at least 3 scene fonts also
  render are shuffled with seed 1234: **19,096 train / 1,500 held-out**.
  The held-out list ships as `glyph_locator/unseen_chars.txt`. Validation uses held-out characters [0:600] and the
  test set uses [600:1500]. Training scenes never contain a held-out character.
- **Detector.** Focal loss on a Gaussian center heatmap, plus L1 on sub-cell offsets and 0.5 × L1 on w×h.
  AdamW (lr 2e-3, wd 1e-4) with warm-up and cosine decay, batch 32. 14,789 steps (20 min, Apple-silicon GPU via MPS).
- **Matcher.** Symmetric InfoNCE (CLIP-style) between scene crops (cut around jittered ground-truth boxes) and clean
  templates, with a learnable temperature and same-character collisions masked. 64 scenes × 7 crops = 448 pairs per
  batch. AdamW (lr 1.5e-3) with cosine decay, 7,530 steps (40 min). Checkpoint selection used end-to-end all-3-hit
  on held-out validation characters.

### Training curves

![Training curves](assets/training_curves.png)

### Detector heatmap visualization

![Detector heatmaps](assets/detector_heatmap.png)

## Benchmarks and latency

![Benchmarks](assets/benchmarks.png)

**Synthetic held-out-character test**: 500 scenes × 3 queries, ONNX Runtime CPU. v1 and v2 share the
same weights. v2 raises the candidate threshold from 0.2 to 0.5 and exports the detector with dynamic H×W.

| Metric | v1 (`det_thresh=0.2`) | v2 (`det_thresh=0.5`, default) |
|---|---|---|
| All-3-hit @10 / 15 / 20 px | 99.8% / 99.8% / 99.8% | 99.4% / 99.4% / 99.4% |
| Per-char hit @20 px | 99.93% | 99.73% |
| Mean / median error | 0.63 / 0.5 px | 0.77 / 0.5 px |
| Detector recall / precision @20 px | 99.89% / 99.49% | 99.74% / 100.00% |
| Avg. candidates (7 true glyphs) | 7.03 | 6.98 |
| Latency, ONNX CPU, mean | 27.5 ms | 17.3 ms |

**Internal OOD check.** We also ran a small internal, anonymized set of 52 non-synthetic images with
verified reference points. It is not released, and none of it was used for training or tuning. On it, v1 and v2
both reach all-3-hit @10 px = 100%, with median error 0 px.
v2 cuts average candidates from 7.79 to 7.10: exactly 7 candidates in
90% of images, against 56% for v1, with
100% ground-truth candidate recall. Median latency is 17.2 ms.
Part of this set's reference points were bootstrapped from v1 predictions and then verified, so the result is a
sanity check, not an independent benchmark.

**Latency per stage** (ms, batch 1, fp32, 3 queries, Apple-silicon desktop):

| Backend | detect | crop + render | embed | assign | total |
|---|---|---|---|---|---|
| ONNX Runtime CPU, v2 | 5.56 | 0.43 | 11.16 | 0.20 | **17.3** |
| ONNX Runtime CPU, v1 | 11.47 | 0.68 | 15.02 | 0.32 | **27.5** |
| PyTorch MPS | 2.17 | 0.28 | 2.05 | 0.12 | **4.6** |

The two ONNX rows come from separate runs on the same machine, so part of their gap is run-to-run variance.
These are steady-state timings. The first call per process also scans the system font directories, which takes
about 0.2–0.3 s once.

**ONNX ↔ PyTorch parity**:
- detector max abs diff ≤ 1.1e-05 at 1×3×100×320 and 1×3×300×600 (→ 75×150 maps)
- encoders ≤ 1.8e-07
- end-to-end coordinates equal on 103/103 cases
- with `--native-size` on a 600×300 canvas, torch and ONNX give identical coordinates, within
  1 px of the 320×100 result

## Quickstart

```bash
pip install -U huggingface_hub
hf download Pakhei/zero-shot-cjk-glyph-locator --local-dir glyph-locator
cd glyph-locator && pip install -r requirements.txt
python example.py            # generates a synthetic scene of held-out characters and locates 3 of them
```

`example.py` prints the query, predicted vs. ground-truth points and per-point error, and writes
`example_input.png` / `example_out.png`. Options: `--seed N`, `--family waves|lowpoly|ribbons|gradient|rays|circles|lines|light_flow`,
or `--image your.png --text 甲乙丙` for your own image.

**CLI**

```bash
python -m glyph_locator.infer --image scene.png --text 甲乙丙                 # ONNX Runtime CPU
python -m glyph_locator.infer --image scene.png --text 甲乙丙 --backend torch # PyTorch checkpoints (needs torch)
```

**Python API**

```python
from huggingface_hub import snapshot_download
import sys

path = snapshot_download("Pakhei/zero-shot-cjk-glyph-locator")
sys.path.insert(0, path)
from glyph_locator import GlyphLocator

loc = GlyphLocator(path)                 # backend="onnx" (CPU) by default; backend="torch", device="cuda"|"mps"|"cpu"
res = loc.locate("scene.png", "甲乙丙")    # path, PIL.Image or uint8 RGB numpy array
res["coords"]        # [(x1, y1), (x2, y2), (x3, y3)] in input-image pixels, query order
res["similarities"], res["confidences"], res["margin"], res["fallbacks"][:3], res["latency_ms"]
```

**Template font.** Templates are rendered at run time from a font installed on your machine; no fonts are
redistributed. Discovery prefers Songti SC (macOS, the training template font), then SimSun, Noto Serif CJK SC,
Source Han Serif SC and Ming faces. On Linux, `apt install fonts-noto-cjk` is enough. To pin a font, set
`GLYPH_LOCATOR_FONT=/path/font.ttc:index` or pass `font_path=` / `--font-path`. A substitute serif works, with some
loss of accuracy. A character no installed font covers raises an error instead of rendering a tofu box.

## Dynamic resolution

- **Default:** the input is resized to the training size of 320×100, and points are scaled back to input pixels.
  Use this when the whole layout is scaled, for example a 640×200 render of the same scene.
- **`native_size=True` / `--native-size`:** the dynamic-shape detector runs at the input resolution. The image is
  edge-padded right/bottom to a multiple of 4, and points are clipped to the original W×H. Use this for larger
  canvases (e.g. 600×300) whose glyphs keep roughly their 20–34 px size.

```bash
python -m glyph_locator.infer --image canvas_600x300.png --text 甲乙丙 --native-size
```

## Files

| File | Description |
|---|---|
| `detector.onnx`, `matcher_scene.onnx`, `matcher_template.onnx` | ONNX opset 17 graphs (fp32) |
| `detector_best.pt`, `matcher_best.pt` | PyTorch `state_dict`s (`{"model", "step", "val"}`); load with `torch.load(..., weights_only=True)` |
| `config.json` | shapes, dynamic axes, decoding and preprocessing constants |
| `eval_summary.json` | all reported metrics |
| `glyph_locator/` | standalone inference package (+ synthetic scene generator, held-out character list) |
| `example.py`, `requirements.txt`, `SHA256SUMS`, `LICENSE` | demo, dependencies, weight checksums, license |

## Limitations, bias and responsible use

**Intended use**
- research on open-vocabulary text localization, glyph retrieval and synthetic-to-real transfer
- accessibility tooling, such as locating a named character on screen for assistive input
- document/UI analysis prototypes
- testing your own systems, or systems you are explicitly authorized to test

**Out of scope**
- Using this model to bypass CAPTCHAs, human-verification challenges, rate limits or other access controls on
  services you do not own or are not authorized to test. This may violate terms of service and law.
- Surveillance or identifying people.
- Any use where a wrong location causes harm without human review.

**Known limitations**
- **Synthetic-to-real gap.** All training data is synthetic. Real images with unfamiliar fonts (calligraphic,
  handwritten, heavy display faces), strong perspective, occlusion, dense text lines or very small or large glyphs
  (outside about 20–34 px at 320×100) are out of distribution. Accuracy there is unmeasured and likely lower.
- **Font dependence.** Matching quality depends on how close the template font is to the scene's typeface.
  Templates use one serif face, and sans or kai scene text is a minority of training data.
- **Scope of characters.** Only CJK Unified Ideographs U+4E00..U+9FFF were trained. Extension blocks, kana, hangul,
  Latin and punctuation are not supported. Simplified and traditional variants are separate code points and are
  matched only through visual similarity.
- **Scene layout.** Training scenes contain exactly 7 non-overlapping glyphs, and the detector is tuned for sparse
  layouts of a few glyphs. Queries of 1–4 characters are supported; the exhaustive fallback ranking grows quickly
  beyond that.
- **Calibration.** `p` is a softmax over the candidates in one image, not a calibrated probability. Use `margin` and
  `similarities` to reject uncertain outputs.
- **Bias.** Coverage follows font coverage. Rare characters missing from common fonts cannot be queried, and glyphs
  with near-identical visual neighbours (e.g. 己/已/巳) are the most likely confusions.

## Citation

```bibtex
@misc{zero_shot_cjk_glyph_locator_2026,
  title        = {Zero-Shot CJK Glyph Locator: Open-Vocabulary Chinese Character Localization via Glyph-Template Matching},
  author       = {Pakhei},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/Pakhei/zero-shot-cjk-glyph-locator}},
  note         = {Version 2.0}
}
```

## License

Apache-2.0 for code and weights (see `LICENSE`). Fonts used to render templates are not included; their own licenses apply.
