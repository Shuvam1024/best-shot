# best-shot

**Burst-Shot "Best Frame" & Micro-Expression Ranker. Shoot 15 frames of a group, keep the one where everyone's eyes are open.**

Casual photographers fire a burst at a group photo, a kid on a swing or a dog mid-jump and come home with fifteen near-identical frames: one blinking, one mid-word, one smeared by shake, one with a head cut off. best-shot groups those near-duplicates automatically and picks the single best frame of each burst, then tells you in plain words why every other frame lost ("1/3 blinking", "someone is caught mid-word", "directional motion blur").

Formerly `burstpick`: the `burstpick` command still works in 0.2 and prints a notice; it will be removed in the next release. Sidecars and preference models written by `burstpick` are read and migrated.

It runs locally, needs only NumPy and Pillow, and writes its verdicts into a self-contained HTML contact sheet and Lightroom / darktable sidecars.

[![CI](https://github.com/Shuvam1024/best-shot/actions/workflows/ci.yml/badge.svg)](https://github.com/Shuvam1024/best-shot/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

![One group burst, ranked best to worst](docs/assets/group_burst_ranking.png)

## Results

Measured by `best-shot benchmark` against per-frame ground truth (numbers from [`docs/assets/benchmark.json`](docs/assets/benchmark.json); see [Benchmarks](#benchmarks) for how the test shoots are built).

| Group and moving-subject bursts (12 bursts, 96 frames, 224 faces) | naive sharpness | best-shot without faces | **best-shot** |
|---|---|---|---|
| Picks the true best frame of the burst | 17% | 33% | **100%** |

| Detector | Result |
|---|---|
| Face detection | precision **1.00**, recall **0.98** (F1 0.99) |
| Blink detection (per face) | precision **1.00**, recall **1.00** |
| Eye state, open / half-open / closed (211 frontal faces) | **98%** accurate; open eyes score 1.00 on average, blinks 0.04 |
| Mid-word mouth detection | precision **1.00**, recall **1.00** |
| Half-blink, per face / per burst | recall 0.60 from one frame alone, **90%** once the person's own baseline across the burst is used |
| Motion-blur ranking (blurred vs clean frames of the same burst) | AUC **1.000** |

| Scenery and portrait bursts (54 frames, 10 bursts) | naive Laplacian | **best-shot** |
|---|---|---|
| In-focus frame beats a back-focused one (24 scenes) | 0% | **100%** |
| Picks the true best frame of a burst | 30% | **100%** |
| Bursts recovered exactly (adjusted Rand index) | n/a | **1.000** |

![Detector accuracy](docs/assets/detector_accuracy_benchmark.png)

## How it ranks a burst

1. **Group near-duplicates.** Capture-time windows plus perceptual hashing (dHash / pHash) and an image embedding (a fast built-in spectral embedding, or torchvision / OpenCLIP when installed) are linked with union-find, then split again with average linkage so a reframed shot in the same second becomes its own group.
2. **Find every face.** A pluggable detector finds each face and localises its eyes, brows and mouth. With the `detect` extra that is YuNet plus the MediaPipe Face Landmarker (trained blink and expression scores); without it, a pure-NumPy heuristic (skin chroma in YCbCr, connected components, an elliptical head model and facial-feature evidence).
3. **Eyes open or blinking?** Three cues per eye, each robust to a different failure: the Eye Aspect Ratio (Soukupová & Čech, 2016) from six eyelid landmarks, the eyelid aperture measured from the eye mask, and iris / sclera contrast. The *worst* person decides a group frame, so one blink sinks it.
4. **Is the expression natural?** Lip-corner lift, left/right symmetry, mouth opening (open without a smile is the classic mid-sentence face; open with a symmetric lift is a laugh), brow tension, squint balance and head pose, each turned into a readable reason.
5. **Burst-relative micro-expressions.** Faces are tracked across the burst by position (no recognition). Each person's median eye openness and mouth opening form a personal baseline, so a half-blink or a passing mid-word mouth is judged against *that* person, not against a global threshold. The tracker also reports the frame each person looks best in (a composite hint).
6. **Motion blur.** Directional gradient energy at 0, 45, 90 and 135 degrees is compared against the burst median: defocus lowers every direction together, motion blur removes one. A frame only counts as smeared if it actually lost energy along that direction, so a single crisp frame in a mostly soft burst is never mistaken for motion. Singles fall back to structure-tensor anisotropy.
7. **Composition.** A rule-of-thirds score anchored on the faces (power points, headroom, cropped faces) blended with a saliency-based subject model for frames without people. Subject sharpness is measured where the subject is, so creamy bokeh is not punished.
8. **Pick and explain.** Sub-scores (sharpness, eyes, expression, composition, exposure, colour) are fused, hard defects become gates, each frame gets pick / maybe / reject, a 1-5 star rating and reasons, and MMR (maximal marginal relevance) builds a portfolio that is good *and* varied.

~~~mermaid
flowchart LR
    A[Folder or video] --> B[Ingest: EXIF, content hash, ffmpeg shots]
    B --> C{SQLite cache}
    C -->|miss| D[Quality: focus map, subject map, motion, exposure, composition]
    C -->|miss| F[Faces: detect, eyes, expression]
    C -->|miss| E[Embedding + pHash/dHash]
    E --> G[Burst + near-duplicate clustering]
    D --> H[Selector]
    F --> P[People: per-person burst baselines]
    P --> H
    G --> H
    T[Your taste model] --> H
    H --> I[Best frame per burst, reasons, ratings, MMR portfolio]
    I --> J[gallery.html, report.json, XMP sidecars, video stills]
~~~

The full design, including the detector maths, cache schema and trade-offs, is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Contact sheet

Every run writes one self-contained `gallery.html` (no server, no network). Each burst is a row, best frame first. Face boxes are coloured by eye state (green open, amber half-open, red blinking), and every card shows chips such as **3/3 eyes open** or **1/3 blinking**, the expression score and the motion-blur score. Toggle the **Faces** overlay (B), the **rule-of-thirds grid** (G) or the focus heatmap (H), compare a frame with the burst's best (C), and cull from the keyboard (P / X / U, 0-5, arrows). The side panel lists every person's eye openness, expression and face sharpness.

![best-shot contact sheet](docs/assets/gallery_screenshot.png)

## Quickstart

~~~bash
git clone https://github.com/Shuvam1024/best-shot.git
cd best-shot
python -m pip install -e ".[detect]"   # or plain "." for the dependency-free heuristic

# render a shoot with group bursts, blinks and mid-word mouths (with ground truth), then rank it
best-shot demo -o best-shot-demo
open best-shot-demo/people.html      # group bursts; press ? for shortcuts
~~~

Requires Python 3.11+. ffmpeg is needed only for video.

### Detection: trained models or the built-in heuristic

| Install | Faces and eyes | Animals |
|---|---|---|
| `pip install best-shot[detect]` | YuNet finds faces, including small and turned ones in groups; the MediaPipe Face Landmarker reads 478 landmarks and trained blink, smile and jaw scores from each face | EfficientDet-Lite0 (COCO animal classes) |
| `pip install best-shot` | built-in NumPy heuristic (frontal and three-quarter faces at a reasonable size) | none: sets without faces are judged as scenes |

`--faces auto` (the default) uses the trained detector whenever the `detect` extra is installed and otherwise falls back to the heuristic, printing a one-line hint to install the extra. The model files (YuNet 0.23 MB, MIT; Face Landmarker 3.8 MB and EfficientDet-Lite0 7.3 MB float16, Apache-2.0) are downloaded on first use into `$BEST_SHOT_MODELS` or the user cache and checked against pinned SHA-256 hashes; `best-shot models fetch` downloads them ahead of time for offline use, and `best-shot models list` shows what is present.

## Usage

~~~bash
# Rank every burst in a folder and open the contact sheet
best-shot cull ~/Pictures/2026-12-20-family -o cull-out

# Landscapes or products: skip face analysis
best-shot cull ~/Pictures/hike --no-faces

# Force a face backend (default: auto)
best-shot cull ~/Pictures/party --faces landmarker   # or lightweight, opencv, mediapipe

# Download the detector models ahead of time
best-shot models fetch

# Write ratings, colour labels and keywords next to the photos (preview first)
best-shot cull ~/Pictures/shoot --xmp --dry-run
best-shot cull ~/Pictures/shoot --xmp --xmp-style lightroom

# Group with CLIP embeddings and add a CLIP aesthetic score
best-shot cull ~/Pictures/shoot --embedding clip:ViT-B-32 --clip-aesthetic

# Best frame of each shot in a video, exported as full-resolution stills
best-shot video clip.mp4 -o clip-out --fps 4

# Teach it your taste: fix picks in the gallery, press E to export picks.json, then
best-shot train-prefs picks.json -o prefs.json
best-shot cull ~/Pictures/next-shoot --prefs prefs.json

# Reproduce every number and figure in this README
best-shot benchmark -o docs/assets
~~~

Every run writes `report.json` with all scores, per-face eye and expression measurements, groups and reasons. `--json` prints it to stdout for scripting.

### More features

- **Learns your taste.** `best-shot train-prefs` fits an L2 logistic model on your keep / reject labels plus within-burst pairwise comparisons, including the people features, and explains it in plain words ("You favor everyone's eyes wide open").
- **Non-destructive XMP sidecars** for darktable (`IMG_0001.jpg.xmp`) and Lightroom Classic (`IMG_0001.xmp`, for RAW+JPEG shoots): rating, colour label and keywords, merged into existing sidecars with a `.xmp.bak` backup.
- **Video.** ffmpeg decode, shot detection and the same ranking per shot.
- **Fast re-runs.** Features, faces and embeddings are cached in a content-addressed SQLite store (WAL, no pickle), so re-ranking with new settings is about 75x faster than the first pass.

### Optional extras

~~~bash
pip install -e ".[detect]"     # trained face, blink and animal detection (recommended)
pip install -e ".[opencv]"     # OpenCV Haar / YuNet face boxes only
pip install -e ".[mediapipe]"  # same packages as detect (kept for older install commands)
pip install -e ".[clip]"       # OpenCLIP embeddings + aesthetic score
pip install -e ".[torch]"      # torchvision embeddings
pip install -e ".[figures]"    # matplotlib, for benchmark figures
pip install -e ".[dev]"        # tests, ruff, mypy
~~~

## Benchmarks

Real burst datasets with per-frame, per-face ground truth (who blinked, who was mid-word, which frame is the keeper) are rare and not redistributable, so best-shot ships a procedural shoot generator (`best_shot.synth`). Group bursts put two to four people with varied skin tones, hair and eye colours in front of a bokeh background; each burst has exactly one keeper (everyone's eyes open, natural expressions, sharp, well framed) and every other frame carries one controlled flaw: a blink, a half-blink, a mid-word mouth, a turned head, camera shake, missed focus or weak framing. Moving-subject bursts drift a single person across the frame. Scenery bursts use layered portraits, macro and landscapes with physically motivated disk-kernel defocus, motion blur, sensor noise and exposure errors.

![Throughput and cache benchmark](docs/assets/throughput_and_cache_benchmark.png)

- **Group bursts:** best-shot picks the keeper in all 12 bursts. Ranking the same frames by sharpness alone finds it in 2 of 12, and best-shot with face analysis turned off in 4 of 12, because a sharp frame with a blink still looks like a great photo to a sharpness metric.
- **Explanations:** the injected flaw appears in the frame's reasons for 100% of blinks, mid-word mouths, turned heads and soft frames, 94% of badly framed frames, 90% of half-blinks and 82% of shaken frames.
- **Speed (8 threads, shared machine):** about 20 img/s on 768x512 frames with face analysis, about 1,500 img/s on a cached re-run. A 12 s 1280x720 clip becomes 4 shots and 4 best stills in 0.76 s.

These are controlled tests: they prove each mechanism against exact ground truth, but they are an upper bound on accuracy with real faces, real lighting and real crowds. Numbers vary with CPU.

![Bokeh-aware sharpness vs naive Laplacian](docs/assets/bokeh_vs_naive_sharpness.png)

One scenery burst from the culling benchmark, ranked best to worst, with the focus heatmap and the reason each rejected frame lost:

![Scenery burst contact sheet](docs/assets/burst_culling_contact_sheet.png)

## Repository layout

| Path | What's there |
|---|---|
| [`src/best_shot/`](src/best_shot) | The library and CLI. Pipeline: `ingest.py`, `cache.py`, `quality.py`, `embeddings.py`, `cluster.py`, `selector.py`. People: `faces.py`, `eyes.py`, `expression.py`, `people.py`. Outputs: `gallery.py` (with the [`gallery.html`](src/best_shot/assets/gallery.html) template), `xmp.py`, `preference.py`. Also `synth.py` (test shoots) and `viz.py` (benchmark figures) |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Design reference: detector maths, clustering, ranking rules, cache schema and trade-offs |
| [`docs/assets/`](docs/assets) | Figures and [`benchmark.json`](docs/assets/benchmark.json) behind the numbers in this README, regenerated by `best-shot benchmark` |
| [`tests/`](tests) | Tests for detection, eyes, expressions, motion, clustering, selection, XMP, the gallery, video and the CLI |

## Development

~~~bash
python -m pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy src && pytest -q
~~~

The suite covers face detection and landmark localisation, eye-open and blink calibration across skin tones, expression scoring, motion-blur estimation, burst-relative people tracking, image ops, EXIF and video ingest, the cache, clustering, the preference model, selection rules, XMP round-trips, the gallery, the CLI and the benchmarks. CI runs on Python 3.11 and 3.12 with ffmpeg and finishes with an end-to-end demo whose contact sheets are uploaded as an artifact.

## Limitations

- Without the `detect` extra, faces come from a lightweight, dependency-free heuristic tuned for frontal and three-quarter faces at a reasonable size. It misses small faces in crowds and strong profiles; install `best-shot[detect]` for real photos.
- The synthetic benchmarks below measure that heuristic on generated faces. They are not a measure of accuracy on real photos.
- Expression "naturalness" is interpretable geometry (lift, symmetry, opening, brows, squint), not a learned emotion classifier; it catches the failures that ruin group photos, not subtle taste.
- RAW files are not decoded (JPEG, PNG, TIFF, WebP and BMP are). For RAW workflows, rank the camera JPEGs of a RAW+JPEG shoot; Lightroom-style sidecars share the RAW's basename.

## Upgrading from burstpick

The project was renamed from burstpick. The `burstpick` command still works for this release and prints a notice; use `best-shot` (or `python -m best_shot`) instead. The `burstpick` Python module is gone. Two things start fresh after the rename:

- **Cache.** Features now live in `~/.cache/best-shot/cache.sqlite` (or `$XDG_CACHE_HOME/best-shot`). The old `~/.cache/burstpick` folder is not read; the first run rebuilds the cache, and the old folder can be deleted.
- **Gallery picks.** Ratings made in an old `gallery.html` are stored in the browser under the old name and do not carry over to a regenerated gallery.

XMP sidecars and saved preference models written by burstpick are still read and updated in place.

## License

[MIT](LICENSE) (c) 2026 Shuvam Mukherjee
