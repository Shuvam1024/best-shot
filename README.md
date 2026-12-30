# Tiebreak

**Pick the best frame from any set of similar photos, and say in plain English why the others lost.**

You shoot ten frames of the same moment: a group photo, a dog mid-jump, a sunset. One has a blink, one is soft, one is a little darker, one has a bystander walking in. Tiebreak groups the near-duplicates, keeps one frame per set, and gives every frame a one-line reason (in the contact sheet and `report.json`):

~~~text
IMG_0412.jpg   Kept: everyone's eyes are open; the sharpest frame in the set
  IMG_0413.jpg   Lost to IMG_0412.jpg: someone is blinking
  IMG_0414.jpg   Lost to IMG_0412.jpg: softer than the keeper; darker than the keeper
  IMG_0415.jpg   Lost to IMG_0412.jpg: near-identical to the chosen frame. A close call: the runner-up is nearly as good
~~~

It works on people, animals and scenes, runs locally, and every set gets a keeper, even a backlit or all-soft one ("the strongest of a weak set", with its remaining flaws listed). The package and command are `best-shot`.

[![CI](https://github.com/Shuvam1024/best-shot/actions/workflows/ci.yml/badge.svg)](https://github.com/Shuvam1024/best-shot/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

![A synthetic group burst ranked best to worst, with the reason each frame lost](docs/assets/group_burst_ranking.png)

## How well it works on real photos

There is no public dataset of real bursts labelled with which frame people prefer, and preference labels need several blind raters, so Tiebreak is measured on what can be checked without them. `best-shot eval` turns each real photo into a set: the original plus four copies, each with one visible defect (defocus, motion blur, under- or over-exposure, sensor noise, or heavy JPEG compression). The original should be kept, and each copy's reason should name its defect.

| Photos | Sets | Kept the original | Sharpest frame | Random | Original beats each copy |
|---|---|---|---|---|---|
| Held-out: phone and camera photos never used for tuning (iPhone, Samsung, Huawei, vivo; Sony, Nikon, Canon, Fujifilm) | 17 | **59%** (95% CI 35–82%) | 18% | 20% | **87%** |
| Second held-out set (bursts and Creative Commons photos)¹ | 21 | **71%** (52–90%) | 43% | 20% | 83% |
| Development set, used for tuning | 12 | 67% (42–92%) | 42% | 20% | 92% |

¹ Checked once during development. That check exposed a bug (grain was judged in absolute terms, so a darker copy made the original look noisy), which was fixed, so this set is no longer fully independent. The first row is the clean number.

How often the losing copy's reason names its defect on the clean held-out set (for noise and JPEG, a reason saying the copy is softer also counts): defocus 100%, motion blur 100%, heavy JPEG 100%, overexposure 92%, noise 73%, underexposure 62%.

What the misses look like, on the clean held-out set: 5 of the 7 are exposure copies. A brighter copy of a sunset or a dusk sky, or a darker copy of a sunny portrait, can look about as good as the original; a washed-out copy of a landscape with a bright sky cannot, and Tiebreak still kept it. The other 2 are noisy copies of busy scenes (a sunset over foliage, a crowd of runners) where grain hides in the detail. `best-shot eval` writes these to `misses.jpg` so you can judge them yourself.

The same release is also run on 20 real handheld and video bursts and 13 sets of Creative Commons photos, and the picks are checked by eye. That check is not a score, but it caught the issues fixed in this release: a distant bystander's face making a frame "caught mid-word", and reasons repeating each other.

Run the same test on your own photos (everything stays on your machine):

~~~bash
best-shot eval ~/Pictures/some-photos --out eval-out   # metrics.json, misses.jpg
~~~

## Install

Tiebreak is not on PyPI yet. Install a tagged release from GitHub:

~~~bash
pip install "best-shot[detect,heic] @ git+https://github.com/Shuvam1024/best-shot@v0.3.0"
~~~

Requires Python 3.11+. ffmpeg is needed only for video. The core needs only NumPy and Pillow; the extras add:

| Extra | Adds |
|---|---|
| `detect` (recommended) | Trained face, blink and animal detection (YuNet, MediaPipe Face Landmarker, EfficientDet-Lite0) |
| `heic` | HEIC/HEIF photos from phones (pillow-heif). Without it, HEIC files are skipped with an install hint |
| `clip`, `torch` | OpenCLIP or torchvision embeddings for grouping, and a CLIP aesthetic score |
| `opencv` | OpenCV face boxes only |
| `figures` | matplotlib, for the benchmark figures |
| `dev` | tests, ruff, mypy |

### Detection: trained models or the built-in heuristic

| Install | Faces and eyes | Animals |
|---|---|---|
| `pip install best-shot[detect]` | YuNet finds faces, including small and turned ones in groups; the MediaPipe Face Landmarker reads 478 landmarks and trained blink, smile and jaw scores from each face | EfficientDet-Lite0 (COCO animal classes) |
| `pip install best-shot` | built-in NumPy heuristic (frontal and three-quarter faces at a reasonable size) | none: sets without faces are judged as scenes |

`--faces auto` (the default) uses the trained detector whenever the `detect` extra is installed and otherwise falls back to the heuristic, printing a one-line hint to install the extra. The model files (YuNet 0.23 MB, MIT; Face Landmarker 3.8 MB and EfficientDet-Lite0 7.3 MB float16, Apache-2.0) are downloaded on first use into `$BEST_SHOT_MODELS` or the user cache and checked against pinned SHA-256 hashes; `best-shot models fetch` downloads them ahead of time for offline use, and `best-shot models list` shows what is present.

## Usage

~~~bash
# Keep the best frame of every set in a folder and open the contact sheet
best-shot cull ~/Pictures/2026-12-20-family -o cull-out

# Landscapes or products: skip face analysis
best-shot cull ~/Pictures/hike --no-faces

# Write ratings, colour labels and keywords next to the photos (preview first)
best-shot cull ~/Pictures/shoot --xmp --dry-run
best-shot cull ~/Pictures/shoot --xmp --xmp-style lightroom

# Measure it on your own photos
best-shot eval ~/Pictures/some-photos --out eval-out

# Best frame of each shot in a video, exported as full-resolution stills
best-shot video clip.mp4 -o clip-out --fps 4

# Teach it your taste: fix picks in the gallery, press E to export picks.json, then
best-shot train-prefs picks.json -o prefs.json
best-shot cull ~/Pictures/next-shoot --prefs prefs.json

# Download the detector models ahead of time, for offline use
best-shot models fetch
~~~

The terminal lists the best frame of each set with its reason. Every run also writes `report.json` with all scores, per-face measurements, sets and reasons: each frame has `best`, a plain-English `why`, and `close_to` (the frame id it nearly tied with). `--json` prints the report to stdout for scripting.

### More features

- **Learns your taste.** `best-shot train-prefs` fits an L2 logistic model on your keep / reject labels plus within-burst pairwise comparisons, including the people features, and explains it in plain words ("You favor everyone's eyes wide open").
- **Non-destructive XMP sidecars** for darktable (`IMG_0001.jpg.xmp`) and Lightroom Classic (`IMG_0001.xmp`, for RAW+JPEG shoots): rating, colour label and keywords, merged into existing sidecars with a `.xmp.bak` backup.
- **Video.** ffmpeg decode, shot detection and the same ranking per shot.
- **Fast re-runs.** Features, faces and embeddings are cached in a content-addressed SQLite store (WAL, no pickle), so re-ranking with new settings is about 75x faster than the first pass.

## How it picks

1. **Sort each set.** Every frame is read as people, animal or scene, and the set takes the majority. People sets are judged on faces, eyes and expressions; animal sets on the animal's focus and whether it is cut by the frame edge; scene sets on focus, exposure, composition and horizon tilt.
2. **Judge each set on its own terms.** Scores are compared within the set, not against a fixed bar: a frame loses for being softer, darker, grainier or more tilted *than the others*, so a burst shot at one ISO or one exposure is never penalised for it.
3. **Always keep one.** If no frame clears the bar, the strongest is kept as "the strongest of a weak set". With no clear winner, a frame without a hard defect (blur, blown or crushed exposure) is preferred over a higher-scoring one that has one.
4. **Say why, honestly.** Reasons come from one fixed vocabulary. A loser's line names only what the keeper did better (flaws they share are left out), a keeper lists its own remaining flaws, and a close call is marked as one.
5. **Know what it can't see.** Faces too small, in profile or behind dark glasses get "eyes unknown" instead of a guessed blink. For faces too small to read, the mouth and head turn don't count either.

The detectors underneath:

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

The full design, including the detector maths, cache schema and trade-offs, is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Notes for running the same pipeline in a browser are in [docs/BROWSER_PORT.md](docs/BROWSER_PORT.md).

## Contact sheet

Every run writes one self-contained `gallery.html` (no server, no network). Each burst is a row, best frame first. Face boxes are coloured by eye state (green open, amber half-open, red blinking), and every card shows chips such as **3/3 eyes open** or **1/3 blinking**, the expression score and the motion-blur score. Toggle the **Faces** overlay (B), the **rule-of-thirds grid** (G) or the focus heatmap (H), compare a frame with the burst's best (C), and cull from the keyboard (P / X / U, 0-5, arrows). The side panel lists every person's eye openness, expression and face sharpness.

![best-shot contact sheet](docs/assets/gallery_screenshot.png)

## Synthetic benchmarks

These measure each mechanism against exact ground truth on generated shoots. They show the mechanisms work, not how often Tiebreak is right on real photos; for that, see [the real-photo numbers](#how-well-it-works-on-real-photos). Numbers come from [`docs/assets/benchmark.json`](docs/assets/benchmark.json) and `best-shot benchmark` reproduces them; they measure the dependency-free heuristic detector.

Real burst datasets with per-frame, per-face ground truth (who blinked, who was mid-word, which frame is the keeper) are rare and not redistributable, so best-shot ships a procedural shoot generator (`best_shot.synth`). Group bursts put two to four people with varied skin tones, hair and eye colours in front of a bokeh background; each burst has exactly one keeper (everyone's eyes open, natural expressions, sharp, well framed) and every other frame carries one controlled flaw: a blink, a half-blink, a mid-word mouth, a turned head, camera shake, missed focus or weak framing. Moving-subject bursts drift a single person across the frame. Scenery bursts use layered portraits, macro and landscapes with physically motivated disk-kernel defocus, motion blur, sensor noise and exposure errors.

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

![Throughput and cache benchmark](docs/assets/throughput_and_cache_benchmark.png)

![Bokeh-aware sharpness vs naive Laplacian](docs/assets/bokeh_vs_naive_sharpness.png)

## Repository layout

| Path | What's there |
|---|---|
| [`src/best_shot/`](src/best_shot) | The library and CLI. Pipeline: `ingest.py`, `cache.py`, `quality.py`, `embeddings.py`, `cluster.py`, `pipeline.py`. Judging a set: `selector.py` (ranking), `objective.py` (horizon, region focus, edge cuts, JPEG quality), `reasons.py` (the reason vocabulary). Detection: `models.py` (pinned model files), `faces.py`, `eyes.py`, `expression.py`, `people.py`, `objects.py`. Outputs: `gallery.py`, `xmp.py`, `preference.py`. Measurement: `evaluate.py` (`best-shot eval`), `synth.py` (test shoots), `viz.py` (figures) |
| [`docs/`](docs) | [ARCHITECTURE.md](docs/ARCHITECTURE.md) (design reference), [BROWSER_PORT.md](docs/BROWSER_PORT.md) (running it client-side), and the figures behind this README |
| [`tests/`](tests) | Unit and end-to-end tests; the real-photo tests run only when local photo folders are configured |
| [`CHANGELOG.md`](CHANGELOG.md) | What changed in each release |

## Development

~~~bash
python -m pip install -e ".[dev,detect]"
ruff check . && ruff format --check . && mypy --strict src && pytest -q
~~~

CI runs on Python 3.11 and 3.12 with ffmpeg and finishes with an end-to-end demo whose contact sheets are uploaded as an artifact.

## Limitations

- The real-photo test uses constructed defects, not human preference between natural frames. It shows Tiebreak avoids clear damage; it does not show it shares your taste between two good frames. Blind multi-rater labels would measure that, and do not exist yet.
- Exposure is the weakest call: a darker copy of a backlit photo or a brighter copy of a night scene is sometimes kept.
- Expression "naturalness" is interpretable geometry (lift, symmetry, opening, brows, squint), not a learned emotion classifier. A big laugh can read as "caught mid-word".
- Without the `detect` extra, faces come from a dependency-free heuristic that misses small faces and strong profiles, and animals are not detected.
- RAW files are not decoded. For RAW+JPEG shoots, rank the camera JPEGs; Lightroom-style sidecars share the RAW's basename.
- MediaPipe prints a few `INFO:` lines from its runtime on stderr; they are harmless.

## Upgrading from burstpick

The project was renamed from burstpick. The `burstpick` command still works in 0.3 and prints a notice; it will be removed in 0.4; use `best-shot` (or `python -m best_shot`) instead. The `burstpick` Python module is gone. Two things start fresh after the rename:

- **Cache.** Features now live in `~/.cache/best-shot/cache.sqlite` (or `$XDG_CACHE_HOME/best-shot`). The old `~/.cache/burstpick` folder is not read; the first run rebuilds the cache, and the old folder can be deleted.
- **Gallery picks.** Ratings made in an old `gallery.html` are stored in the browser under the old name and do not carry over to a regenerated gallery.

XMP sidecars and saved preference models written by burstpick are still read and updated in place.

## License

[MIT](LICENSE) (c) 2026 Shuvam Mukherjee
