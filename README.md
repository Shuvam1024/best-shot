# burstpick

**Cull a shoot in seconds. Keep the frame where the eyes are sharp, not the one where the leaves are.**

burstpick is a local, explainable AI culling tool for photographers and videographers. Point it at a card dump and it groups bursts and near-duplicates, scores every frame for *subject* sharpness, exposure, composition and colour, picks the hero of each burst, says why every other frame lost, and writes the verdicts straight into Lightroom / darktable sidecars. Point it at a video and it splits shots, finds the sharpest well-exposed moment in each and exports full-resolution stills. Correct it a few times and it learns your taste.

[![CI](https://github.com/Shuvam1024/burstpick/actions/workflows/ci.yml/badge.svg)](https://github.com/Shuvam1024/burstpick/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

![One burst, culled](docs/assets/burst_culling_contact_sheet.png)

## Why another culling tool?

Most "blur detectors" compute one global number, usually the variance of the Laplacian. That number is **wrong in exactly the photos people care about**: a portrait at f/1.8 has a creamy background and a small sharp face, so it scores *lower* than the frame where the autofocus grabbed the foliage behind the subject. burstpick measures sharpness where the subject is, with a focus model that knows the difference between detail, bokeh and noise.

| | naive Laplacian | burstpick |
|---|---|---|
| In-focus frame beats a back-focused one (24 scenes) | **0%** | **100%** |
| Picks the true hero of a burst (54 frames, 10 bursts) | 30% | **100%** |
| Bursts recovered exactly (adjusted Rand index) | n/a | **1.000** |
| Analysis speed, 768x512, 8 threads | | ~45 img/s |
| Re-cull from cache | | ~1,800 img/s (about 40x) |

Reproduce with `burstpick benchmark` (numbers from `docs/assets/benchmark.json`; synthetic ground truth, see [Benchmarks](#benchmarks)).

![Bokeh-aware sharpness vs naive Laplacian](docs/assets/bokeh_vs_naive_sharpness.png)

## Features

- **Bokeh-aware subject sharpness.** A per-tile focus map fuses noise-corrected gradient energy, a scale-ratio "crispness" test and high-frequency spectral energy, then weighs it by a subject map (spectral-residual saliency + colour distinctiveness + centre prior) that is deliberately independent of sharpness, so a sharp background behind a soft face is detected as **misfocus**, not rewarded.
- **Motion-blur and defect detection** from structure-tensor anisotropy, plus zone-system exposure (clipping, under/over), contrast, rule-of-thirds composition and colour harmony.
- **Burst and near-duplicate clustering.** Capture-time windows plus pluggable embeddings and dHash, union-find, then an average-linkage split so a reframed shot in the same second becomes its own group.
- **Explainable decisions.** Each frame gets pick / maybe / reject, a 1-5 star rating, a colour label and reasons like `misfocus`, `motion_blur`, `clipped_highlights` or `softer_than_burst`.
- **Portfolio selection with MMR** (maximal marginal relevance), so your top 12 are great *and* different, not 12 versions of the same pose.
- **Learns your taste.** Correct a few picks in the gallery, export `picks.json`, and `burstpick train-prefs` fits an L2 logistic model on pointwise labels plus within-burst pairwise (Bradley-Terry) comparisons, with grouped cross-validation, and tells you in plain words what it learned ("You favor protected highlights").
- **Non-destructive XMP sidecars** for Lightroom Classic and darktable: rating, colour label, keywords and hierarchical subjects, merged into existing sidecars (your edits are kept), written atomically with a `.xmp.bak` backup and a `--dry-run` mode.
- **Video hero frames.** ffmpeg decode, histogram shot detection, adaptive sampling, the same quality model per shot, and full-resolution JPEG stills.
- **Darkroom contact sheet.** One self-contained HTML file: keyboard culling (P / X / U, 0-5, arrows), focus-heatmap overlay, side-by-side compare, filters, and picks export. No server.
- **Fast and cached.** Pure NumPy + Pillow core, threaded analysis, and a content-addressed SQLite cache (WAL, no pickle) so re-culls with new settings are nearly instant.
- **Pluggable embeddings.** A fast spectral/colour-layout embedding by default; torchvision (ResNet-18, MobileNetV3, ConvNeXt-Tiny) or OpenCLIP when installed, including a CLIP zero-shot aesthetic score.

![burstpick gallery](docs/assets/gallery_screenshot.png)

## Quickstart

~~~bash
git clone https://github.com/Shuvam1024/burstpick.git
cd burstpick
python -m pip install -e .

# synthesise a realistic shoot + video with ground truth, cull it, learn preferences
burstpick demo -o burstpick-demo
open burstpick-demo/gallery.html     # press ? for shortcuts
~~~

Requires Python 3.11+. ffmpeg is needed only for video.

## Usage

~~~bash
# Cull a folder (recursive) and open the contact sheet
burstpick cull ~/Pictures/2026-12-20-wedding -o cull-out

# Write ratings and labels next to the photos (preview first)
burstpick cull ~/Pictures/shoot --xmp --dry-run
burstpick cull ~/Pictures/shoot --xmp --xmp-style lightroom

# A tighter, more diverse portfolio
burstpick cull ~/Pictures/shoot --top 20 --diversity 0.5

# Hero stills from a video, one per shot
burstpick video clip.mp4 -o clip-out --fps 4

# Teach it your taste: fix picks in the gallery, press E to export picks.json, then
burstpick train-prefs picks.json -o prefs.json
burstpick cull ~/Pictures/next-shoot --prefs prefs.json --prefs-weight 0.5

# Use a neural embedding for grouping (optional extras)
burstpick cull ~/Pictures/shoot --embedding clip:ViT-B-32 --clip-aesthetic

# Reproduce the benchmark and figures; inspect the cache
burstpick benchmark -o docs/assets
burstpick cache info
~~~

Every run writes `report.json` (all scores, features, groups and reasons) and `gallery.html`. `--json` prints the report to stdout for scripting.

### Lightroom and darktable

- **darktable** reads `IMG_0001.jpg.xmp` (the default `--xmp-style darktable`): stars, colour labels and tags appear after re-import or "read sidecar files".
- **Lightroom Classic** reads `IMG_0001.xmp` sidecars for **RAW** files. Shoot RAW+JPEG, cull the JPEGs with `--xmp-style lightroom`, and the sidecar lands under the RAW's basename; then use *Metadata > Read Metadata from Files*. For JPEG-only shoots Lightroom keeps metadata inside the file, so use the gallery's `picks.json` instead.
- Existing sidecars are merged: only burstpick's own keywords are replaced, everything else (develop settings, your own tags) is kept.

### Optional extras

~~~bash
pip install -e ".[torch]"    # torchvision embeddings
pip install -e ".[clip]"     # OpenCLIP embeddings + aesthetic score
pip install -e ".[figures]"  # matplotlib, for benchmark figures
pip install -e ".[dev]"      # tests, ruff, mypy
~~~

## How it works

~~~mermaid
flowchart LR
    A[Folder or video] --> B[Ingest: EXIF, content hash, ffmpeg shots]
    B --> C{SQLite cache}
    C -->|miss| D[Quality analysis: focus map, subject map, exposure, composition, colour]
    C -->|miss| E[Embedding: spectral / torchvision / CLIP]
    D --> F[Scores]
    E --> G[Burst + near-duplicate clustering]
    F --> H[Selector: hero, defects, ratings, reasons]
    G --> H
    P[Preference model] --> H
    H --> I[MMR portfolio]
    I --> J[report.json, gallery.html, XMP sidecars, video stills]
~~~

1. **Ingest** walks the folder, reads EXIF (capture time, sub-second, exposure, lens) and hashes content (size + head/tail by default, `--full-hash` for every byte).
2. **Analysis** runs at a fixed long side (1024 px by default) in a thread pool. Features are cached by `(content hash, extractor, version)` so only new or changed files are analysed.
3. **Grouping** links frames that are close in time *and* look alike, or that are near-duplicates regardless of time, then splits groups that are internally too different.
4. **Selection** picks each group's hero by score, applies hard-defect rules, rates everything, and runs MMR over the picks to build the portfolio.
5. **Export** writes the report, the gallery, sidecars and (for video) stills.

The full design, including the focus physics, cache schema, trade-offs and performance budget, is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Benchmarks

Real culling datasets with per-frame ground truth are rare and not redistributable, so burstpick ships a **synthetic optical shoot generator** (`burstpick.synth`): layered scenes (portraits, macro, landscapes) rendered with physically motivated disk-kernel defocus, motion blur, sensor noise, exposure errors and misfocus, with ground truth for every frame and a multi-shot video with whip pans. The benchmark runs the whole pipeline on it:

![Throughput and cache benchmark](docs/assets/throughput_and_cache_benchmark.png)

- **Focus:** across 24 scenes, the in-focus frame ranks above soft, motion-blurred, back-focused and uniformly soft variants 100% of the time. A naive Laplacian gets the back-focused case wrong every time.
- **Culling:** 54 JPEGs in 10 bursts are grouped perfectly (ARI 1.000) and every burst's true hero is picked.
- **Speed:** about 80 ms per 768x512 frame per core; about 45 img/s on 8 threads; cached re-culls about 1,800 img/s. A 12 s 1280x720 clip becomes 4 shots and 4 hero stills in about half a second.

Synthetic results are an upper bound on real-world accuracy; they prove the mechanisms, not the last few percent. Numbers vary with CPU.

## Development

~~~bash
python -m pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy src && pytest -q
~~~

The test suite (165+ tests) covers image ops, EXIF and video ingest, the cache, every scoring signal against synthetic ground truth, clustering, the preference model, selection rules, XMP round-trips and merges, the gallery, the CLI and the benchmarks. CI runs on Python 3.11 and 3.12 with ffmpeg and finishes with an end-to-end demo whose gallery is uploaded as an artifact.

## Limitations

- No eye or face detector: the subject model is saliency-based, so a sharp eyelash vs a sharp ear is beyond it. A detector backend would plug in next to the subject map.
- RAW files are not decoded (JPEG, PNG, TIFF, WebP and BMP are). For RAW workflows, cull the camera JPEGs of a RAW+JPEG shoot; Lightroom-style sidecars share the RAW's basename.
- Aesthetics beyond technical quality come from your preference model or the optional CLIP score, not from a built-in "beauty" model.

## License

[MIT](LICENSE) (c) 2026 Shuvam Mukherjee
