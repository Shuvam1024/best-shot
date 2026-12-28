# framecull architecture

framecull turns a folder of shoot photos, or a video file, into a ranked, explained,
non-destructive cull: burst groups, one or more hero frames per group, a diverse
top-K portfolio, star ratings and colour labels as XMP sidecars, and an interactive
contact sheet. Everything runs locally on a CPU. Neural backbones are optional plugins.

This document is the design contract for the codebase. Each section maps to one module
under `src/framecull/`.

## 1. Goals and non-goals

**Goals**

- **Correct focus judgement for real photography.** A tack-sharp subject in front of
  creamy bokeh must beat a frame that is uniformly, slightly soft. Global Laplacian
  variance gets this wrong; framecull measures sharpness where the subject is.
- **Explainable decisions.** Every reject carries machine-readable reasons
  (`soft_subject`, `motion_blur`, `clipped_highlights`, `near_duplicate`, ...) and every
  score decomposes into named features.
- **Non-destructive.** Originals are never opened for writing. Decisions go to XMP
  sidecars (with backup and dry-run), a JSON report and an HTML gallery.
- **Fast iteration.** A content-addressed cache makes a re-cull with new weights or a new
  preference model cost milliseconds per image instead of a full decode.
- **Zero-download default.** `pip install framecull` pulls only NumPy and Pillow. The
  default embedding is a deterministic hand-built descriptor. PyTorch, torchvision and
  OpenCLIP are opt-in extras.
- **Learns the photographer.** A few dozen keep/reject labels train a small, regularised,
  interpretable preference model that re-ranks future culls.

**Non-goals**

- RAW decoding (CR3/NEF/ARW). framecull works on rendered JPEG/PNG/TIFF/WebP/BMP. RAW
  shooters cull the camera JPEGs or embedded previews and apply the sidecars to the RAWs.
- Face/eye detection models. Subject location comes from saliency, which keeps the core
  dependency-free; a detector can plug in later behind the same subject-mask interface.
- Editing. framecull rates and labels; it does not develop images.

## 2. System overview

```mermaid
flowchart LR
    subgraph Inputs
        P[Photo folder<br/>JPEG PNG TIFF WebP BMP]
        V[Video file<br/>MP4 MOV MKV AVI]
    end
    subgraph Ingest["ingest.py"]
        PS[scan + EXIF + content hash]
        VS[ffprobe + ffmpeg pipe<br/>or OpenCV]
        SB[shot boundaries<br/>+ adaptive sampling]
    end
    subgraph Analysis
        C[(SQLite cache<br/>cache.py)]
        Q[quality.py<br/>focus physics, exposure,<br/>composition, colour]
        E[embeddings.py<br/>spectral-spatial / torchvision / CLIP]
    end
    subgraph Decide
        CL[cluster.py<br/>time window + dHash + cosine graph]
        PR[preference.py<br/>personal logistic model]
        SE[selector.py<br/>burst heroes + MMR top-K]
    end
    subgraph Outputs
        J[report.json]
        X[.xmp sidecars<br/>xmp.py]
        G[darkroom gallery.html<br/>gallery.py]
        F[figures<br/>viz.py]
    end
    P --> PS
    V --> VS --> SB
    PS --> C
    SB --> C
    C <--> Q
    C <--> E
    Q --> CL
    E --> CL
    CL --> SE
    PR --> SE
    SE --> J & X & G
    G -- picks.json --> PR
    J --> F
```

The orchestration lives in `pipeline.py`. `cli.py` is a thin argparse layer over it.

## 3. Module boundaries

| Module | Responsibility | Depends on |
| --- | --- | --- |
| `ingest.py` | Discover photos, read EXIF, hash content, decode frames from video, detect shots, sample adaptively | NumPy, Pillow, ffmpeg (or cv2) |
| `imageops.py` | Pure-NumPy primitives: luma, box/Gaussian blur, Sobel, Laplacian, resize, FFT disk blur | NumPy, Pillow |
| `cache.py` | Content-addressed feature/embedding store keyed by `(content_hash, extractor, version)` | sqlite3 |
| `quality.py` | Focus map, saliency, subject sharpness, exposure zones, composition, colour harmony, overall technical score | imageops |
| `embeddings.py` | `EmbeddingBackend` protocol, built-in spectral-spatial descriptor, perceptual hashes, optional torch/CLIP backends | imageops, optional torch |
| `cluster.py` | Two-stage burst and near-duplicate grouping | NumPy |
| `preference.py` | Personal keep/reject model: fit, cross-validate, explain, save, load | NumPy |
| `selector.py` | Score fusion, burst-relative judgement, reasons, ratings, labels, MMR | cluster, preference |
| `xmp.py` | Read, merge and write XMP sidecars safely | xml.etree |
| `gallery.py` | Self-contained HTML contact sheet with keyboard culling and picks export | Pillow |
| `synth.py` | Procedural photo shoots and multi-shot video with ground truth | imageops, ffmpeg |
| `viz.py` | README figures and the benchmark harness | matplotlib (extra) |
| `pipeline.py` | Wires the stages, caching, timing and report assembly | all of the above |
| `cli.py` | `cull`, `video`, `train-prefs`, `demo`, `cache` commands | pipeline |

Rules that keep the graph acyclic: analysis modules never import `pipeline`; exporters
consume the plain-data `CullResult` and never recompute features; optional
dependencies are imported lazily inside the backend that needs them.

## 4. Data model

```mermaid
classDiagram
    class FrameRecord {
        id: str
        source: Path
        content_hash: str
        kind: photo | video
        exif: ExifInfo
        timestamp: float?
        order: int
        video_time: float?
        shot: int?
        pixels: ndarray?
    }
    class QualityReport {
        features: dict[str, float]
        sharpness, exposure, composition, color: float
        technical: float
        focus_map: ndarray
    }
    class Cluster {
        id: int
        members: list[int]
        kind: burst | duplicate | shot | single
    }
    class FrameDecision {
        decision: pick | maybe | reject
        rating: 1..5
        label: Green | Yellow | Red
        reasons: list[str]
        score: float
        portfolio_rank: int?
    }
    FrameRecord --> QualityReport
    FrameRecord --> Cluster
    FrameRecord --> FrameDecision
```

Frame ids are stable: the relative path for photos, `<video>#t=<seconds>` for video
frames. Content hashes, not paths, key the cache, so renaming or moving a shoot keeps
its cache warm.

## 5. Ingestion

**Photos.** `scan_photos` walks the tree (recursive by default, hidden folders
skipped) and keeps known extensions case-insensitively. EXIF is read with Pillow's
`getexif()` plus the Exif sub-IFD; every tag is parsed defensively, so a corrupt maker
note can never abort a cull. Capture time combines `DateTimeOriginal` with
`SubSecTimeOriginal`, which matters for 10-20 fps bursts.

Hashing has two modes. `fast` (default) is SHA-256 over the file size plus the first
and last 64 KiB, which reads 128 KiB per file regardless of size; `full` hashes every
byte. Both are prefixed with the mode so the two can never collide in the cache.

Decoding uses JPEG draft mode to let libjpeg downscale by 1/2, 1/4 or 1/8 during the
IDCT, then applies the EXIF orientation and resizes to the analysis size (1024 px long
side by default). A 24 MP JPEG decodes several times faster this way.

**Video.**

```mermaid
sequenceDiagram
    participant CLI
    participant Ingest as ingest.py
    participant FF as ffprobe/ffmpeg
    CLI->>Ingest: ingest_video(path, sample_fps, max_side)
    Ingest->>FF: ffprobe -show_streams (JSON)
    FF-->>Ingest: width, height, fps, duration, rotation
    Ingest->>FF: ffmpeg -vf fps=N,scale=W:H -f rawvideo -pix_fmt rgb24 pipe:1
    loop every W*H*3 bytes
        FF-->>Ingest: RGB frame
        Ingest->>Ingest: 48-bin HSV-ish histogram, luma mean, frame delta
    end
    Ingest->>Ingest: adaptive threshold -> shot boundaries
    Ingest->>Ingest: adaptive sampling inside each shot
    Ingest-->>CLI: VideoIngest(info, frames, shots)
```

The ffmpeg pipe is the reference path because ffmpeg exists on every platform and needs
no Python wheel. OpenCV is used when it is installed and the caller asks for it. Frames
are scaled inside ffmpeg so Python never touches full-resolution 4K buffers.

*Shot boundaries* use the L1 distance between consecutive colour histograms plus the
absolute change in mean luma. A cut is declared when the distance exceeds both an
absolute floor and `mean + k * std` of a trailing window, which adapts to handheld
footage that is noisy everywhere. A minimum shot length suppresses flash-frame doubles.

*Adaptive sampling* keeps a frame when the accumulated visual change since the last kept
frame crosses a threshold, or when a maximum time gap has passed. Static shots yield few
candidates; fast action yields many.

## 6. Cache schema

```sql
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE features (
    content_hash TEXT NOT NULL,
    extractor    TEXT NOT NULL,   -- 'quality', 'embed:spectral', 'embed:torch:resnet18', 'phash'
    version      TEXT NOT NULL,   -- bumped whenever the extractor's output changes
    kind         TEXT NOT NULL,   -- 'array' | 'json'
    dtype        TEXT,
    shape        TEXT,            -- JSON list
    payload      BLOB NOT NULL,
    created_at   REAL NOT NULL,
    PRIMARY KEY (content_hash, extractor, version)
);
```

- WAL mode with `synchronous=NORMAL`: safe and fast for a single local writer.
- Arrays are stored as raw little-endian bytes with dtype and shape, so a read is a
  single `np.frombuffer` with no pickle (pickle from a shared cache file would be a
  code-execution risk).
- Writes are batched in one transaction per cull.
- Versioned keys make invalidation free: bumping `QUALITY_VERSION` simply misses, and
  `framecull cache prune` deletes rows whose version is no longer current.
- Default location: `$XDG_CACHE_HOME/framecull/cache.sqlite`; `--cache PATH` or
  `--no-cache` override it.

## 7. Focus physics and technical quality

### 7.1 Why naive sharpness fails

Global variance of the Laplacian averages over the whole frame. In an f/1.4 portrait,
60-80 % of the pixels are intentionally defocused, so the metric is dominated by bokeh
and rates the portrait as "blurry". A uniformly soft deep-focus frame has mild texture
everywhere and wins. Photographers judge the opposite way: *is the subject sharp?*

### 7.2 Multi-scale local focus map

On the luma channel at analysis resolution, per tile of a 24 x 24 grid (aspect-adjusted):

1. **Tenengrad energy**: mean of `Gx^2 + Gy^2` from Sobel filters.
2. **Local Laplacian energy**: mean absolute Laplacian, which responds to fine detail.
3. **High-frequency spectral ratio**: share of FFT power above 1/4 Nyquist in a windowed
   tile spectrum. It is contrast-invariant, so a dark but sharp tile is not penalised.

Each cue is computed at full and half scale, normalised by a robust noise estimate
(Immerkaer's method) so sensor noise is not mistaken for detail, log-compressed, and
fused into one focus map. The map is the "focus heatmap" in the gallery.

### 7.3 Where is the subject?

Subject weight per tile combines:

- **Spectral-residual saliency** (Hou and Zhang, 2007) on a 64 px thumbnail: log
  amplitude minus its local average, recombined with the phase.
- **Colour distinctiveness**: distance of each tile's mean colour from the frame mean.
- **Centre prior**: a broad Gaussian, since subjects are rarely at the extreme edges.

The subject weight deliberately does *not* use sharpness. If it did, a back-focused
frame would "find" its sharp background and score well. Keeping the two independent is
what lets framecull call misfocus.

### 7.4 Focus features

| Feature | Meaning |
| --- | --- |
| `subject_sharpness` | saliency-weighted 85th percentile of the focus map |
| `background_sharpness` | median focus outside the subject |
| `focus_peak` | 98th percentile of the focus map anywhere |
| `subject_isolation` | subject minus background focus (bokeh separation) |
| `bokeh_fraction` | share of tiles far below the focus peak |
| `motion_anisotropy` | structure-tensor coherence of gradients in the subject (motion blur smears in one direction) |
| `naive_laplacian` | log global Laplacian variance, kept as a baseline |

`sharpness_score` maps subject sharpness through a calibrated logistic and
penalises strong anisotropy. Misfocus is flagged when the peak focus is far away from
the subject while the subject is soft.

### 7.5 Exposure (zone system)

Luma is split into Ansel Adams' eleven zones (0-X). Features: zone histogram entropy,
highlight clipping (any channel >= 250/255), shadow crush (luma <= 5/255), mean luma,
dynamic range used (p99.5 - p0.5), global RMS contrast and local micro-contrast (mean of
8 px windowed standard deviation). The exposure score rewards range and penalises
clipping and crush super-linearly, because a few percent of blown highlights is already
a reject for most photographers.

### 7.6 Composition and colour

- **Power points**: distance from the saliency centroid to the nearest rule-of-thirds
  intersection, with a slightly lower-scoring centre option for symmetric framing.
- **Visual balance**: horizontal and vertical moments of the saliency mass.
- **Background clutter**: entropy of gradient magnitudes outside the subject.
- **Colour harmony**: circular statistics on the hue of saturated pixels. Mean resultant
  length captures analogous palettes; the same statistic on doubled angles captures
  complementary palettes. Colourfulness follows Hasler and Suesstrunk (2003).

All features land in one ordered vector (`FEATURE_NAMES`), which is what the cache
stores and the preference model learns from.

## 8. Embeddings and perceptual hashes

```mermaid
classDiagram
    class EmbeddingBackend {
        <<protocol>>
        name: str
        version: str
        dim: int
        embed(images) ndarray
    }
    EmbeddingBackend <|.. SpectralSpatialBackend
    EmbeddingBackend <|.. TorchVisionBackend
    EmbeddingBackend <|.. OpenClipBackend
    OpenClipBackend : score_prompts(images, positive, negative)
```

- **SpectralSpatialBackend** (default, always available): opponent-colour layout on a
  4 x 4 grid, multi-scale gradient-orientation histograms, oriented FFT band energies
  (a cheap Gabor bank) and the 64-bit DCT pHash as a +/-1 vector. Each block is
  L2-normalised and weighted, then the whole vector is L2-normalised. Deterministic, no
  downloads, about a millisecond per image.
- **TorchVisionBackend**: ResNet-18/50, MobileNetV3 or ConvNeXt-Tiny with the
  classifier removed, ImageNet normalisation, batched inference, CUDA > MPS > CPU.
- **OpenClipBackend**: CLIP image embeddings plus zero-shot prompt scoring
  ("a sharp, well-composed photograph" vs "a blurry, badly exposed photo"), which feeds
  an optional `aesthetic` term into the score.

`dhash` (gradient hash, 64 bit) and `phash` (DCT hash, 64 bit) are computed for every
frame; Hamming distance on dHash is the near-duplicate pre-filter.

## 9. Burst and duplicate clustering

```mermaid
flowchart TD
    A[frames sorted by capture time, then path] --> B{gap to previous<br/>&lt;= burst window?}
    B -- yes --> C[candidate burst edge]
    B -- no --> D[session break]
    A --> E[blocked cosine similarity<br/>matrix products, 1024 rows at a time]
    E --> F{dHash Hamming &lt;= 12<br/>and cosine &gt;= 0.90?}
    F -- yes --> G[duplicate edge]
    C --> H{cosine &gt;= burst threshold?}
    H -- yes --> I[burst edge]
    I --> J[union-find components]
    G --> J
    J --> K[average-linkage split of<br/>chained components]
    K --> L[clusters: burst / duplicate / single]
```

Stage 1 uses time: consecutive frames inside the burst window (default 2 s) become
candidate edges, and are kept if their embeddings agree. This survives a subject moving
across the frame, where pixels change a lot but the scene does not. Stage 2 is
time-free: a near-identical dHash plus high cosine similarity links a re-shoot taken
minutes later. Connected components can chain A-B-C into one group even when A and C
are unrelated, so components larger than two are re-split with average-linkage
agglomerative clustering at the burst threshold.

For video, each detected shot is a cluster; long shots are sub-clustered the same way.

## 10. Preference learning

A photographer's taste is mostly a re-weighting of interpretable features (some like
contrast, some like airy high-key). framecull fits an L2-regularised logistic regression
on standardised features with Newton-Raphson (IRLS), which converges in a handful of
iterations and needs no external solver.

- **Pointwise examples**: each labelled frame (pick = 1, reject = 0).
- **Pairwise examples**: inside a burst, every (pick, reject) pair adds the feature
  difference as a Bradley-Terry comparison. This is where most of the signal is: two
  frames of the same moment differ only in what the photographer cares about.
- **Class balance**: inverse-frequency sample weights.
- **Validation**: stratified k-fold accuracy and a majority-class baseline are reported,
  so a user can see whether their labels taught the model anything.
- **Explanation**: the largest standardised weights become sentences such as
  "You favor sharper subjects" or "You avoid clipped highlights".
- **Storage**: a small JSON file (feature names, means, scales, weights, bias, metrics).
  Loading checks feature names, so a model trained with an older feature set fails loudly.

At cull time, `score = (1 - a) * technical + a * p(keep)` with `a = 0.5` by default.

## 11. Selection

1. **Score fusion**: technical score = 0.40 sharpness + 0.25 exposure + 0.20
   composition + 0.15 colour, optionally blended with CLIP aesthetics and the personal
   model.
2. **Burst-relative judgement**: each frame's subject sharpness is compared with the
   best in its cluster, so a frame that is fine on its own but clearly softer than its
   burst mate becomes a runner-up.
3. **Reasons**: thresholded, documented rules produce `soft_subject`, `motion_blur`,
   `misfocus`, `clipped_highlights`, `crushed_shadows`, `underexposed`,
   `overexposed`, `flat_contrast`, `near_duplicate` and `burst_runner_up`.
4. **Decision**: the top N per cluster are picks unless they carry a hard defect; close
   runners-up without defects are `maybe`; the rest are rejects.
5. **Portfolio (MMR)**: among picks, greedily choose
   `argmax_i  lambda * s_i - (1 - lambda) * max_{j in S} cos(e_i, e_j)` until K frames are
   chosen. lambda = 0.7 by default. This yields the best *and* visually distinct set, which
   is also the storyboard for video.
6. **Ratings and labels**: portfolio 5 stars, picks 4, maybes 3, weak rejects 2, hard
   rejects 1; Green, Yellow and Red labels.

## 12. Exports

- **report.json**: config, timings, clusters and every frame's features, scores,
  decision and reasons. It is the stable interface for other tools.
- **XMP sidecars**: valid RDF/XML with `xmp:Rating`, `xmp:Label`, `dc:subject`,
  `lr:hierarchicalSubject` and `darktable:colorlabels`, plus scores in a
  `framecull:` namespace. Existing sidecars are merged, not replaced: foreign
  properties survive, the old file is copied to `.xmp.bak` first, and `--dry-run` only
  reports the plan. Naming follows darktable (`IMG_1.jpg.xmp`) or Lightroom
  (`IMG_1.xmp`).
- **gallery.html**: one file, no network. Thumbnails and focus heatmaps are embedded as
  base64. Keyboard: arrows to move, P pick, X reject, U unflag, 1-5 stars, H heatmap,
  C compare with the burst hero, F filter. "Export picks" downloads the JSON that
  `framecull train-prefs` consumes, closing the learning loop.

## 13. Performance budget

| Stage | Target per 24 MP JPEG (one CPU core) |
| --- | --- |
| hash (fast) | < 1 ms |
| draft decode + resize to 1024 px | 20-40 ms |
| quality features | 25-50 ms |
| spectral-spatial embedding | ~1 ms |
| cache hit (all of the above) | < 1 ms |

Analysis runs in a thread pool: Pillow decoding and NumPy FFT/convolution release the
GIL, so threads scale without the pickling cost of processes.

## 14. Design trade-offs

| Decision | Alternative | Why |
| --- | --- | --- |
| NumPy-only vision core | OpenCV / scikit-image | One small dependency set, identical numbers on every OS, easy to audit |
| Saliency subject model | Face / object detector | No model download; detector can plug into the same mask interface |
| Tile focus map | Per-pixel map | Robust to noise, 100x cheaper, and the subject decision is regional anyway |
| SQLite cache | Parquet / pickle files | Atomic, single file, concurrent readers, no pickle risk |
| Logistic + IRLS | Gradient-boosted trees | Works from 20 labels, interpretable weights, no extra dependency |
| MMR | k-medoids / DPP | Greedy, O(K n), tunable with one parameter, good enough for K << n |
| Sidecars | Writing XMP into the JPEG | Never touches originals; trivially reversible |
| ffmpeg pipe | PyAV / decord | No compiled wheel needed; ffmpeg is already on most creative machines |

## 15. Testing strategy

- **Physics tests** on procedural images with known ground truth: blur must reduce
  subject sharpness monotonically, a bokeh portrait must beat a uniformly soft frame,
  motion blur must raise anisotropy, clipping must be measured exactly.
- **Unit tests** for every module, including cache round-trips, XMP merge and backup
  behaviour, MMR edge cases and preference-model recovery of known weights.
- **Integration tests** run ffmpeg end to end on a synthesised multi-shot video and the
  CLI on a synthesised shoot.
- CI runs ruff, ruff format, mypy (strict) and pytest on Python 3.11 and 3.12 with
  ffmpeg installed.
