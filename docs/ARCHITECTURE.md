# best-shot architecture

best-shot is a **burst-shot "best frame" and micro-expression ranker**. Casual
photographers hold the shutter for 10-15 frames of a group or a moving subject and end
up with a camera roll full of near-duplicates where somebody always blinked, was halfway
through a word, or moved. best-shot groups those near-duplicates and picks the single
best frame of each burst, with a per-face explanation of why.

Everything runs locally on a CPU. The default install depends only on NumPy and Pillow;
CLIP, torchvision, OpenCV and MediaPipe are optional plugins behind small protocols.

This document is the design contract for the codebase. Each section maps to one module
under `src/best_shot/`.

## 1. Goals and non-goals

**Goals**

- **Pick the frame a person would pick.** In a group burst the right frame is the one
  where *everyone* has their eyes open, nobody is mid-word, faces are sharp and the
  framing is good. A frame where four people look great and one blinked must lose to the
  frame where all five look fine, even if it is slightly sharper.
- **People-first, but not people-only.** When faces are present, eye state, expression
  and face sharpness dominate the ranking. Without faces (pets, sports, landscapes) the
  ranker falls back to subject sharpness, motion blur, exposure and saliency-based
  composition.
- **Explainable decisions.** Every frame carries machine-readable reasons
  (`all_eyes_open`, `blink_detected`, `mid_speech_mouth`, `natural_smile`,
  `turned_away`, `motion_blur`, ...) and every score decomposes into named features and
  per-face measurements.
- **Burst-relative judgement.** People differ: some have narrow eyes, some always smile
  with an open mouth. Expression is judged against each person's own baseline across
  the burst, so transient micro-expressions (half-blinks, mid-sentence mouths) are
  caught without penalising someone's resting face.
- **Zero-download default.** The built-in face/landmark detector, eye-state model,
  expression scorer and embedding are deterministic NumPy code: they work in CI and
  offline with no model weights.
- **Non-destructive and fast.** Originals are never written. Decisions go to XMP
  sidecars, a JSON report and an HTML contact sheet. A content-addressed SQLite cache
  makes re-ranking with new weights cost milliseconds per frame.

**Non-goals**

- Face *recognition*. best-shot tracks "the person at this position across a burst"; it
  never identifies anyone and stores no biometric templates.
- Face swapping / compositing. best-shot reports which frame each person looks best in
  (a compositing hint), but does not edit pixels.
- RAW decoding. best-shot works on rendered JPEG/PNG/TIFF/WebP/BMP (camera JPEGs or
  embedded previews); sidecars apply to the RAWs by filename.

## 2. System overview

```mermaid
flowchart LR
    subgraph Ingest["Ingest + cache"]
        IN[photo folder / video<br/>EXIF time, content hash<br/>ingest.py]
        C[(SQLite cache<br/>cache.py)]
    end
    subgraph Group["Burst clustering"]
        H[pHash + dHash<br/>embeddings.py]
        E[CLIP / torchvision /<br/>spectral-spatial embedding]
        CL[time window + hash graph<br/>+ cosine refinement<br/>cluster.py]
    end
    subgraph People["Faces + landmarks"]
        FD[FaceBackend<br/>lightweight / OpenCV / MediaPipe<br/>faces.py]
    end
    subgraph Detectors["Per-frame detectors"]
        EY[eye-open / blink<br/>EAR + iris-sclera contrast<br/>eyes.py]
        EX[expression naturalness<br/>smile, symmetry, mid-speech,<br/>brow tension, pose<br/>expression.py]
        MB[directional motion blur<br/>+ bokeh-aware sharpness<br/>quality.py]
        RT[rule-of-thirds<br/>face/eye anchored<br/>quality.py]
    end
    subgraph Rank["Best-frame ranker"]
        BR[burst-relative stability<br/>+ group consensus<br/>people.py]
        SE[score fusion, reasons,<br/>pick / maybe / reject<br/>selector.py]
    end
    subgraph Out["Outputs"]
        G[darkroom contact sheet<br/>face overlays, thirds grid<br/>gallery.py]
        X[XMP sidecars<br/>xmp.py]
        J[report.json]
    end
    IN --> C
    C <--> H & E & FD & MB
    H --> CL
    E --> CL
    FD --> EY & EX & RT
    MB --> SE
    EY & EX --> BR
    CL --> BR
    RT --> SE
    BR --> SE
    SE --> G & X & J
```

The orchestration lives in `pipeline.py`; `cli.py` is a thin argparse layer over it.
Per-frame analysis (decode, quality, faces, eyes, expression, hashes, embedding) runs in a
thread pool and is cached per content hash. Burst-level steps (clustering,
burst-relative expression, ranking) are cheap and always recomputed, so changing a
weight never re-decodes an image.

## 3. Module boundaries

| Module | Responsibility | Depends on |
| --- | --- | --- |
| `ingest.py` | Discover photos, read EXIF, hash content, decode video frames, detect shots | NumPy, Pillow, ffmpeg |
| `imageops.py` | Pure-NumPy primitives: luma, YCbCr, blurs, Sobel, Laplacian, resize, FFT convolution, connected components | NumPy, Pillow |
| `cache.py` | Content-addressed store keyed by `(content_hash, extractor, version)` | sqlite3 |
| `faces.py` | `FaceBackend` protocol, `FaceDetection` data model, built-in lightweight detector, optional OpenCV and MediaPipe backends | imageops, optional cv2 / mediapipe |
| `eyes.py` | Per-eye openness (EAR, eyelid aperture, iris/sclera contrast), blink flag, group aggregation | faces |
| `expression.py` | Per-face smile, lip-corner lift, symmetry, mouth opening, mid-speech, brow tension, squint, pose; reasons | faces, eyes |
| `people.py` | Frame-level people features, person tracking inside a burst, burst-relative stability, group consensus, per-person best frame | eyes, expression |
| `quality.py` | Bokeh-aware focus map, directional motion blur, exposure, face-anchored or saliency composition, colour | imageops |
| `embeddings.py` | `EmbeddingBackend` protocol, perceptual hashes, spectral-spatial / torchvision / OpenCLIP backends | imageops, optional torch |
| `cluster.py` | Two-stage burst and near-duplicate grouping | NumPy |
| `preference.py` | Optional personal keep/reject model trained from gallery picks | NumPy |
| `selector.py` | Score fusion, people gates, reasons, ratings, labels, MMR highlights | people, quality, cluster |
| `gallery.py` | Self-contained HTML contact sheet: face boxes, eye status, scores, thirds grid, keyboard culling | Pillow |
| `xmp.py` | Read, merge and write XMP sidecars safely | xml.etree |
| `synth.py` | Procedural group / moving-subject bursts with exact per-face ground truth | imageops |
| `viz.py` | Benchmark harness and README figures | matplotlib (extra) |
| `pipeline.py` / `cli.py` | Wiring, caching, timing, report assembly / command line | everything |

Rules that keep the graph acyclic: detectors never import `pipeline`; exporters consume
the plain-data `CullResult` and never recompute features; optional dependencies are
imported lazily inside the backend that needs them.

## 4. Data model

```mermaid
classDiagram
    class FaceDetection {
        box: x, y, w, h (normalised 0-1)
        left_eye / right_eye: EyeRegion
        mouth: MouthRegion
        yaw: float  (-1 left .. +1 right)
        confidence: float
        landmarks: dict
    }
    class EyeState {
        ear: float
        aperture: float
        iris_contrast: float
        open_score: float
        closed: bool
    }
    class FaceExpression {
        smile, lift, symmetry
        mouth_open, mid_speech
        brow_tension, squint, frontal
        score: float
        reasons: list
    }
    class FaceAnalysis {
        detection: FaceDetection
        left / right: EyeState
        expression: FaceExpression
        sharpness: float
    }
    class PeopleReport {
        faces: list~FaceAnalysis~
        features: dict  (n_faces, eyes_open_min, blink_count, ...)
    }
    FaceAnalysis --> FaceDetection
    FaceAnalysis --> EyeState
    FaceAnalysis --> FaceExpression
    PeopleReport --> FaceAnalysis
```

All geometry is stored in normalised image coordinates so it survives thumbnails, the
cache and the gallery without rescaling bugs. A frame's `features` dict is the union of
the image-quality vector (`quality.FEATURE_NAMES`) and the people vector
(`people.PEOPLE_FEATURE_NAMES`); both are flat floats, so scoring, preference learning
and the cache treat them uniformly. Per-face detail is kept as JSON for burst-relative
analysis and the gallery.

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

## 6. Face and landmark detection (`faces.py`)

```python
class FaceBackend(Protocol):
    name: str
    version: str

    def detect(self, rgb: ByteArray) -> list[FaceDetection]: ...
```

| Backend | Install | Landmarks | Notes |
| --- | --- | --- | --- |
| `lightweight` (default) | built in | estimated eye corners/lids, mouth corners/lips | skin-chroma + elliptical head model + facial-feature evidence; deterministic, ~5 ms per frame |
| `opencv` | `[opencv]` | eye boxes from Haar eye cascade; YuNet 5-point if a model path is given | robust frontal detection on real photos |
| `mediapipe` | `[mediapipe]` | 468-point FaceMesh (true 6-point EAR, lip contour) | most accurate landmarks |

**Lightweight detector.** Runs on a ~320 px proxy of the frame:

1. **Skin likelihood** in YCbCr (chroma box that is largely tone-independent, so it covers
   light to dark skin) with a luma floor, smoothed with a box filter.
2. **Connected components** via vectorised label propagation with pointer jumping (pure
   NumPy, no SciPy). Tall components are cropped to a head-shaped aspect so necks and
   shoulders don't inflate boxes.
3. **Head model filter:** area, aspect ratio, ellipse fill ratio, and *facial-feature
   evidence*: a face must contain darker, non-skin "holes" in the eye band and the mouth
   band. This rejects arms, wood, sand and warm backgrounds.
4. **Feature localisation:** the eye band is split left/right and each eye is the
   darkness-weighted centroid of non-skin pixels; the mouth is the redness/darkness
   centroid in the lower third. Eye corners, upper/lower lids and mouth corners are
   estimated from the extent of the feature masks, giving the same landmark layout the
   other backends produce.
5. **Pose:** yaw from the horizontal offset of the eye midpoint and mouth from the head
   centre, plus left/right eye spacing asymmetry.

Detections are sorted left-to-right so "person 2" is stable inside a burst.

## 7. Eye-open state and blink detection (`eyes.py`)

Per eye, three complementary cues (each robust to a different failure):

- **Eye Aspect Ratio** (Soukupova & Cech, 2016): `EAR = (|p2-p6| + |p3-p5|) / (2 |p1-p4|)`
  from six eyelid landmarks. With MediaPipe these are real landmarks; otherwise they are
  measured from the eye mask.
- **Eyelid aperture:** the median vertical extent of non-skin pixels over the central
  columns of the eye, divided by eye width. A closed eye collapses to a thin lash line.
- **Iris/sclera contrast:** an open eye shows a bright, low-saturation sclera next to a
  dark iris/pupil; a closed eye shows skin plus a dark line. The cue is the luma gap
  between the bright and dark tails of the eye mask, normalised by skin luma.

`open_score = sigmoid((EAR' - 0.18) / 0.04) * (0.6 + 0.4 * contrast)` where `EAR'` blends
measured EAR and aperture. `closed = open_score < 0.35`. A face's openness is the mean of
its two eyes unless one is occluded or turned away (low confidence), in which case the
visible eye is used.

**Group aggregation** reports `eyes_open_mean`, `eyes_open_min` (the worst person),
`blink_count` and a label such as `1/5 blinking`. The ranker leans on the minimum: one
blink should sink a group frame.

## 8. Expression naturalness and micro-expressions (`expression.py`)

Per face, from the mouth/brow/eye regions:

| Cue | Measurement | Interpretation |
| --- | --- | --- |
| Smile / lip-corner lift | height of the mouth corners above the lip mid-line, / mouth width | relaxed or genuine smile |
| Symmetry | left vs right corner height and corner-to-centre distances | lopsided smirk / grimace |
| Mouth opening | dark-cavity (and teeth) height / mouth width | mid-speech when open without lift |
| Brow tension | brow-to-eye distance / face height | frown or squint |
| Squint balance | eye openness relative to smile (Duchenne smiles narrow the eyes a bit) | eyes squeezed shut vs smiling eyes |
| Frontal pose | 1 - abs(yaw) | turned away |

The face score is a weighted sum with interpretable reasons: `natural_smile`,
`neutral_relaxed`, `lopsided_smile`, `mid_speech_mouth`, `brow_tension`,
`turned_away`.

**Burst-relative stability (`people.py`).** Faces are tracked across a burst by greedy
matching of normalised face centres (bursts are taken from one spot; a moving subject
moves smoothly). For each person the median eye openness, mouth opening and lift across
the burst form a personal baseline. A frame where someone's openness drops below ~60 %
of their own median is a `half_blink`; a mouth opening far above their baseline without
a matching smile is a transient `mid_speech_mouth`. Each face gets a stability score
`exp(-deviation)`, so a naturally narrow-eyed person is not punished in every frame.
The tracker also records, per person, the frame where they look best: if no single
frame has everyone at their best, the report includes a compositing hint.

## 9. Motion blur, bokeh-aware sharpness and composition (`quality.py`)

**Bokeh-aware focus.** A local multi-scale focus map (noise-corrected tenengrad,
scale-ratio crispness, high-frequency spectral share) is read *where the subject is*:
inside face boxes when faces exist, otherwise on a saliency-weighted subject map built
without looking at sharpness. Smooth bokeh is therefore not "blur", and back-focus
(sharp background, soft subject) is caught.

**Directional motion blur.** Defocus is isotropic; motion blur removes detail along one
direction only. Two independent measurements on the subject region:

1. **Spectral anisotropy:** the windowed power spectrum's high-frequency energy is
   binned by orientation; motion blur leaves a deep notch along the blur direction
   (sinc nulls), so `1 - min/max` of the directional energy is high.
2. **Directional gradient drop-off:** the structure tensor's coherence plus the ratio
   of gradient energy perpendicular vs parallel to the dominant direction.

The two are fused into `motion_blur` in [0, 1] with an estimated `motion_angle`; it only
counts as blur when subject sharpness is also reduced, so naturally striped textures
(which are sharp) are not flagged.

**Face-anchored rule of thirds.** With people present, composition is judged on the
eyes and faces: the eye line near the upper third (power-point proximity), headroom
between ~4 % and ~30 % of frame height, group centre near the centre or a vertical third,
and a penalty for faces cut by the frame edge (`face_cropped`). Without faces, the
saliency-centroid thirds score from the subject map is used.

## 10. Embeddings and perceptual hashes (`embeddings.py`)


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

## 11. Burst and duplicate clustering (`cluster.py`)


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

## 12. Best-frame ranker and group consensus (`selector.py`)

Sub-scores in [0, 1]: `sharpness` (min over faces, motion-penalised), `eyes`
(`0.65 * min + 0.35 * mean` openness across faces), `expression` (`0.5 * min + 0.5 * mean`
with burst stability), `composition`, `exposure`, `color`.

| Weight | with faces | without faces |
| --- | --- | --- |
| sharpness | 0.26 | 0.40 |
| eyes | 0.24 | - |
| expression | 0.18 | - |
| composition | 0.14 | 0.20 |
| exposure | 0.12 | 0.25 |
| color | 0.06 | 0.15 |

**People gates** multiply the fused score so a single defect cannot be averaged away:
any blink x0.55, half-blink x0.8, mid-speech x0.8, face turned away x0.85, face motion
blur x0.6, face cropped x0.85. Inside each burst frames are ranked by the gated score;
the top frame is the **pick** unless it has a hard technical defect, close runners-up
are **maybe**, the rest **reject**, all with reasons. An MMR pass over picks gives a
diverse highlights set.

## 13. Preference learning (`preference.py`)


A photographer's taste is mostly a re-weighting of interpretable features (some like
contrast, some like airy high-key). best-shot fits an L2-regularised logistic regression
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

## 14. Outputs


- **report.json**: config, timings, clusters and every frame's features, scores,
  decision and reasons. It is the stable interface for other tools.
- **XMP sidecars**: valid RDF/XML with `xmp:Rating`, `xmp:Label`, `dc:subject`,
  `lr:hierarchicalSubject` and `darktable:colorlabels`, plus scores in a
  `best-shot:` namespace. Existing sidecars are merged, not replaced: foreign
  properties survive, the old file is copied to `.xmp.bak` first, and `--dry-run` only
  reports the plan. Naming follows darktable (`IMG_1.jpg.xmp`) or Lightroom
  (`IMG_1.xmp`).
- **gallery.html**: one file, no network. Thumbnails and focus heatmaps are embedded as
  base64. Keyboard: arrows to move, P pick, X reject, U unflag, 1-5 stars, H heatmap,
  C compare with the burst hero, F filter. "Export picks" downloads the JSON that
  `best-shot train-prefs` consumes, closing the learning loop.

The contact sheet overlays each face box coloured by state (green: eyes open and
natural, amber: weak expression, red: blink), shows `3/3 eyes open` / `1/3 blinking`,
the expression, motion-blur and composition scores, and toggles a rule-of-thirds grid
(`G`) and focus heatmap (`H`).

## 15. Performance budget

Target on a laptop CPU at 1024 px analysis size: full per-frame analysis (quality,
faces, eyes, expression, hashes, embedding) under 100 ms single-threaded, scaled across
a thread pool; a warm re-rank from the cache above 1,000 frames/s. Face analysis works on
small crops, so its cost grows with the number of faces, not the megapixels.

## 16. Testing strategy

- **Unit tests** per detector on rendered faces with known eye openness, smile, mouth
  opening, yaw and blur direction (including several skin tones).
- **Property tests**: openness is monotone in rendered eyelid aperture; motion-blur score
  is monotone in kernel length and ignores isotropic defocus; thirds score peaks on the
  third line.
- **End-to-end**: synthetic group and moving-subject bursts with exact ground truth hero
  frames; the ranker must pick the hero and flag the blink / mid-speech / blur frames.
- **Benchmarks** (`best-shot benchmark`): blink detection precision/recall, mid-speech
  detection, motion-blur vs bokeh separation, burst best-frame accuracy against a naive
  sharpest-frame baseline, throughput and cache speed-up.
- CI runs ruff, ruff format, mypy (strict) and pytest on Python 3.11 and 3.12, plus an
  end-to-end demo job.
