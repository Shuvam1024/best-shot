# Running Tiebreak in a browser

Notes for a client-side port: photos never leave the device, and the server only serves static files. The Python package stays the reference implementation; a port should reproduce its decisions on the same photos.

## What has to run

| Stage | Python today | In the browser |
|---|---|---|
| Decode and orient | Pillow (JPEG draft mode to 1024 px), EXIF orientation; pillow-heif for HEIC | `createImageBitmap` with `imageOrientation: "from-image"` and `resizeWidth`/`resizeHeight`. HEIC decodes natively only in Safari; elsewhere it needs a libheif WebAssembly build |
| Image features | NumPy: focus map, motion (directional gradient energy), exposure, composition, colour, noise sigma | Plain typed-array code in a Web Worker. Every feature is a few convolutions and histograms; WebAssembly SIMD helps but is not required |
| Horizon tilt | Structure tensor on the 480 px thumbnail | Same, on the same thumbnail size, so angles match |
| Faces | YuNet finds boxes; each face is cropped to 256 x 256 for the MediaPipe Face Landmarker (478 landmarks, 52 blendshapes) | `@mediapipe/tasks-vision` `FaceLandmarker` loads the same `face_landmarker.task`. YuNet runs in onnxruntime-web (WASM) from the same ONNX file |
| Animals and people | EfficientDet-Lite0 **float16**, score threshold 0.3, up to 12 boxes, at 1024 px | `@mediapipe/tasks-vision` `ObjectDetector` with the same `.tflite` |
| Grouping | Capture time, dHash/pHash, a spectral embedding, union-find, average linkage | Plain code |
| Ranking and reasons | `selector.py`, `objective.py`, `reasons.py` | Port as-is; keep thresholds in one shared constants file and the reason codes identical, so report text matches |
| Cache | SQLite keyed by content hash and detector version | IndexedDB with the same key: hash plus `FACES_VERSION`, `OBJECTS_VERSION` and `QUALITY_VERSION` |

## Models

All files are fetched once and can be cached by a service worker. URLs and SHA-256 hashes are pinned in [`src/best_shot/models.py`](../src/best_shot/models.py).

| Model | File | Size | License |
|---|---|---|---|
| YuNet face detector | `face_detection_yunet_2023mar.onnx` (opencv_zoo, pinned commit) | 0.23 MB | MIT |
| MediaPipe Face Landmarker | `face_landmarker.task` | 3.8 MB | Apache-2.0 |
| EfficientDet-Lite0, float16 | `efficientdet_lite0.tflite`, float16 build (saved locally as `efficientdet_lite0_fp16.tflite`) | 7.3 MB | Apache-2.0 |

About 11 MB in total. Load the face models only when a set looks like people, and the detector only when it is needed, to keep the first run light.

## Things that bit the Python version

- **Use the float16 EfficientDet.** The int8 build gives different boxes for the same image from run to run on the XNNPACK CPU path (9 distinct outputs in 30 runs), including phantom high-score boxes. That flips sets between people, animal and scene. The float16 build is deterministic and takes about 55 ms per frame at 1024 px on a server CPU.
- **Head turn comes from eye foreshortening, not the nose.** Reading yaw from the nose position between contour points saturates at three-quarter view and calls ordinary poses "turned away".
- **Small faces are unknown, not open or closed.** Below 40 px face height, beyond |yaw| 0.8, or behind dark glasses, eyes are "unknown" (scored as neutral 0.75). For faces below 40 px, mouth and head turn are ignored too.
- **Grain is judged relative to brightness and to the other frames.** Darkening a frame lowers its noise reading, and a blurred frame reads as almost noise-free, so compare noise normalised by mean brightness against the median of the other frames.
- **JPEG quality is read from the file's quantization table.** In the browser that means parsing the DQT segment from the original bytes before decoding; skip it for PNG, HEIC and video frames.

## Budget

- Memory: decode one frame at a time at 1024 px (about 3 MB as RGBA) and keep only the features and a 480 px thumbnail per frame.
- Work: run analysis in a pool of Web Workers (`navigator.hardwareConcurrency` minus one), with one MediaPipe task instance per worker.
- Check: run `best-shot eval` on a folder, run the port on the generated sets, and compare keepers and reasons with `metrics.json`.
