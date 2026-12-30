# Changelog

## 0.3.0 (2026-12-30)

Tiebreak: the best frame from any set of similar photos, with a plain-English reason for every frame.

- **Every set gets a keeper.** Sets where nothing clears the bar keep their strongest frame, marked "the strongest of a weak set" with its remaining flaws listed. With no clear winner, a frame without a hard defect is preferred.
- **People, animals and scenes.** Each set is sorted by its content. Animal sets are judged on the animal's focus and edge cuts, scene sets on horizon tilt, and people sets on faces, eyes and expressions.
- **Set-relative judging.** Frames lose for being softer, darker, grainier, more tilted or more compressed than the others in their set; close calls are marked.
- **One reason vocabulary.** "Kept: …" and "Lost to X: …" lines in the terminal, the contact sheet and `report.json` (`why`, `best`, `close_to`).
- **Eyes unknown.** Tiny, profile and sunglassed faces get no guessed blink; for tiny faces the mouth and head turn are ignored too.
- **Trained detectors** with the `detect` extra: YuNet, the MediaPipe Face Landmarker and EfficientDet-Lite0 (float16), downloaded on first use and checked against pinned hashes. `best-shot models` lists or fetches them.
- **HEIC/HEIF** photos with the new `heic` extra.
- **`best-shot eval`** measures picks on copies of your own photos with known defects, against the sharpest-frame and random baselines, and writes a contact sheet of the misses.

## 0.2.0

- Renamed from burstpick to best-shot (module `best_shot`, command `best-shot`). The `burstpick` command still works and will be removed in 0.4. Old XMP sidecars and preference models are read and migrated.
