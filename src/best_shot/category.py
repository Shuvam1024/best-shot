"""What a set of similar photos is about: people, an animal, or a scene.

The category decides which signals matter when frames are compared (eyes and
expression for people, head sharpness and the peak of the movement for animals, light
and the horizon for scenes). It is decided per frame from the face and subject boxes
and then per set by majority, so one frame where the dog ran out of shot does not turn
a dog burst into a landscape.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Literal

from .objects import MIN_SCORE, Box, Subject

Category = Literal["people", "animal", "scene"]
PRIORITY: tuple[Category, ...] = ("people", "animal", "scene")

MIN_FACE_AREA = 0.005  # a face covering 0.5 % of the frame is a subject, not a bystander
MIN_PERSON_AREA = 0.02
# A person counts as the subject next to an animal only if they are at least this large
# relative to it (a rider on a jumping horse is not a portrait).
PERSON_VS_ANIMAL = 1 / 3
# A face this many times smaller than the main animal belongs to a rider or handler, not
# to the subject (measured: rider on a show jumper ~49x, owner holding a dog ~16-23x).
FACE_VS_ANIMAL = 30.0
# Several confidently detected people make a group photo even when faces are too small
# to read (a team or a class photo from a distance).
CROWD_MIN = 3
CROWD_SCORE = 0.5


def _area(b: Box) -> float:
    return b[2] * b[3]


def frame_category(faces: Sequence[Box], subjects: Sequence[Subject]) -> Category:
    kept = [s for s in subjects if s.score >= MIN_SCORE]
    animal = max((s.area for s in kept if s.is_animal), default=0.0)
    person = max((s.area for s in kept if s.label == "person"), default=0.0)
    face = max((_area(b) for b in faces), default=0.0)
    if face >= MIN_FACE_AREA and face * FACE_VS_ANIMAL >= animal:
        return "people"
    if sum(1 for s in kept if s.label == "person" and s.score >= CROWD_SCORE) >= CROWD_MIN:
        return "people"
    if person >= MIN_PERSON_AREA and person >= PERSON_VS_ANIMAL * animal:
        return "people"
    if animal > 0:
        return "animal"
    return "scene"


def set_category(frames: Sequence[Category]) -> Category:
    if not frames:
        return "scene"
    counts = Counter(frames)
    return max(PRIORITY, key=lambda c: (counts[c], -PRIORITY.index(c)))


def subject_box(
    category: Category, faces: Sequence[Box], subjects: Sequence[Subject]
) -> Box | None:
    """The region the frame should be judged on: the faces, the main animal, or None."""
    kept = [s for s in subjects if s.score >= MIN_SCORE]
    if category == "people":
        boxes = list(faces) or [s.box for s in kept if s.label == "person"][:1]
        if not boxes:
            return None
        x0 = min(b[0] for b in boxes)
        y0 = min(b[1] for b in boxes)
        x1 = max(b[0] + b[2] for b in boxes)
        y1 = max(b[1] + b[3] for b in boxes)
        return (x0, y0, x1 - x0, y1 - y0)
    if category == "animal":
        animals = sorted((s for s in kept if s.is_animal), key=lambda s: -s.area)
        return animals[0].box if animals else None
    return None
