from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from best_shot import category as C
from best_shot.objects import Subject


def _face(area: float) -> tuple[float, float, float, float]:
    side = area**0.5
    return (0.4, 0.3, side, side)


def test_a_visible_face_makes_a_people_frame() -> None:
    assert C.frame_category([_face(0.01)], []) == "people"


def test_tiny_faces_alone_do_not_make_a_people_frame() -> None:
    assert C.frame_category([_face(0.001)], []) == "scene"


def test_a_person_seen_from_behind_still_counts() -> None:
    person = Subject("person", 0.8, (0.3, 0.2, 0.3, 0.6))
    assert C.frame_category([], [person]) == "people"


def test_an_animal_without_faces_is_an_animal_frame() -> None:
    dog = Subject("dog", 0.7, (0.2, 0.4, 0.3, 0.3))
    assert C.frame_category([], [dog]) == "animal"


def test_a_much_larger_animal_beats_a_small_bystander() -> None:
    horse = Subject("horse", 0.8, (0.1, 0.1, 0.7, 0.7))
    rider = Subject("person", 0.6, (0.3, 0.05, 0.12, 0.2))
    assert C.frame_category([], [horse, rider]) == "animal"


def test_a_rider_s_small_face_does_not_turn_a_horse_jump_into_a_portrait() -> None:
    horse = Subject("horse", 0.74, (0.1, 0.3, 0.6, 0.47))  # ~28 % of the frame
    assert C.frame_category([_face(0.0057)], [horse]) == "animal"


def test_a_person_with_their_dog_is_still_a_portrait() -> None:
    dog = Subject("dog", 0.6, (0.1, 0.4, 0.7, 0.7))  # ~49 % of the frame
    assert C.frame_category([_face(0.022)], [dog]) == "people"


def test_a_clearly_detected_crowd_is_people_even_with_tiny_faces() -> None:
    crowd = [Subject("person", 0.98, (0.1 * i, 0.5, 0.05, 0.1)) for i in range(5)]
    assert C.frame_category([], crowd) == "people"


def test_low_confidence_and_non_animal_objects_are_ignored() -> None:
    assert C.frame_category([], [Subject("dog", 0.2, (0, 0, 0.5, 0.5))]) == "scene"
    assert C.frame_category([], [Subject("chair", 0.9, (0, 0, 0.5, 0.5))]) == "scene"


def test_set_category_is_the_majority_with_people_first_on_ties() -> None:
    assert C.set_category(["animal", "animal", "scene"]) == "animal"
    assert C.set_category(["people", "animal"]) == "people"
    assert C.set_category(["scene", "animal"]) == "animal"
    assert C.set_category([]) == "scene"


def test_subject_box_prefers_faces_then_the_main_animal() -> None:
    dog = Subject("dog", 0.7, (0.2, 0.4, 0.3, 0.3))
    union = C.subject_box("people", [(0.1, 0.1, 0.1, 0.1), (0.5, 0.2, 0.1, 0.1)], [])
    assert union == pytest.approx((0.1, 0.1, 0.5, 0.2))
    assert C.subject_box("animal", [], [dog]) == dog.box
    assert C.subject_box("scene", [], []) is None


TESTSETS = os.environ.get("BEST_SHOT_TESTSETS")


@pytest.mark.skipif(not TESTSETS, reason="set BEST_SHOT_TESTSETS to the licensed CC test sets")
def test_cc_sets_get_the_category_of_their_content() -> None:
    from best_shot.faces import get_face_backend
    from best_shot.objects import get_subject_detector

    faces = get_face_backend("landmarker")
    objects = get_subject_detector()
    assert objects is not None
    wrong = []
    # people-group-nasa mixes aerial formation shots with ground shots; it is a grouping
    # test (it should split), so it has no single expected category.
    mixed = {"people-group-nasa"}
    for d in sorted(p for p in Path(str(TESTSETS)).iterdir() if p.is_dir() and p.name not in mixed):
        expected = d.name.split("-", 1)[0]
        cats = []
        for f in sorted(d.glob("*.jpg")):
            img = Image.open(f).convert("RGB")
            img.thumbnail((1024, 1024))
            rgb = np.asarray(img)
            boxes = [x.box for x in faces.detect(rgb)]
            cats.append(C.frame_category(boxes, objects.detect(rgb)))
        got = C.set_category(cats)
        if got != expected:
            wrong.append((d.name, got, cats))
    assert not wrong, wrong
