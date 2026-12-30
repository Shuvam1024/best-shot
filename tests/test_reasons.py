from __future__ import annotations

from best_shot import reasons as R


def test_keeper_sentence() -> None:
    line = R.sentence(["all_eyes_open", "sharpest_in_set", "close_call"], best=True)
    assert line == (
        "Kept: everyone's eyes are open; the sharpest frame in the set. "
        "A close call: the runner-up is nearly as good"
    )


def test_weak_set_keeper_still_names_its_flaws() -> None:
    line = R.sentence(["underexposed", "best_available"], best=True)
    assert "strongest of a weak set" in line and "too dark" in line


def test_loser_sentence() -> None:
    line = R.sentence(
        ["blink_detected", "softer_than_keeper", "burst_runner_up"], False, "IMG_2.jpg"
    )
    assert (
        line
        == "Lost to IMG_2.jpg: someone is blinking; softer than the keeper; a better frame of the same moment exists"
    )
    assert R.sentence([], False, "a.jpg") == "Lost to a.jpg: scored lower overall"


def test_unknown_code_degrades_to_words() -> None:
    assert R.text("some_new_code") == "some new code"


def test_flaws_the_keeper_shares_are_not_why_a_frame_lost() -> None:
    line = R.sentence(
        ["weak_composition", "blink_detected"], False, "k.jpg", keeper_reasons=["weak_composition"]
    )
    assert line == "Lost to k.jpg: someone is blinking"


def test_weak_set_keeper_leads_with_the_caveat() -> None:
    line = R.sentence(
        ["all_eyes_open", "best_balance", "best_available", "underexposed"], best=True
    )
    assert line.startswith("Kept: the strongest of a weak set")


def test_a_keeper_always_names_its_own_flaws() -> None:
    line = R.sentence(["all_eyes_open", "mid_speech_mouth", "turned_away"], best=True)
    assert (
        line
        == "Kept: everyone's eyes are open (still: someone is caught mid-word; someone is turned away from the camera)"
    )


def test_a_near_duplicate_is_not_also_called_a_runner_up() -> None:
    line = R.sentence(
        ["burst_runner_up", "near_duplicate", "softer_than_keeper"], best=False, keeper="k.jpg"
    )
    assert line == "Lost to k.jpg: near-identical to the chosen frame; softer than the keeper"
