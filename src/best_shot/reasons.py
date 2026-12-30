"""The fixed, plain-English vocabulary every pick and loss is explained with.

Every reason code the selector can emit has one sentence here; tests enforce it. Keep the
wording short, concrete and free of jargon: it is shown to people as is.
"""

from __future__ import annotations

from collections.abc import Sequence

REASON_TEXT: dict[str, str] = {
    # Image defects (absolute).
    "soft_subject": "subject is not in sharp focus",
    "motion_blur": "directional motion blur (camera shake or subject movement)",
    "misfocus": "focus landed behind or in front of the subject",
    "clipped_highlights": "highlights are blown out",
    "crushed_shadows": "shadows are crushed to black",
    "underexposed": "frame is too dark",
    "overexposed": "frame is too bright",
    "flat_contrast": "low contrast / hazy tones",
    "jpeg_artifacts": "heavy JPEG compression (blocky, smeared detail)",
    "noisy": "grainier than the other frames",
    "weak_composition": "framing misses the rule of thirds / headroom",
    # People.
    "all_eyes_open": "everyone's eyes are open",
    "natural_smile": "natural, symmetric expressions",
    "blink_detected": "someone is blinking",
    "half_blink": "someone's eyes are half closed",
    "eyes_unknown": "some eyes can't be judged (too small, turned away or behind glasses)",
    "mid_speech_mouth": "someone is caught mid-word",
    "turned_away": "someone is turned away from the camera",
    "face_motion_blur": "a face is motion-blurred",
    "soft_face": "a face is softer than in the rest of the burst",
    "face_cropped": "a face is cut off by the frame edge",
    "face_not_found": "a face seen in the other frames can't be found (blurred, turned or hidden)",
    # Animals and scenes.
    "soft_animal": "the animal is softer than in the sharpest frame",
    "subject_cut_by_edge": "the subject runs into the frame edge",
    "tilted_horizon": "the horizon is tilted more than in the most level frame",
    # Compared with the keeper.
    "softer_than_keeper": "softer than the keeper",
    "eyes_less_open_than_keeper": "eyes less open than in the keeper",
    "weaker_expression_than_keeper": "a weaker expression than in the keeper",
    "darker_than_keeper": "darker than the keeper",
    "brighter_than_keeper": "brighter than the keeper",
    "weaker_framing_than_keeper": "weaker framing than the keeper",
    "near_duplicate": "near-identical to the chosen frame",
    "burst_runner_up": "a better frame of the same moment exists",
    "softer_than_burst": "noticeably softer than the sharpest frame in its burst",
    "low_score": "below the keep threshold",
    "slightly_behind": "scored lower overall",
    # Why the keeper won.
    "sharpest_in_set": "the sharpest frame in the set",
    "best_eyes_in_set": "the most open eyes in the set",
    "best_expression_in_set": "the best expressions in the set",
    "best_exposure_in_set": "the best exposure in the set",
    "best_framing_in_set": "the best framing in the set",
    "best_balance": "the best overall of its set",
    "best_available": "the strongest of a weak set (nothing here clears the bar)",
    "only_frame": "the only frame in its set",
    "close_call": "a close call: the runner-up is nearly as good",
}

KEEPER_REASONS = frozenset(
    {"all_eyes_open", "natural_smile", "sharpest_in_set", "best_eyes_in_set",
     "best_expression_in_set", "best_exposure_in_set", "best_framing_in_set",
     "best_balance", "best_available", "only_frame", "close_call"}
)  # fmt: skip


def text(code: str) -> str:
    return REASON_TEXT.get(code, code.replace("_", " "))


INFO_ONLY = frozenset({"eyes_unknown"})


def sentence(
    reasons: Sequence[str],
    best: bool,
    keeper: str | None = None,
    limit: int = 3,
    keeper_reasons: Sequence[str] = (),
) -> str:
    """One line for a person: why this frame was kept, or why it lost to the keeper.

    A loser's flaws that the keeper shares are left out: they are not why it lost.
    """
    if best:
        good = [r for r in reasons if r in KEEPER_REASONS and r != "close_call"]
        if "best_available" in good:  # lead with the caveat
            good = ["best_available", *[r for r in good if r != "best_available"]]
        bad = [r for r in reasons if r not in KEEPER_REASONS and r not in INFO_ONLY]
        parts = [text(r) for r in good[:2]]
        line = "Kept: " + "; ".join(parts) if parts else "Kept"
        if bad:  # a keeper's own flaws are part of the honest answer
            line += " (still: " + "; ".join(text(r) for r in bad[:2]) + ")"
        if "close_call" in reasons:
            line += ". " + text("close_call").capitalize()
        return line
    shared = set(keeper_reasons)
    bad = [r for r in reasons if r not in KEEPER_REASONS and r not in INFO_ONLY and r not in shared]
    if "near_duplicate" in bad:  # says the same thing, more precisely
        bad = [r for r in bad if r != "burst_runner_up"]
    lost = f"Lost to {keeper}" if keeper else "Not kept"
    if not bad:
        bad = ["slightly_behind"]
    line = lost + ": " + "; ".join(text(r) for r in bad[:limit])
    return line + (". " + text("close_call").capitalize() if "close_call" in reasons else "")
