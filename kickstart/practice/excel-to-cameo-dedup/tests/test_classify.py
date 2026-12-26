"""Tests for the threshold classifier and Verdict rendering."""
from __future__ import annotations

from check_candidates import (
    DUPLICATE_THRESHOLD,
    LABEL_DUP,
    LABEL_NEW,
    LABEL_UNK,
    UNCERTAIN_THRESHOLD,
    Verdict,
    _truncate,
    classify,
)


def test_classify_duplicate():
    assert classify(0.0) == LABEL_DUP
    assert classify(DUPLICATE_THRESHOLD - 0.01) == LABEL_DUP


def test_classify_uncertain_boundary_at_duplicate_threshold():
    # Exactly at the duplicate boundary -> no longer a duplicate.
    assert classify(DUPLICATE_THRESHOLD) == LABEL_UNK


def test_classify_uncertain_mid_range():
    midpoint = (DUPLICATE_THRESHOLD + UNCERTAIN_THRESHOLD) / 2
    assert classify(midpoint) == LABEL_UNK


def test_classify_new_above_uncertain_threshold():
    assert classify(UNCERTAIN_THRESHOLD) == LABEL_NEW
    assert classify(1.5) == LABEL_NEW


def test_thresholds_are_monotonically_ordered():
    assert DUPLICATE_THRESHOLD < UNCERTAIN_THRESHOLD


def test_truncate_keeps_short_strings_whole():
    assert _truncate("short enough") == "short enough"


def test_truncate_cuts_and_appends_ellipsis():
    long = "x" * 200
    truncated = _truncate(long, width=50)
    assert len(truncated) == 50
    assert truncated.endswith("...")


def test_truncate_strips_newlines():
    assert "\n" not in _truncate("a\nb\nc")


def test_verdict_is_frozen_dataclass():
    v = Verdict(
        candidate_id="X",
        candidate_text="t",
        best_match_id="Y",
        best_match_text="u",
        distance=0.1,
        label=LABEL_DUP,
    )
    # Frozen: assignment raises.
    import pytest

    with pytest.raises((AttributeError, TypeError)):
        v.distance = 0.2  # type: ignore[misc]
