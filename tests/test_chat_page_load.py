"""The chat page check: its scripted reply and how a measurement is judged."""

import ast
from typing import Any

import pytest

from skulk_test_harness.chat_page_load import (
    REPLY_END_MARKER,
    judge_chat_page_load,
    scripted_reply,
)

#: Close to what the fixed page measures.
_HEALTHY: dict[str, Any] = {
    "model_id": "model",
    "duration_s": 34.0,
    "blocked_ms": 100.0,
    "longest_block_ms": 100.0,
    "typing_ms": [15.0, 17.0, 90.0],
    "reply_complete": True,
    "sent_output_limit": False,
}


def test_scripted_reply_is_a_long_coding_answer_that_ends_with_the_marker() -> None:
    reply = scripted_reply()
    assert len(reply) > 30_000
    assert reply.endswith(REPLY_END_MARKER)
    ast.parse(reply.split("```python\n")[1].split("```")[0])


def test_a_page_that_keeps_up_passes() -> None:
    evidence = judge_chat_page_load(**_HEALTHY)
    assert evidence.passed
    assert evidence.message is None
    assert evidence.typing_median_ms == 17


def test_the_skulk_2_5_1_page_fails_for_both_reasons() -> None:
    # Measured on the 2.5.1 page with this exact reply.
    evidence = judge_chat_page_load(
        **(_HEALTHY | {"blocked_ms": 6_324.0, "typing_ms": [140.0, 147.0, 398.0]})
    )
    assert not evidence.passed
    assert "unresponsive for 19%" in (evidence.message or "")
    assert "147 ms" in (evidence.message or "")


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"reply_complete": False}, "never appeared"),
        ({"sent_output_limit": True}, "output limit"),
        ({"sent_output_limit": None}, "output limit"),
        ({"typing_ms": []}, "nothing could be typed"),
        ({"duration_s": 0.0}, "unresponsive"),
    ],
)
def test_one_problem_is_enough_to_fail(change: dict[str, Any], reason: str) -> None:
    evidence = judge_chat_page_load(**(_HEALTHY | change))
    assert not evidence.passed
    assert reason in (evidence.message or "")
