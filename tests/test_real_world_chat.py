"""Checks behind the ``real-world-chat`` tests: how a reply arrives, not its topic."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from skulk_test_harness.client import ChatExecution, SkulkClient
from skulk_test_harness.models import (
    GenerationMetrics,
    HarnessConfig,
    PromptTest,
    SuccessCriteria,
)
from skulk_test_harness.orchestrator import HarnessRunner, _repetition_loop
from skulk_test_harness.specs import load_test_sets


def _reply(
    text: str,
    *,
    finish_reason: str | None = "stop",
    tokens: int | None = 50,
    ttft_s: float = 0.5,
    gap_s: float = 0.1,
) -> ChatExecution:
    return ChatExecution(
        text=text,
        reasoning_text="",
        tool_calls=[],
        metrics=GenerationMetrics(
            elapsed_s=2.0,
            ttft_s=ttft_s,
            output_chars=len(text),
            generated_chars=len(text),
            finish_reason=finish_reason,
            max_text_gap_s=gap_s,
            skulk_generation_tokens=tokens,
        ),
        command_id=None,
        raw_events=[],
    )


class _ScriptedClient:
    """Returns prepared replies in order and remembers what was asked."""

    def __init__(self, *replies: ChatExecution) -> None:
        self._replies = list(replies)
        self.requests: list[dict[str, object]] = []

    def stream_chat(self, **request: object) -> ChatExecution:
        self.requests.append(request)
        return self._replies.pop(0)


def _run(
    tmp_path: Path, test: PromptTest, *replies: ChatExecution
) -> tuple[list[str], _ScriptedClient]:
    client = _ScriptedClient(*replies)
    result = HarnessRunner(
        config=HarnessConfig(), model_sets={}, test_sets={}
    )._run_test(
        client,  # type: ignore[arg-type]
        model_id="org/chat",
        test=test,
        repetition=1,
        artifact_dir=tmp_path,
    )
    messages = [issue.message for issue in result.issues]
    assert result.passed is (not messages)
    return messages, client


def _sent_body(*, max_tokens: int | None) -> tuple[dict[str, object], ChatExecution]:
    bodies: list[dict[str, object]] = []
    stream = (
        'data: {"choices":[{"delta":{"content":"Hello"},"finish_reason":null}]}\n\n'
        'data: {"choices":[{"delta":{"content":" there"},"finish_reason":null}]}\n\n'
        'data: {"choices":[{"delta":{"content":""},"finish_reason":"length"}]}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, text=stream)

    client = SkulkClient("http://skulk.test")
    client._client = httpx.Client(
        base_url="http://skulk.test", transport=httpx.MockTransport(handler)
    )
    with client:
        execution = client.stream_chat(
            model_id="org/chat",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=max_tokens,
            temperature=None,
            top_p=None,
        )
    return bodies[0], execution


def test_no_output_limit_is_sent_when_none_is_asked_for() -> None:
    omitted, execution = _sent_body(max_tokens=None)
    explicit, _ = _sent_body(max_tokens=64)

    assert "max_tokens" not in omitted
    assert explicit["max_tokens"] == 64
    assert execution.text == "Hello there"
    assert execution.metrics.finish_reason == "length"
    assert execution.metrics.max_text_gap_s is not None


def test_run_leaves_the_limit_out_only_when_the_test_says_so(tmp_path: Path) -> None:
    _, omitting = _run(
        tmp_path, PromptTest(name="a", prompt="hi", omit_max_tokens=True), _reply("ok")
    )
    _, ordinary = _run(tmp_path, PromptTest(name="b", prompt="hi"), _reply("ok"))

    assert omitting.requests[0]["max_tokens"] is None
    assert ordinary.requests[0]["max_tokens"] == 512


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (_reply("done"), []),
        (
            _reply("cut o", finish_reason="length", tokens=4096),
            ["Reply was cut off by an output limit"],
        ),
        (
            _reply("gone", finish_reason=None),
            ["Reply stream ended without a finish reason"],
        ),
        (_reply("late", ttft_s=61), ["Reply took too long to start"]),
        (_reply("froze", gap_s=21), ["Reply froze partway through"]),
        (_reply("same again. " * 60), ["The reply got stuck repeating itself"]),
    ],
)
def test_delivery_faults_a_person_would_notice(
    tmp_path: Path, reply: ChatExecution, expected: list[str]
) -> None:
    test = PromptTest(
        name="delivery",
        prompt="hi",
        success=SuccessCriteria(
            required_finish_reasons=["stop"],
            max_first_byte_s=60,
            max_text_gap_s=20,
            forbid_repetition_loop=True,
        ),
    )

    messages, _ = _run(tmp_path, test, reply)

    assert messages == expected


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (_reply("long", tokens=9000), None),
        (_reply("short", tokens=80), "The model ended its reply early by itself"),
        (_reply("?", tokens=None), "Skulk reported no generated token count"),
    ],
)
def test_a_short_reply_never_counts_as_proof_of_a_long_one(
    tmp_path: Path, reply: ChatExecution, expected: str | None
) -> None:
    test = PromptTest(
        name="long", prompt="hi", success=SuccessCriteria(min_completion_tokens=4200)
    )

    messages, _ = _run(tmp_path, test, reply)

    assert len(messages) == (expected is not None)
    if expected is not None:
        assert messages[0].startswith(expected)


def test_conversation_carries_history_and_checks_every_reply(tmp_path: Path) -> None:
    test = PromptTest(
        name="conversation",
        system="Be brief.",
        prompt="one",
        conversation=["two", "three"],
        success=SuccessCriteria(
            required_finish_reasons=["stop"], required_substrings=["third"]
        ),
    )

    messages, client = _run(
        tmp_path,
        test,
        _reply("first"),
        _reply("second", finish_reason="length"),
        _reply("third"),
    )

    # The cut-off middle reply fails the test although the last one is fine.
    assert messages == ["Reply was cut off by an output limit"]
    assert client.requests[2]["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "first"},
        {"role": "user", "content": "two"},
        {"role": "assistant", "content": "second"},
        {"role": "user", "content": "three"},
    ]


def test_ordinary_long_text_is_not_a_repetition_loop() -> None:
    table = "| a | b |\n|---|---|\n" + "".join(
        f"| row {n} | {n * n} |\n" for n in range(200)
    )
    code = "".join(f"    total += values[{n}]\n" for n in range(200))
    numbers = "\n".join(str(n) for n in range(1, 2001))

    for text in ("", "short", table, code, numbers, "x" * 300):
        assert _repetition_loop(text) is None
    assert _repetition_loop("An answer. " + "I am not sure. " * 40) is not None
    assert _repetition_loop("word " * 200) is not None


@pytest.mark.parametrize(
    "fields",
    [
        {"kind": "audio_speech", "omit_max_tokens": True},
        {"kind": "concurrent", "conversation": ["next"]},
        {"kind": "cancel", "success": {"required_finish_reasons": ["stop"]}},
        {"conversation": ["next"], "tools": [{"type": "function"}]},
    ],
)
def test_options_a_test_kind_would_ignore_are_refused(
    fields: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        PromptTest.model_validate({"name": "x", "prompt": "hi", **fields})


@pytest.mark.parametrize(
    "path", ["configs/test_sets.yaml", "examples/foxlight/test_sets.yaml"]
)
def test_real_world_set_never_sets_a_limit_and_always_checks_the_ending(
    path: str,
) -> None:
    tests = load_test_sets(Path(path)).test_sets["real-world-chat"].tests

    assert len(tests) == 7
    for test in tests:
        assert test.omit_max_tokens, test.name
        assert test.success.required_finish_reasons == ["stop"], test.name
    assert max(test.success.min_completion_tokens for test in tests) > 4096
