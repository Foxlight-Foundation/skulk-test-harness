import asyncio
import base64
import hashlib
import io
import json
import math
import shlex
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Never, cast

import httpx
import pytest

from skulk_test_harness.client import (
    AudioSpeechExecution,
    AudioTranscriptionExecution,
    AudioVoiceMetadata,
    ChatExecution,
    ClusterApiOwner,
    DataPlaneDiagnosticsSnapshot,
    ProviderCapabilityDiagnosticsSnapshot,
    RealtimeTranscriptionExecution,
    SkulkApiError,
    SkulkClient,
    StreamingAudioTranscriptionExecution,
    VisionMediaDiagnosticsSnapshot,
    _extract_stream_delta,
    _extract_stream_logprobs,
)
from skulk_test_harness.models import (
    ExpectedToolCall,
    GenerationMetrics,
    HarnessConfig,
    Issue,
    ModelRef,
    ModelSelector,
    ModelSet,
    PlacementPolicy,
    PlacementResult,
    PromptImage,
    PromptTest,
    RunReport,
    RunSpec,
    SuccessCriteria,
    TestResult,
    ToolCallRecord,
    ToolMock,
)
from skulk_test_harness.models import (
    TestSet as HarnessTestSet,
)
from skulk_test_harness.orchestrator import (
    HarnessRunner,
    _catalog_entry_supports_realtime_audio,
    _clear_deferred_placement_issues,
    _first_chat_model_id,
    _first_stt_model_id,
    _first_translation_model_id,
    _messages_for_test,
    _pcm16_from_wav,
    _percentile,
    _placement_from_preview,
    _score_audio_output,
    _score_data_plane_diagnostics,
    _score_output,
    _score_realtime_provider_diagnostics,
    _score_streaming_audio_output,
    _score_transcript_fidelity,
    _select_catalog_models,
    _store_registry_entries,
    _test_applies_to_model,
    _tool_roundtrip_messages,
    _wav_from_pcm16,
    _word_error_rate,
)
from skulk_test_harness.reporting import ReportWriter, _markdown
from skulk_test_harness.specs import load_config, load_model_sets, load_test_sets


def _wav_bytes(*, channels: int = 1, sample_rate: int = 8_000) -> bytes:
    """Build a small valid PCM16 WAV fixture for speech unit tests."""

    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        frame = b"\x00\x01" * channels
        writer.writeframes(frame * 800)
    return output.getvalue()


def test_store_registry_entries_supports_live_entries_shape() -> None:
    registry = {
        "entries": [
            {"model_id": "mlx-community/Foo-4bit"},
            "bad",
            {"model_id": "mlx-community/Bar-8bit"},
        ]
    }

    assert _store_registry_entries(registry) == [
        {"model_id": "mlx-community/Foo-4bit"},
        {"model_id": "mlx-community/Bar-8bit"},
    ]


def test_public_and_foxlight_example_configs_load() -> None:
    root = Path(__file__).parents[1]
    public_path = root / "skulk-harness.example.yaml"
    foxlight_path = root / "examples/foxlight/skulk-harness.yaml"
    fresh_install_path = root / "examples/foxlight/fresh-install.example.yaml"
    stability_path = root / "examples/foxlight/skulk-harness.stability.example.yaml"

    assert public_path.exists()
    assert foxlight_path.exists()
    assert fresh_install_path.exists()
    assert stability_path.exists()

    public_config = load_config(public_path)
    foxlight_config = load_config(foxlight_path)
    fresh_install_config = load_config(fresh_install_path)
    stability_config = load_config(stability_path)

    assert public_config.api_base_url == "http://localhost:52415"
    assert public_config.model_sets_path == Path("configs/model_sets.yaml")
    assert public_config.required_data_transport is None
    assert public_config.cluster_nodes == {}
    assert foxlight_config.api_base_url == "http://kite1:52415"
    assert foxlight_config.model_sets_path == Path("examples/foxlight/model_sets.yaml")
    assert foxlight_config.test_sets_path == Path("examples/foxlight/test_sets.yaml")
    assert foxlight_config.required_data_transport == "zenoh"
    assert foxlight_config.cluster_nodes == {}
    fresh_install = fresh_install_config.fresh_install
    assert fresh_install is not None
    apple_audio = fresh_install.targets["apple-1"].dashboard_audio
    assert apple_audio is not None
    assert (
        apple_audio.speech_synthesis_model
        == "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-6bit"
    )
    assert apple_audio.expected_voice == "skulk"
    assert apple_audio.expected_language == "English"
    assert sorted(stability_config.cluster_nodes) == ["node-a", "node-b"]
    assert all(
        node.relaunch_command is not None
        for node in stability_config.cluster_nodes.values()
    )


def test_placement_from_preview_extracts_nodes_and_runners() -> None:
    preview = {
        "sharding": "Pipeline",
        "instance_meta": "MlxRing",
        "instance": {
            "MlxRingInstance": {
                "shardAssignments": {
                    "nodeToRunner": {"node-a": "runner-a"},
                    "runnerToShard": {"runner-a": {"PipelineShardMetadata": {}}},
                }
            }
        },
    }

    placement = _placement_from_preview("mlx-community/Foo", preview)

    assert placement.node_ids == ["node-a"]
    assert placement.runner_ids == ["runner-a"]
    assert placement.sharding == "Pipeline"
    assert placement.instance_meta == "MlxRingInstance"


def test_placement_preview_ignores_incidental_fabric_nodes() -> None:
    """Configured runs must choose only previews inside the eligible inventory."""

    def _preview(*node_ids: str) -> dict[str, object]:
        return {
            "sharding": "Pipeline",
            "instance_meta": "MlxRing",
            "instance": {
                "MlxRingInstance": {
                    "shardAssignments": {
                        "nodeToRunner": {
                            node_id: f"runner-{index}"
                            for index, node_id in enumerate(node_ids)
                        },
                        "runnerToShard": {},
                    }
                }
            },
        }

    class _PreviewClient:
        def get_placement_previews(
            self,
            _model_id: str,
            *,
            excluded_node_ids: list[str],
        ) -> list[dict[str, object]]:
            assert excluded_node_ids == []
            return [
                _preview("allowed", "incidental"),
                _preview("allowed"),
            ]

    runner = HarnessRunner(
        config=HarnessConfig(preview_settle_attempts=1),
        model_sets={},
        test_sets={},
    )

    chosen = runner._choose_preview_once(
        cast(SkulkClient, cast(object, _PreviewClient())),
        "mlx-community/Foo",
        PlacementPolicy(eligible_nodes=["allowed"]),
    )

    assert chosen is not None
    assert _placement_from_preview("mlx-community/Foo", chosen).node_ids == ["allowed"]


def test_minimum_placement_enforces_requested_node_width() -> None:
    """``min_nodes`` must apply to the default minimum strategy, not just exact."""

    def _preview(*node_ids: str) -> dict[str, object]:
        return {
            "sharding": "Tensor",
            "instance_meta": "MlxRing",
            "instance": {
                "MlxRingInstance": {
                    "shardAssignments": {
                        "nodeToRunner": {
                            node_id: f"runner-{index}"
                            for index, node_id in enumerate(node_ids)
                        },
                        "runnerToShard": {},
                    }
                }
            },
        }

    class _PreviewClient:
        def get_placement_previews(
            self,
            _model_id: str,
            *,
            excluded_node_ids: list[str],
        ) -> list[dict[str, object]]:
            assert excluded_node_ids == []
            return [
                _preview("node-a"),
                _preview("node-a", "node-b"),
                _preview("node-a", "node-b", "node-c"),
            ]

    runner = HarnessRunner(
        config=HarnessConfig(preview_settle_attempts=1),
        model_sets={},
        test_sets={},
    )

    chosen = runner._choose_preview_once(
        cast(SkulkClient, cast(object, _PreviewClient())),
        "mlx-community/Foo",
        PlacementPolicy(sharding="Tensor", min_nodes=2),
    )

    assert chosen is not None
    assert _placement_from_preview("mlx-community/Foo", chosen).node_ids == [
        "node-a",
        "node-b",
    ]


def test_placement_policy_rejects_inverted_node_width() -> None:
    """A qualification contract cannot have an impossible node-count range."""

    with pytest.raises(ValueError, match="min_nodes cannot be greater"):
        PlacementPolicy(min_nodes=3, max_nodes=2)


def test_preview_enforces_maximum_node_width() -> None:
    """Transient memory pressure must not silently widen a one-node cell."""

    class _PreviewClient:
        def get_placement_previews(
            self,
            _model_id: str,
            *,
            excluded_node_ids: list[str],
        ) -> list[dict[str, object]]:
            assert excluded_node_ids == []
            return [
                {
                    "sharding": "Pipeline",
                    "instance_meta": "MlxRing",
                    "instance": {
                        "MlxRingInstance": {
                            "shardAssignments": {
                                "nodeToRunner": {
                                    "node-a": "runner-a",
                                    "node-b": "runner-b",
                                },
                                "runnerToShard": {},
                            }
                        }
                    },
                }
            ]

    runner = HarnessRunner(
        config=HarnessConfig(preview_settle_attempts=1),
        model_sets={},
        test_sets={},
    )

    chosen = runner._choose_preview_once(
        cast(SkulkClient, cast(object, _PreviewClient())),
        "mlx-community/Foo",
        PlacementPolicy(max_nodes=1),
    )

    assert chosen is None


def test_exact_placement_does_not_fall_back_to_another_sharding_mode() -> None:
    """Qualification must fail preview selection instead of relabeling Pipeline."""

    class _PreviewClient:
        def get_placement_previews(
            self,
            _model_id: str,
            *,
            excluded_node_ids: list[str],
        ) -> list[dict[str, object]]:
            assert excluded_node_ids == []
            return [
                {
                    "sharding": "Pipeline",
                    "instance_meta": "MlxRing",
                    "instance": {
                        "MlxRingInstance": {
                            "shardAssignments": {
                                "nodeToRunner": {
                                    "node-a": "runner-a",
                                    "node-b": "runner-b",
                                },
                                "runnerToShard": {
                                    "runner-a": {"PipelineShardMetadata": {}},
                                    "runner-b": {"PipelineShardMetadata": {}},
                                },
                            }
                        }
                    },
                }
            ]

    runner = HarnessRunner(
        config=HarnessConfig(preview_settle_attempts=1),
        model_sets={},
        test_sets={},
    )

    chosen = runner._choose_preview_once(
        cast(SkulkClient, cast(object, _PreviewClient())),
        "mlx-community/Foo",
        PlacementPolicy(
            strategy="exact",
            sharding="Tensor",
            instance_meta="MlxRing",
            min_nodes=2,
        ),
    )

    assert chosen is None


def test_plan_does_not_reuse_instance_outside_eligible_inventory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dry run must describe the same eligible placement execution permits."""

    def _preview(*node_ids: str) -> dict[str, object]:
        return {
            "sharding": "Pipeline",
            "instance_meta": "MlxRing",
            "instance": {
                "MlxRingInstance": {
                    "shardAssignments": {
                        "nodeToRunner": {
                            node_id: f"runner-{index}"
                            for index, node_id in enumerate(node_ids)
                        },
                        "runnerToShard": {},
                    }
                }
            },
        }

    class _PlanClient:
        def __enter__(self) -> "_PlanClient":
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def detect_runner_state_drift(self) -> list[Issue]:
            return []

        def find_placements_for_model(self, _model_id: str) -> list[PlacementResult]:
            return [
                PlacementResult(
                    model_id="mlx-community/Foo",
                    instance_id="incidental-instance",
                    node_ids=["incidental"],
                    ready=True,
                )
            ]

        def get_placement_previews(
            self,
            _model_id: str,
            *,
            excluded_node_ids: list[str],
        ) -> list[dict[str, object]]:
            assert excluded_node_ids == ["incidental"]
            return [_preview("eligible")]

    runner = HarnessRunner(
        config=HarnessConfig(preview_settle_attempts=1),
        model_sets={},
        test_sets={},
    )
    monkeypatch.setattr(
        runner,
        "resolve_model_set",
        lambda *_args, **_kwargs: [
            ModelRef(model_id="mlx-community/Foo", source="explicit")
        ],
    )
    monkeypatch.setattr(runner, "_client", lambda: _PlanClient())
    from skulk_test_harness import orchestrator as orch

    monkeypatch.setattr(orch, "gather_fingerprint", lambda *_a, **_k: (None, []))

    report = runner.plan(
        RunSpec(
            model_set="any",
            test_set="any",
            placement=PlacementPolicy(
                eligible_nodes=["eligible"],
                excluded_nodes=["incidental"],
            ),
        )
    )

    assert report.placements[0].instance_id is None
    assert report.placements[0].node_ids == ["eligible"]


def test_score_output_accepts_single_file_asteroids_artifact() -> None:
    text = """```html
<!doctype html>
<html>
<body>
<canvas id="game"></canvas>
<script>
function loop(){ requestAnimationFrame(loop); }
addEventListener("keydown", () => {});
loop();
</script>
</body>
</html>
```"""
    issues = _score_output(
        "model",
        "asteroids",
        text,
        SuccessCriteria(
            min_code_block_chars=40,
            require_html_artifact=True,
            required_substrings=["canvas", "requestAnimationFrame"],
        ),
    )

    assert issues == []


def test_score_output_accepts_in_order_integer_sequence() -> None:
    text = "Sure: " + " ".join(str(n) for n in range(1, 31))
    issues = _score_output(
        "model",
        "coherence",
        text,
        SuccessCriteria(in_order_integers=30),
    )

    assert issues == []


def test_score_output_flags_transposed_integer_sequence() -> None:
    # 8 and 12 swapped, exactly what a per-token delivery reorder produces.
    order = list(range(1, 31))
    order[7], order[11] = order[11], order[7]
    text = " ".join(str(n) for n in order)

    issues = _score_output(
        "model",
        "coherence",
        text,
        SuccessCriteria(in_order_integers=30),
    )

    assert len(issues) == 1
    assert "ascending order" in issues[0].message
    # The transposition survives into the evidence: 12 now sits where 8 was.
    emitted_sequence = issues[0].evidence["emitted_sequence"]
    assert isinstance(emitted_sequence, list)
    assert emitted_sequence[7] == 12


def test_score_output_in_order_integers_ignores_absent_sequence() -> None:
    # Model answered something else; too few integers to judge ordering, so the
    # coherence criterion stays silent (min_chars/substrings cover content).
    issues = _score_output(
        "model",
        "coherence",
        "I would rather not count today.",
        SuccessCriteria(min_chars=0, in_order_integers=30),
    )

    assert issues == []


def test_score_output_accepts_numbered_structured_list() -> None:
    text = "1. first reason\n2. second reason\n3. third reason"
    issues = _score_output(
        "model",
        "structured-list",
        text,
        SuccessCriteria(min_chars=0, min_list_items=3),
    )

    assert issues == []


def test_score_output_accepts_unicode_bullet_structured_list() -> None:
    text = "• first reason\n• second reason\n• third reason"
    issues = _score_output(
        "model",
        "structured-list",
        text,
        SuccessCriteria(min_chars=0, min_list_items=3),
    )

    assert issues == []


def test_score_output_flags_too_few_structured_list_items() -> None:
    issues = _score_output(
        "model",
        "structured-list",
        "1. one item\nplain continuation",
        SuccessCriteria(min_chars=0, min_list_items=3),
    )

    assert len(issues) == 1
    assert "too few structured list items" in issues[0].message


def test_extract_stream_delta_captures_tool_calls() -> None:
    event: dict[str, object] = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "id": "call-weather",
                            "index": 0,
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": (
                                    '{"location": "Cedar Rapids, Iowa", '
                                    '"units": "fahrenheit"}'
                                ),
                            },
                        }
                    ]
                }
            }
        ]
    }

    content, reasoning, tool_calls = _extract_stream_delta(event)

    assert content == ""
    assert reasoning == ""
    assert len(tool_calls) == 1
    assert tool_calls[0].name == "get_weather"
    assert tool_calls[0].arguments == {
        "location": "Cedar Rapids, Iowa",
        "units": "fahrenheit",
    }


def test_score_output_accepts_expected_tool_calls() -> None:
    issues = _score_output(
        "model",
        "calculator",
        "",
        SuccessCriteria(
            min_chars=0,
            min_tool_calls=1,
            expected_tool_calls=[
                ExpectedToolCall(
                    name="calculate",
                    required_arguments=["expression"],
                    argument_substrings={"expression": "187"},
                )
            ],
        ),
        tool_calls=[
            ToolCallRecord(
                id="call-calculate",
                name="calculate",
                arguments_text='{"expression": "187 * 493"}',
                arguments={"expression": "187 * 493"},
                index=0,
            )
        ],
    )

    assert issues == []


def test_score_output_treats_tool_call_as_coherent_completion() -> None:
    issues = _score_output(
        "model",
        "tool-call-path",
        "",
        SuccessCriteria(min_chars=2),
        tool_calls=[
            ToolCallRecord(
                id="call-weather",
                name="get_weather",
                arguments_text='{"city": "San Francisco"}',
                arguments={"city": "San Francisco"},
                index=0,
            )
        ],
    )

    assert issues == []


def test_score_output_flags_marker_leak_in_reasoning_channel() -> None:
    # The Gemma channel parser must strip <|channel> markers from BOTH channels;
    # a marker surfacing in reasoning_content is a regression even when content
    # is clean. forbid_in_reasoning is on by default.
    issues = _score_output(
        "gemma",
        "reasoning-split",
        "They meet at 11:00 am.",
        SuccessCriteria(forbidden_substrings=["<|channel>", "<channel|>"]),
        reasoning_text="<|channel>thought\nlet me compute the closing speed",
    )

    assert len(issues) == 1
    assert "forbidden substring" in issues[0].message
    assert "reasoning" in issues[0].message


def test_score_output_marker_leak_ignored_when_forbid_in_reasoning_false() -> None:
    issues = _score_output(
        "gemma",
        "reasoning-split",
        "Clean visible answer.",
        SuccessCriteria(
            forbidden_substrings=["<|channel>"],
            forbid_in_reasoning=False,
        ),
        reasoning_text="<|channel>thought\nstill thinking",
    )

    assert issues == []


def test_score_output_requires_separated_reasoning_present() -> None:
    criteria = SuccessCriteria(min_chars=0, min_reasoning_chars=40)
    # Reasoning swallowed into content (empty reasoning channel) -> fail.
    swallowed = _score_output(
        "gemma", "reasoning-split", "long visible answer " * 10, criteria
    )
    assert len(swallowed) == 1
    assert "reasoning not split" in swallowed[0].message
    # Properly separated reasoning of sufficient length -> pass.
    split = _score_output(
        "gemma",
        "reasoning-split",
        "11:00 am.",
        criteria,
        reasoning_text="closing speed is 110 mph; remaining gap after 9:30 is 180 miles",
    )
    assert split == []


def test_score_output_accepts_reasoning_only_generated_text() -> None:
    criteria = SuccessCriteria(min_chars=0, min_generated_chars=40)

    issues = _score_output(
        "reasoning-model",
        "generated-presence",
        "",
        criteria,
        reasoning_text="reasoning-only generation can still be a healthy response",
    )

    assert issues == []

    empty = _score_output("reasoning-model", "generated-presence", "", criteria)
    assert len(empty) == 1
    assert "content + reasoning" in empty[0].message
    assert empty[0].evidence == {"content_chars": 0, "reasoning_chars": 0}


def test_score_output_throughput_floor_catches_silent_mtp_fallback() -> None:
    criteria = SuccessCriteria(min_chars=0, min_wall_tps=16.0)
    # Below the floor (a silent draft-mtp fallback) -> RED.
    slow = _score_output("served", "throughput", "ok", criteria, wall_tps=12.7)
    assert len(slow) == 1
    assert "below required floor" in slow[0].message
    assert slow[0].evidence["wall_tps"] == 12.7
    # At/above the floor (MTP active) -> pass.
    fast = _score_output("served", "throughput", "ok", criteria, wall_tps=28.0)
    assert fast == []
    # No measurable rate (failed/empty generation) -> the floor is skipped; the
    # content checks speak to that case instead.
    no_rate = _score_output("served", "throughput", "ok", criteria, wall_tps=None)
    assert no_rate == []


def test_score_audio_output_accepts_wav_bytes() -> None:
    audio = b"RIFF\x24\x00\x00\x00WAVEfmt " + (b"\x00" * 2048)

    issues = _score_audio_output(
        "tts-model",
        "speech",
        audio,
        SuccessCriteria(min_audio_bytes=1024),
        response_format="wav",
        media_type="audio/wav",
    )

    assert issues == []


def test_score_audio_output_flags_short_non_audio_response() -> None:
    issues = _score_audio_output(
        "tts-model",
        "speech",
        b"oops",
        SuccessCriteria(min_audio_bytes=1024),
        response_format="wav",
        media_type="application/json",
    )

    assert [issue.message for issue in issues] == [
        "Audio response shorter than required minimum (4 < 1024 bytes)",
        "Audio response had non-audio media type 'application/json'",
        "WAV response did not contain a RIFF/WAVE header",
    ]


def test_tool_roundtrip_messages_include_assistant_and_tool_results() -> None:
    issues = []
    messages = _tool_roundtrip_messages(
        [{"role": "user", "content": "weather?"}],
        [
            ToolCallRecord(
                id="call-weather",
                name="get_weather",
                arguments_text='{"location": "Cedar Rapids"}',
                arguments={"location": "Cedar Rapids"},
                index=0,
            )
        ],
        [ToolMock(name="get_weather", content='{"temperature_f":72}')],
        model_id="model",
        test_name="weather",
        issues=issues,
    )

    assert issues == []
    assert messages[-2]["role"] == "assistant"
    assert messages[-1] == {
        "role": "tool",
        "tool_call_id": "call-weather",
        "name": "get_weather",
        "content": '{"temperature_f":72}',
    }


def test_messages_for_test_builds_multimodal_content() -> None:
    test = PromptTest(
        name="vision",
        prompt="what color?",
        images=[PromptImage(url="data:image/png;base64,AAAA")],
    )

    messages = _messages_for_test(test)

    assert messages == [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AAAA"},
                },
                {"type": "text", "text": "what color?"},
            ],
        }
    ]


def test_prompt_test_model_scope_is_exact_and_defaults_to_all_models() -> None:
    generic = PromptTest(name="generic", prompt="hello")
    scoped = PromptTest(
        name="scoped",
        prompt="hello",
        model_ids=["org/ModelA", "org/ModelB"],
    )

    assert _test_applies_to_model(generic, "org/Anything") is True
    assert _test_applies_to_model(scoped, "org/ModelA") is True
    assert _test_applies_to_model(scoped, "org/ModelC") is False

    with pytest.raises(ValueError, match="must be non-empty"):
        PromptTest(name="empty-scope", prompt="hello", model_ids=[" "])
    with pytest.raises(ValueError, match="must be unique"):
        PromptTest(
            name="duplicate-scope",
            prompt="hello",
            model_ids=["org/ModelA", "org/ModelA"],
        )


def test_prompt_test_speech_seed_defaults_and_bounds() -> None:
    """Speech cells mirror dashboard sampling unless omission is explicit."""

    assert PromptTest(name="default-seed", prompt="hello").speech_seed == 42
    assert (
        PromptTest(name="omitted-seed", prompt="hello", speech_seed=None).speech_seed
        is None
    )
    assert (
        PromptTest(
            name="max-seed", prompt="hello", speech_seed=(2**32) - 1
        ).speech_seed
        == (2**32) - 1
    )
    with pytest.raises(ValueError):
        PromptTest(name="negative-seed", prompt="hello", speech_seed=-1)
    with pytest.raises(ValueError):
        PromptTest(name="overflow-seed", prompt="hello", speech_seed=2**32)


def test_served_spec_selector_matches_runtime_field() -> None:
    selector = (
        load_model_sets(Path(__file__).parents[1] / "configs/model_sets.yaml")
        .model_sets["served-spec-draft-eagle3"]
        .selectors[0]
    )
    catalog = [
        {"id": "org/plain", "runtime": {"served_spec_type": "draft_mtp"}},
        {"id": "org/eagle", "runtime": {"served_spec_type": "draft_eagle3"}},
    ]

    selected = _select_catalog_models(catalog, selector)

    assert [item["id"] for item in selected] == ["org/eagle"]


def test_capability_selector_matches_resolved_speech_flags() -> None:
    selector = ModelSelector(source="both", capabilities_any=["tts"])
    catalog = [
        {
            "id": "org/plain",
            "resolved_capabilities": {"supports_transcription": True},
        },
        {
            "id": "org/tts",
            "resolved_capabilities": {"supports_speech_synthesis": True},
        },
    ]

    selected = _select_catalog_models(catalog, selector)

    assert [item["id"] for item in selected] == ["org/tts"]


def test_streaming_audio_selector_requires_streaming_card_metadata() -> None:
    selector = ModelSelector(
        source="both",
        capabilities_any=["tts"],
        require_audio_streaming=True,
    )
    catalog = [
        {
            "id": "org/batch-tts",
            "capabilities": ["TextToSpeech"],
            "audio": {"kind": "tts", "supports_streaming": False},
        },
        {
            "id": "org/streaming-tts",
            "capabilities": ["TextToSpeech"],
            "audio": {"kind": "tts", "supports_streaming": True},
        },
    ]

    selected = _select_catalog_models(catalog, selector)

    assert [item["id"] for item in selected] == ["org/streaming-tts"]


def test_capability_selector_matches_raw_speech_aliases() -> None:
    tts_selector = ModelSelector(source="both", capabilities_any=["tts"])
    stt_selector = ModelSelector(source="both", capabilities_any=["stt"])
    catalog = [
        {"id": "org/text-to-speech", "capabilities": ["TextToSpeech"]},
        {"id": "org/speech-synthesis", "capabilities": ["speech_synthesis"]},
        {"id": "org/speech-to-text", "capabilities": ["SpeechToText"]},
    ]

    selected_tts = _select_catalog_models(catalog, tts_selector)
    selected_stt = _select_catalog_models(catalog, stt_selector)

    assert [item["id"] for item in selected_tts] == [
        "org/text-to-speech",
        "org/speech-synthesis",
    ]
    assert [item["id"] for item in selected_stt] == ["org/speech-to-text"]


def test_first_stt_model_id_reads_speech_metadata() -> None:
    catalog = [
        {"id": "org/TTS", "tags": ["tts"]},
        {
            "id": "org/ResolvedSTT",
            "resolved_capabilities": {"supports_transcription": True},
        },
        {"id": "org/TaggedSTT", "tags": ["stt"]},
    ]

    assert _first_stt_model_id(catalog, exclude_model_id="org/TTS") == (
        "org/ResolvedSTT"
    )
    assert _first_stt_model_id(catalog, exclude_model_id="org/ResolvedSTT") == (
        "org/TaggedSTT"
    )


def test_first_translation_model_id_skips_transcription_only_entries() -> None:
    catalog = [
        {
            "id": "org/TranscriptionOnly",
            "resolved_capabilities": {"supports_transcription": True},
        },
        {
            "id": "org/Canary",
            "audio": {"kind": "stt", "supports_translation": True},
        },
    ]

    assert (
        _first_translation_model_id(catalog, exclude_model_id="org/TTS") == "org/Canary"
    )


def test_first_chat_model_id_uses_text_generation_task_and_exclusions() -> None:
    catalog = [
        {"id": "org/STT", "tasks": ["SpeechToText"]},
        {"id": "org/excluded-chat", "tasks": ["TextGeneration"]},
        {"id": "org/selected-chat", "tasks": ["TextGeneration"]},
    ]

    assert (
        _first_chat_model_id(
            catalog,
            exclude_model_ids={"org/STT", "org/excluded-chat"},
        )
        == "org/selected-chat"
    )


def test_realtime_audio_selector_requires_truthful_streaming_metadata() -> None:
    realtime = {
        "id": "org/realtime",
        "audio": {
            "kind": "stt",
            "supports_streaming": True,
            "supports_realtime": True,
        },
    }
    batch = {
        "id": "org/batch",
        "audio": {
            "kind": "stt",
            "supports_streaming": False,
            "supports_realtime": False,
        },
    }

    selected = _select_catalog_models(
        [batch, realtime],
        ModelSelector(
            capabilities_any=[],
            require_audio_realtime=True,
        ),
    )

    assert selected == [realtime]
    assert _catalog_entry_supports_realtime_audio(realtime) is True
    assert _catalog_entry_supports_realtime_audio(batch) is False


def test_public_default_sets_are_cluster_neutral() -> None:
    root = Path(__file__).parents[1]
    model_sets = load_model_sets(root / "configs/model_sets.yaml").model_sets
    test_sets = load_test_sets(root / "configs/test_sets.yaml").test_sets

    assert {
        "store-smoke",
        "store-all",
        "catalog-small-text",
        "embeddings",
        "speech-tts",
        "speech-tts-streaming",
        "speech-roundtrip-tts",
        "speech-stt",
        "speech-stt-realtime",
        "vision",
        "served-spec-draft-simple",
        "served-spec-draft-eagle3",
    } <= set(model_sets)
    assert {
        "chat-tests",
        "code-tests",
        "tool-tests",
        "throughput",
        "cancellation",
        "context-admission",
        "embeddings",
        "speech-synthesis",
        "speech-synthesis-semantic",
        "speech-synthesis-streaming",
        "speech-data-pressure",
        "speech-roundtrip",
        "realtime-transcription",
        "fabric-speech-chain",
        "vision",
        "served-speculation",
    } <= set(test_sets)
    assert "gpt-oss-20b" not in model_sets
    assert model_sets["speech-tts"].models == []
    assert model_sets["speech-roundtrip-tts"].models == []
    assert model_sets["speech-stt"].models == []
    assert model_sets["speech-stt-realtime"].models == []
    assert model_sets["speech-tts"].selectors
    assert model_sets["speech-roundtrip-tts"].selectors
    assert model_sets["speech-stt"].selectors
    assert all(
        selector.require_audio_realtime
        for selector in model_sets["speech-stt-realtime"].selectors
    )
    roundtrip_test = test_sets["speech-roundtrip"].tests[0]
    assert roundtrip_test.transcription_model_id is None
    assert roundtrip_test.success.max_word_error_rate == 0.25
    semantic_tts_test = test_sets["speech-synthesis-semantic"].tests[0]
    assert semantic_tts_test.kind == "speech_roundtrip"
    assert semantic_tts_test.success.max_word_error_rate == 0.25
    pressure_tests = test_sets["speech-data-pressure"].tests
    assert all(test.speech_assert_data_plane_diagnostics for test in pressure_tests)
    assert pressure_tests[1].speech_owner_topology == "local_remote"
    realtime_test = test_sets["realtime-transcription"].tests[0]
    assert realtime_test.kind == "realtime_transcription"
    assert realtime_test.realtime_cancel_after_frames > 0
    assert realtime_test.realtime_assert_provider_diagnostics is True
    fabric_test = test_sets["fabric-speech-chain"].tests[0]
    assert fabric_test.kind == "fabric_speech_chain"
    assert fabric_test.realtime_response_model_id is None
    assert fabric_test.realtime_response_tts_model_id is None

    tool_suite = test_sets["tool-tests"]
    node_test = next(
        test
        for test in tool_suite.tests
        if test.name == "parallel-node-diagnostic-tool-calls"
    )
    expected_hosts = [
        call.argument_substrings["hostname"]
        for call in node_test.success.expected_tool_calls
    ]
    assert expected_hosts == ["node-a", "node-b"]


def test_foxlight_gpt_oss_complete_suite_loads_tool_tests() -> None:
    root = Path(__file__).parents[1]
    model_sets = load_model_sets(root / "examples/foxlight/model_sets.yaml").model_sets
    test_sets = load_test_sets(root / "examples/foxlight/test_sets.yaml").test_sets

    assert "gpt-oss-20b" in model_sets
    suite = test_sets["gpt-oss-20b-complete"]
    tool_tests = [test for test in suite.tests if test.kind == "tool"]

    assert model_sets["gpt-oss-20b"].models == ["mlx-community/gpt-oss-20b-MXFP4-Q8"]
    assert len(suite.tests) >= 8
    assert len(tool_tests) == 3
    assert all(test.tools for test in tool_tests)
    assert sum(1 for test in tool_tests if test.tool_mocks) == 2


def test_foxlight_speech_pressure_closes_data_plane_coverage() -> None:
    root = Path(__file__).parents[1]
    test_sets = load_test_sets(root / "examples/foxlight/test_sets.yaml").test_sets
    pressure = test_sets["speech-data-pressure"].tests

    assert all(test.speech_assert_data_plane_diagnostics for test in pressure)
    deterministic = next(
        test
        for test in pressure
        if test.name == "tts-concurrent-multi-owner-slow-reader"
    )
    assert deterministic.speech_owner_topology == "local_remote"
    mixed = next(
        test for test in pressure if test.name == "tts-chat-mixed-data-pressure"
    )
    assert mixed.speech_owner_topology == "local_remote"
    assert mixed.speech_chat_concurrency == 2
    assert mixed.speech_chat_model_id == "mlx-community/Qwen3-0.6B-4bit"


def test_foxlight_tts_battery_enforces_semantic_fidelity() -> None:
    root = Path(__file__).parents[1]
    model_sets = load_model_sets(root / "examples/foxlight/model_sets.yaml").model_sets
    test_sets = load_test_sets(root / "examples/foxlight/test_sets.yaml").test_sets

    semantic_tests = test_sets["speech-synthesis-semantic"].tests
    semantic_test = semantic_tests[0]

    assert len(semantic_tests) == 3
    assert semantic_test.kind == "speech_roundtrip"
    assert semantic_test.transcription_model_id == (
        "CogniSoftOrg/canary-1b-v2-mlx-bf16"
    )
    assert semantic_test.success.max_word_error_rate == 0.25
    assert all(test.repetitions == 3 for test in semantic_tests)
    assert all(test.speech_lang_code == "English" for test in semantic_tests)
    assert semantic_tests[-1].prompt == ("Hello world from the Skulk speech battery.")
    assert semantic_tests[-1].success.max_word_error_rate == 0.34
    assert model_sets["speech-tts"].models == [
        "mlx-community/fish-audio-s2-pro-8bit",
        "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-6bit",
    ]
    assert model_sets["speech-tts-candidates"].models == [
        "mlx-community/LongCat-AudioDiT-1B-4bit",
    ]


def test_foxlight_voice_suite_requires_managed_reference_contract() -> None:
    root = Path(__file__).parents[1]
    model_sets = load_model_sets(root / "examples/foxlight/model_sets.yaml").model_sets
    test_sets = load_test_sets(root / "examples/foxlight/test_sets.yaml").test_sets

    assert model_sets["speech-reference-tts"].models == [
        "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-6bit"
    ]
    assert model_sets["speech-voice-catalog-tts"].models == [
        "mlx-community/LongCat-AudioDiT-1B-4bit",
        "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-6bit",
        "mlx-community/fish-audio-s2-pro-8bit",
    ]
    inventory, synthesis = test_sets["speech-voice-catalog"].tests
    assert inventory.expected_voice_ids == [
        "angus",
        "ember",
        "hannah",
        "ian",
        "jake",
        "kite",
        "rufus",
        "samson",
        "skulk",
        "sydney",
        "sylvie",
    ]
    assert inventory.require_exact_voice_ids is True
    assert inventory.expected_voice_kind == "reference"
    assert inventory.expected_voice_language == "en"
    assert synthesis.speech_voice == "angus"
    assert synthesis.speech_lang_code == "English"
    translation = test_sets["speech-translation"].tests[0]
    assert model_sets["speech-translation-stt"].models == [
        "CogniSoftOrg/canary-1b-v2-mlx-bf16"
    ]
    assert translation.kind == "audio_translation"
    assert translation.input_audio_path == Path(
        "src/skulk_test_harness/fixtures/french-translation-release.wav"
    )
    assert translation.input_audio_path is not None
    assert translation.transcription_language == "fr"
    assert translation.speech_lang_code is None
    assert translation.transcription_model_id is None
    fixture_path = root / translation.input_audio_path
    assert hashlib.sha256(fixture_path.read_bytes()).hexdigest() == (
        "ac4dfe702825efd2c823c37407b364fd1d59260ae3b1558d54b477faa25be6f9"
    )
    with wave.open(str(fixture_path), "rb") as fixture:
        assert fixture.getnchannels() == 1
        assert fixture.getsampwidth() == 2
        assert fixture.getframerate() == 16_000
    transcript_path = fixture_path.with_suffix(".txt")
    assert transcript_path.read_text().strip() == (
        "Bonjour. Le projet Skulk transforme la parole en texte anglais."
    )


def test_foxlight_realtime_suite_requires_local_remote_provider_evidence() -> None:
    root = Path(__file__).parents[1]
    model_sets = load_model_sets(root / "examples/foxlight/model_sets.yaml").model_sets
    test_sets = load_test_sets(root / "examples/foxlight/test_sets.yaml").test_sets

    assert model_sets["speech-stt-realtime"].models == [
        "mlx-community/Voxtral-Mini-4B-Realtime-2602-4bit"
    ]
    test = test_sets["realtime-transcription"].tests[0]
    expected_fixture = Path(
        "src/skulk_test_harness/fixtures/dashboard-stt-release.wav"
    )
    assert test.input_audio_path == expected_fixture
    assert test.speech_synthesis_model_id is None
    assert test.speech_owner_count == 2
    assert test.speech_owner_topology == "local_remote"
    assert test.realtime_assert_provider_diagnostics is True
    expected_semantic_anchors = ["bravo", "hotel"]
    assert test.success.required_substrings == expected_semantic_anchors

    conversation_test = test_sets["conversational-realtime"].tests[0]
    streaming_test = test_sets["streaming-transcription"].tests[0]
    fabric_test = test_sets["fabric-speech-chain"].tests[0]
    for deterministic_test in (conversation_test, streaming_test, fabric_test):
        assert deterministic_test.input_audio_path == expected_fixture
        assert deterministic_test.speech_synthesis_model_id is None
        assert deterministic_test.success.required_substrings == expected_semantic_anchors
    assert fabric_test.realtime_response_tts_model_id == (
        "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-6bit"
    )


def test_foxlight_e2e_battery_references_defined_sets() -> None:
    root = Path(__file__).parents[1]
    model_sets = load_model_sets(root / "examples/foxlight/model_sets.yaml").model_sets
    test_sets = load_test_sets(root / "examples/foxlight/test_sets.yaml").test_sets
    battery = root / "examples/foxlight/run_e2e_battery.sh"

    cells = [
        shlex.split(line.strip())
        for line in battery.read_text().splitlines()
        if line.strip().startswith("cell ")
    ]

    assert cells
    assert all(cell[1] in model_sets for cell in cells)
    assert all(cell[2] in test_sets for cell in cells)
    assert ["cell", "speech-tts", "speech-synthesis-semantic"] in cells
    assert [
        "cell",
        "vision-multinode",
        "vision-data-plane",
        "--min-nodes 2",
    ] in cells
    assert [
        "cell",
        "vision-default-placement",
        "vision-data-plane",
    ] in cells


def test_score_output_require_logprobs_fails_when_absent() -> None:
    issues = _score_output(
        "model",
        "logprobs-parity",
        "hello",
        SuccessCriteria(min_chars=1, require_logprobs=True),
        logprob_tokens=0,
    )
    assert any("logprobs" in issue.message.lower() for issue in issues)


def test_score_output_require_logprobs_passes_when_present() -> None:
    issues = _score_output(
        "model",
        "logprobs-parity",
        "hello",
        SuccessCriteria(min_chars=1, require_logprobs=True),
        logprob_tokens=5,
    )
    assert issues == []


def test_extract_stream_logprobs_counts_tokens_and_top() -> None:
    event: dict[str, object] = {
        "choices": [
            {
                "delta": {"content": "Hi"},
                "logprobs": {
                    "content": [
                        {
                            "token": "Hi",
                            "logprob": -0.2,
                            "top_logprobs": [
                                {"token": "Hi", "logprob": -0.2},
                                {"token": "Hey", "logprob": -1.5},
                            ],
                        }
                    ]
                },
            }
        ]
    }
    assert _extract_stream_logprobs(event) == (1, 1)


def test_extract_stream_logprobs_zero_without_logprobs() -> None:
    no_logprobs: dict[str, object] = {"choices": [{"delta": {"content": "x"}}]}
    assert _extract_stream_logprobs(no_logprobs) == (0, 0)
    assert _extract_stream_logprobs({}) == (0, 0)
    # logprob entry without ranked alternatives counts as a token, not a top.
    event: dict[str, object] = {
        "choices": [{"logprobs": {"content": [{"token": "a", "logprob": -1.0}]}}]
    }
    assert _extract_stream_logprobs(event) == (1, 0)


def test_llama_cpp_suite_and_gguf_set_load() -> None:
    root = Path(__file__).parents[1]
    model_sets = load_model_sets(root / "examples/foxlight/model_sets.yaml").model_sets
    test_sets = load_test_sets(root / "examples/foxlight/test_sets.yaml").test_sets

    assert model_sets["gguf-llama-cpp"].models == ["unsloth/Llama-3.2-1B-Instruct-GGUF"]
    assert model_sets["gguf-big"].models == [
        "Qwen/Qwen2.5-7B-Instruct-GGUF",
        "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF",
        "bartowski/Llama-3.3-70B-Instruct-GGUF",
        "bartowski/openai_gpt-oss-120b-GGUF",
    ]
    assert "unsloth/gemma-4-31B-it-GGUF" not in model_sets["gguf-big"].models
    suite = test_sets["llama-cpp"]
    names = {test.name for test in suite.tests}
    assert {
        "ordered-integers-coherence",
        "tool-call-path",
        "harmony-marker-leak-guard",
    } <= names

    # logprobs-parity was removed from the default llama.cpp suite: per-token
    # logprobs need a logits_all-enabled placement (opt-in), and a normal GGUF
    # placement correctly returns none, so requiring them flagged expected
    # behavior as a failure. Testing logprobs belongs in a dedicated placement.
    assert "logprobs-parity" not in names


def test_chat_and_llama_concise_tests_have_reasoning_budget() -> None:
    root = Path(__file__).parents[1]
    public_sets = load_test_sets(root / "configs/test_sets.yaml").test_sets
    foxlight_sets = load_test_sets(root / "examples/foxlight/test_sets.yaml").test_sets

    for test_sets, set_name in (
        (public_sets, "chat-tests"),
        (foxlight_sets, "llama-cpp"),
    ):
        concise = next(
            test
            for test in test_sets[set_name].tests
            if test.name == "concise-factual-answer"
        )
        assert concise.max_tokens >= 256


def test_vision_suite_uses_original_card_and_strict_semantic_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).parents[1]
    monkeypatch.chdir(root)
    expected_hash = "2832760871d31e987ba83a3ad9366e1b4f603742e716a59976ac13f0a07c12f5"
    correct_response = "FUE4ZG; cyan diamond"
    perceptual_synonym_response = "FUE4ZG; teal diamond"
    wrong_code_response = "FUE42G; cyan diamond"
    wrong_attribute_response = "FUE4ZG; magenta triangle"
    leaked_response = f"<|im_start|> image\n{correct_response}"

    public_sets = load_test_sets(root / "configs/test_sets.yaml").test_sets
    public_vision = public_sets["vision"].tests[0]
    assert public_vision.name == "semantic-card-reading"
    assert "orange, cyan, magenta, or lime" in public_vision.prompt
    assert len(public_vision.success.required_regexes) == 3
    assert (
        _score_output(
            "vision-model",
            public_vision.name,
            correct_response,
            public_vision.success,
        )
        == []
    )
    assert _score_output(
        "vision-model",
        public_vision.name,
        wrong_code_response,
        public_vision.success,
    )
    assert _score_output(
        "vision-model",
        public_vision.name,
        wrong_attribute_response,
        public_vision.success,
    )
    assert (
        _score_output(
            "vision-model",
            public_vision.name,
            perceptual_synonym_response,
            public_vision.success,
        )
        == []
    )

    foxlight_sets = load_test_sets(root / "examples/foxlight/test_sets.yaml").test_sets
    foxlight_vision_tests = foxlight_sets["vision"].tests
    assert {test.name for test in foxlight_vision_tests} == {
        "qwen-semantic-card-reading",
        "qwen35-semantic-card-reading",
        "gemma3n-semantic-card-reading",
        "gemma4-semantic-card-reading",
    }
    qwen35_vision = next(
        test
        for test in foxlight_vision_tests
        if test.name == "qwen35-semantic-card-reading"
    )
    assert qwen35_vision.model_ids == ["mlx-community/Qwen3.5-2B-4bit"]
    assert "CODE; COLOR SHAPE" not in qwen35_vision.prompt
    for vision in foxlight_vision_tests:
        assert vision.repetitions == 2
        assert "orange, cyan, magenta, or lime" in vision.prompt
        assert len(vision.success.required_regexes) == 3
        assert (
            _score_output(
                "vision-model",
                vision.name,
                correct_response,
                vision.success,
            )
            == []
        )
        assert (
            _score_output(
                "vision-model",
                vision.name,
                perceptual_synonym_response,
                vision.success,
            )
            == []
        )
        assert _score_output(
            "vision-model",
            vision.name,
            wrong_code_response,
            vision.success,
        )
        assert _score_output(
            "vision-model",
            vision.name,
            leaked_response,
            vision.success,
        )

    inventory_vision = foxlight_sets["vision-visible-details"].tests[0]
    assert inventory_vision.model_ids == []
    assert inventory_vision.repetitions == 2
    assert (
        _score_output(
            "vision-model",
            inventory_vision.name,
            correct_response,
            inventory_vision.success,
        )
        == []
    )
    assert _score_output(
        "vision-model",
        inventory_vision.name,
        wrong_attribute_response,
        inventory_vision.success,
    )
    assert _score_output(
        "vision-model",
        inventory_vision.name,
        leaked_response,
        inventory_vision.success,
    )

    structured_identity = foxlight_sets["vision-structured-identity"].tests[0]
    assert structured_identity.model_ids == []
    assert structured_identity.repetitions == 2
    assert (
        _score_output(
            "vision-model",
            structured_identity.name,
            correct_response,
            structured_identity.success,
        )
        == []
    )
    assert _score_output(
        "vision-model",
        structured_identity.name,
        wrong_code_response,
        structured_identity.success,
    )
    assert _score_output(
        "vision-model",
        structured_identity.name,
        leaked_response,
        structured_identity.success,
    )

    for test_sets in (public_sets, foxlight_sets):
        vision_tests = list(test_sets["vision"].tests)
        if "vision-visible-details" in test_sets:
            vision_tests.extend(test_sets["vision-visible-details"].tests)
        if "vision-structured-identity" in test_sets:
            vision_tests.extend(test_sets["vision-structured-identity"].tests)
        for vision in vision_tests:
            assert vision.images[0].input_path == Path(
                "fixtures/vision/semantic-qualification-card.png"
            )
            messages = _messages_for_test(vision)
            content = messages[-1]["content"]
            assert isinstance(content, list)
            image_part = content[0]
            image_url = image_part["image_url"]["url"]
            assert isinstance(image_url, str)
            prefix, encoded = image_url.split(",", maxsplit=1)
            assert prefix == "data:image/png;base64"
            assert (
                hashlib.sha256(base64.b64decode(encoded)).hexdigest() == expected_hash
            )

        data_plane = test_sets["vision-data-plane"].tests[0]
        assert data_plane.kind == "vision_data_plane"
        assert len(data_plane.success.required_regexes) == 3

    foxlight_data_plane_tests = foxlight_sets["vision-data-plane"].tests
    assert {
        test.name: (test.model_ids, test.max_tokens, test.system)
        for test in foxlight_data_plane_tests
    } == {
        "qwen-image-local-remote-routing": (
            ["mlx-community/Qwen3-VL-4B-Instruct-4bit"],
            320,
            "Report only evidence visible in the supplied image.",
        ),
        "qwen35-image-local-remote-routing": (
            ["mlx-community/Qwen3.5-2B-4bit"],
            192,
            None,
        ),
        "gemma3n-image-local-remote-routing": (
            ["mlx-community/gemma-3n-E2B-it-4bit"],
            192,
            None,
        ),
        "gemma4-image-local-remote-routing": (
            ["mlx-community/gemma-4-e2b-it-8bit"],
            320,
            None,
        ),
    }
    assert {
        model_id for test in foxlight_data_plane_tests for model_id in test.model_ids
    } == {
        "mlx-community/Qwen3-VL-4B-Instruct-4bit",
        "mlx-community/Qwen3.5-2B-4bit",
        "mlx-community/gemma-3n-E2B-it-4bit",
        "mlx-community/gemma-4-e2b-it-8bit",
    }
    for data_plane in foxlight_data_plane_tests:
        assert data_plane.kind == "vision_data_plane"
        assert data_plane.images[0].input_path == Path(
            "fixtures/vision/semantic-qualification-card.png"
        )
        # Gemma 3n routing checks the code and shape only; its color answer
        # is a near tie that flips between one and two ranks.
        expected_regexes = (
            2 if data_plane.name == "gemma3n-image-local-remote-routing" else 3
        )
        assert len(data_plane.success.required_regexes) == expected_regexes
    qwen35_data_plane = next(
        test
        for test in foxlight_data_plane_tests
        if test.name == "qwen35-image-local-remote-routing"
    )
    assert "CODE; COLOR SHAPE" not in qwen35_data_plane.prompt


def test_foxlight_vision_model_set_spans_three_families() -> None:
    root = Path(__file__).parents[1]
    model_sets = load_model_sets(root / "examples/foxlight/model_sets.yaml").model_sets

    assert model_sets["vision"].models == [
        "mlx-community/Qwen3-VL-4B-Instruct-4bit",
        "mlx-community/Qwen3.5-2B-4bit",
        "mlx-community/gemma-3n-E2B-it-4bit",
        "mlx-community/gemma-4-e2b-it-8bit",
    ]
    foxlight_test_sets = load_test_sets(
        root / "examples/foxlight/test_sets.yaml"
    ).test_sets
    scoped_models = {
        model_id
        for test in foxlight_test_sets["vision"].tests
        for model_id in test.model_ids
    }
    assert scoped_models == set(model_sets["vision"].models)
    inventory_selector = model_sets["vision-inventory"].selectors[0]
    assert inventory_selector.capabilities_any == ["vision"]
    assert inventory_selector.max_models is None

    public_model_sets = load_model_sets(root / "configs/model_sets.yaml").model_sets
    public_selector = public_model_sets["vision"].selectors[0]
    assert public_selector.capabilities_any == ["vision"]
    assert public_selector.max_models is None


def test_default_placement_appearance_timeout_handles_large_cached_models() -> None:
    assert HarnessConfig().placement_appearance_timeout_s >= 300


# --- teardown sweep + thinking-default regression tests -------------------


def _runner() -> HarnessRunner:
    return HarnessRunner(config=HarnessConfig(), model_sets={}, test_sets={})


def _report() -> RunReport:
    spec = RunSpec(model_set="m", test_set="t", mode="execute")
    return RunReport.start("run-1", spec, [])


class _FakeClient:
    """Minimal SkulkClient stand-in recording teardown + chat calls."""

    def __init__(
        self,
        *,
        live_placements: list[PlacementResult] | None = None,
        not_found_ids: set[str] | None = None,
        models: list[dict[str, object]] | None = None,
    ) -> None:
        self._live = live_placements or []
        self._not_found = not_found_ids or set()
        self._models = models or []
        self.deleted: list[str] = []
        self.evicted: list[str] = []
        self.thinking_seen: list[bool | None] = []
        self.speech_requests: list[dict[str, object]] = []
        self.transcription_requests: list[dict[str, object]] = []
        self.translation_requests: list[dict[str, object]] = []
        self.streaming_transcription_requests: list[dict[str, object]] = []
        self.realtime_requests: list[dict[str, object]] = []

    def detect_machines_out_of_step(self) -> list[Issue]:
        return []

    def __enter__(self) -> "_FakeClient":
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def get_cluster_api_urls(self) -> list[str]:
        return ["http://owner-a", "http://owner-b"]

    def get_cluster_api_owners(self) -> list[ClusterApiOwner]:
        return [
            ClusterApiOwner(node_id="node-a", base_url="http://owner-a"),
            ClusterApiOwner(node_id="node-b", base_url="http://owner-b"),
        ]

    def find_placements_for_model(self, model_id: str) -> list[PlacementResult]:
        return [p for p in self._live if p.model_id == model_id]

    def delete_instance(self, instance_id: str) -> None:
        self.deleted.append(instance_id)
        if instance_id in self._not_found:
            raise SkulkApiError("DELETE", f"/instance/{instance_id}", 404, "missing")

    def delete_store_model(
        self, model_id: str, *, timeout_s: float | None = None
    ) -> None:
        del timeout_s
        self.evicted.append(model_id)

    def list_models(self) -> list[dict[str, object]]:
        return self._models

    def resolved_thinking_toggle_by_model(self) -> dict[str, bool]:
        return {}

    def audio_speech(
        self,
        *,
        model_id: str,
        input_text: str,
        response_format: str = "wav",
        voice: str | None = None,
        lang_code: str | None = None,
        speed: float | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
        stream: bool = False,
        streaming_interval: float | None = None,
        read_delay_s: float = 0.0,
        reference_audio: bytes | None = None,
        reference_audio_filename: str = "reference.wav",
        reference_audio_media_type: str = "audio/wav",
        reference_text: str | None = None,
    ) -> AudioSpeechExecution:
        self.speech_requests.append(
            {
                "model_id": model_id,
                "input_text": input_text,
                "response_format": response_format,
                "voice": voice,
                "lang_code": lang_code,
                "speed": speed,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
                "seed": seed,
                "stream": stream,
                "streaming_interval": streaming_interval,
                "read_delay_s": read_delay_s,
                "reference_audio": reference_audio,
                "reference_audio_filename": reference_audio_filename,
                "reference_audio_media_type": reference_audio_media_type,
                "reference_text": reference_text,
            }
        )
        audio = b"ID3" + (b"\x00" * 2048) if response_format == "mp3" else _wav_bytes()
        return AudioSpeechExecution(
            audio=audio,
            media_type="audio/mpeg" if response_format == "mp3" else "audio/wav",
            elapsed_s=0.8 if stream else 0.02,
            response_format=response_format,
            chunks=3 if stream else 1,
            first_byte_s=0.01 if stream else None,
            chunk_sizes=[3, 1024, 1024] if stream else [len(audio)],
            chunk_arrival_s=(
                [0.01, 0.02, 0.03]
                if stream and read_delay_s > 0
                else ([0.01, 0.35, 0.75] if stream else [])
            ),
            streaming=stream,
        )

    def audio_voices(self, model_id: str) -> list[AudioVoiceMetadata]:
        return [
            AudioVoiceMetadata(
                id="angus",
                name="Angus",
                model=model_id,
                preferred_languages=("en",),
                kind="reference",
            ),
            AudioVoiceMetadata(
                id="ember",
                name="Ember",
                model=model_id,
                preferred_languages=("en",),
                kind="reference",
            ),
        ]

    def audio_transcription(
        self,
        *,
        model_id: str,
        audio: bytes,
        filename: str,
        media_type: str,
        response_format: str = "json",
        language: str | None = None,
        prompt: str | None = None,
    ) -> AudioTranscriptionExecution:
        self.transcription_requests.append(
            {
                "model_id": model_id,
                "audio": audio,
                "filename": filename,
                "media_type": media_type,
                "response_format": response_format,
                "language": language,
                "prompt": prompt,
            }
        )
        return AudioTranscriptionExecution(
            text="hello world",
            media_type="application/json",
            elapsed_s=0.03,
            response_format=response_format,
            raw_response={"text": "hello world"},
        )

    def audio_translation(
        self,
        *,
        model_id: str,
        audio: bytes,
        filename: str,
        media_type: str,
        response_format: str = "json",
        language: str | None = None,
        prompt: str | None = None,
    ) -> AudioTranscriptionExecution:
        self.translation_requests.append(
            {
                "model_id": model_id,
                "audio": audio,
                "filename": filename,
                "media_type": media_type,
                "response_format": response_format,
                "language": language,
                "prompt": prompt,
            }
        )
        return AudioTranscriptionExecution(
            text="hello project",
            media_type="application/json",
            elapsed_s=0.03,
            response_format=response_format,
            raw_response={"text": "hello project"},
        )

    def streaming_audio_transcription(
        self,
        *,
        model_id: str,
        audio: bytes,
        filename: str,
        media_type: str,
        language: str | None = None,
        prompt: str | None = None,
        cancel_after_deltas: int = 0,
    ) -> StreamingAudioTranscriptionExecution:
        self.streaming_transcription_requests.append(
            {
                "model_id": model_id,
                "audio": audio,
                "filename": filename,
                "media_type": media_type,
                "language": language,
                "prompt": prompt,
                "cancel_after_deltas": cancel_after_deltas,
            }
        )
        canceled = cancel_after_deltas > 0
        events: list[dict[str, object]] = [
            {"type": "transcription.delta", "delta": "hello "},
        ]
        if not canceled:
            events.extend(
                [
                    {"type": "transcription.delta", "delta": "world"},
                    {"type": "transcription.completed", "text": "hello world"},
                    {"type": "transcription.usage", "input_bytes": len(audio)},
                ]
            )
        return StreamingAudioTranscriptionExecution(
            text="hello " if canceled else "hello world",
            elapsed_s=0.2,
            first_transcript_s=0.1,
            input_bytes=len(audio),
            transcript_deltas=1 if canceled else 2,
            event_types=[str(event["type"]) for event in events],
            event_arrival_s=[0.1 * (index + 1) for index in range(len(events))],
            events=events,
            canceled=canceled,
        )

    def realtime_transcription(
        self,
        *,
        model_id: str,
        pcm16: bytes,
        sample_rate: int,
        frame_duration_ms: int = 100,
        pace_audio: bool = True,
        cancel_after_frames: int = 0,
        fabric_chain: bool = False,
        response_model_id: str | None = None,
        response_tts_model_id: str | None = None,
        response_voice: str | None = None,
        response_max_output_tokens: int | None = None,
        response_enable_thinking: bool | None = None,
        server_vad: bool = False,
        turn_count: int = 1,
        barge_in: bool = False,
    ) -> RealtimeTranscriptionExecution:
        self.realtime_requests.append(
            {
                "model_id": model_id,
                "pcm16": pcm16,
                "sample_rate": sample_rate,
                "frame_duration_ms": frame_duration_ms,
                "pace_audio": pace_audio,
                "cancel_after_frames": cancel_after_frames,
                "fabric_chain": fabric_chain,
                "response_model_id": response_model_id,
                "response_tts_model_id": response_tts_model_id,
                "response_voice": response_voice,
                "response_max_output_tokens": response_max_output_tokens,
                "response_enable_thinking": response_enable_thinking,
                "server_vad": server_vad,
                "turn_count": turn_count,
                "barge_in": barge_in,
            }
        )
        canceled = cancel_after_frames > 0
        has_response = response_model_id is not None and not canceled
        transcripts = ["hello world" for _ in range(turn_count)] if not canceled else []
        assistant_turns = (
            ["interrupted response", "hello from the assistant"]
            if has_response and barge_in
            else (["hello from the assistant"] * turn_count if has_response else [])
        )
        response_statuses = (
            ["cancelled", "completed"]
            if has_response and barge_in
            else (["completed"] * turn_count if has_response else [])
        )
        response_audio_turns = (
            [b"ID3" + b"\x00" * 256, b"ID3" + b"\x00" * 2048]
            if has_response and barge_in
            else (
                [b"ID3" + b"\x00" * 2048 for _ in range(turn_count)]
                if has_response
                else []
            )
        )
        return RealtimeTranscriptionExecution(
            text="" if canceled else "\n".join(transcripts),
            elapsed_s=0.05,
            first_transcript_s=None if canceled else 0.03,
            input_bytes=(
                min(len(pcm16), cancel_after_frames * sample_rate // 10 * 2)
                if canceled
                else len(pcm16) * turn_count
            ),
            input_frames=cancel_after_frames if canceled else 10 * turn_count,
            transcript_deltas=0 if canceled else 2 * turn_count,
            event_types=(
                ["session.created", "session.updated"]
                + (
                    [
                        "input_audio_buffer.speech_started",
                        "input_audio_buffer.speech_stopped",
                    ]
                    * turn_count
                    if server_vad
                    else []
                )
            ),
            canceled=canceled,
            assistant_text="\n".join(assistant_turns),
            response_audio=b"".join(response_audio_turns),
            response_audio_chunks=(2 * len(response_audio_turns)),
            response_status=(response_statuses[-1] if response_statuses else None),
            transcripts=transcripts,
            assistant_turns=assistant_turns,
            response_audio_turns=response_audio_turns,
            response_statuses=response_statuses,
            speech_started_events=(turn_count if server_vad else 0),
            speech_stopped_events=(turn_count if server_vad else 0),
            provider_sessions=(turn_count if not canceled else 1),
            barge_in_sent=barge_in and not canceled,
        )

    def get_provider_capability_diagnostics(
        self, capability_id: str
    ) -> ProviderCapabilityDiagnosticsSnapshot:
        return _provider_snapshot("node-a", capability_id=capability_id)

    def stream_chat(self, *, enable_thinking=None, **_kwargs) -> ChatExecution:
        self.thinking_seen.append(enable_thinking)
        return ChatExecution(
            text="ok",
            reasoning_text="",
            tool_calls=[],
            metrics=GenerationMetrics(elapsed_s=0.01),
            command_id=None,
            raw_events=[],
        )


def _data_snapshot(
    node_id: str,
    *,
    active_streams: int = 0,
    active_stream_queues: int = 0,
    queue_depth: int = 0,
    started_frames: int = 0,
    completed_frames: int = 0,
    local_short_circuits: int = 0,
    remote_frames_enqueued: int = 0,
    remote_frames_published: int = 0,
    idle_stream_reclaims: int = 0,
) -> DataPlaneDiagnosticsSnapshot:
    return DataPlaneDiagnosticsSnapshot(
        node_id=node_id,
        active_streams=active_streams,
        started_frames=started_frames,
        completed_frames=completed_frames,
        failed_frames=0,
        cancelled_frames=0,
        duplicate_frames=0,
        out_of_order_frames=0,
        skipped_sequences=0,
        late_frames=0,
        missing_started_streams=0,
        missing_terminal_streams=0,
        idle_timeouts=0,
        transport_failures=0,
        active_stream_queues=active_stream_queues,
        queue_depth=queue_depth,
        local_short_circuits=local_short_circuits,
        remote_frames_enqueued=remote_frames_enqueued,
        remote_frames_published=remote_frames_published,
        remote_frames_dropped=0,
        remote_publish_failures=0,
        idle_stream_reclaims=idle_stream_reclaims,
    )


def _vision_snapshot(
    node_id: str,
    *,
    local_short_circuits: int = 0,
    remote_frames_enqueued: int = 0,
    remote_frames_published: int = 0,
    completed_streams: int = 0,
    active_stream_queues: int = 0,
    retained_bytes: int = 0,
) -> VisionMediaDiagnosticsSnapshot:
    return VisionMediaDiagnosticsSnapshot(
        node_id=node_id,
        active_stream_queues=active_stream_queues,
        queue_depth=0,
        local_short_circuits=local_short_circuits,
        remote_frames_enqueued=remote_frames_enqueued,
        remote_frames_published=remote_frames_published,
        remote_frames_dropped=0,
        remote_publish_failures=0,
        inbound_payload_queue_depth=0,
        inbound_terminal_queue_depth=0,
        inbound_frames_dropped=0,
        idle_stream_reclaims=0,
        pending_api_commands=0,
        pending_api_bytes=0,
        active_api_commands=0,
        active_api_bytes=0,
        pending_worker_acknowledgements=0,
        active_streams=0,
        pending_frames=0,
        retained_bytes=retained_bytes,
        verified_streams=0,
        pending_failures=0,
        completed_streams=completed_streams,
        rejected_streams=0,
        expired_streams=0,
    )


def _provider_snapshot(
    node_id: str,
    *,
    capability_id: str = "stt.realtime@1.0.0",
    active_streams: int = 0,
    admitted_streams: int = 0,
    input_frames: int = 0,
    input_media_bytes: int = 0,
    output_frames: int = 0,
    completed_streams: int = 0,
    cancelled_streams: int = 0,
    cancellation_requests: int = 0,
) -> ProviderCapabilityDiagnosticsSnapshot:
    return ProviderCapabilityDiagnosticsSnapshot(
        node_id=node_id,
        capability_id=capability_id,
        active_streams=active_streams,
        stream_slots_in_use=active_streams,
        admitted_streams=admitted_streams,
        input_queue_depth=0,
        input_frames=input_frames,
        input_media_bytes=input_media_bytes,
        output_frames=output_frames,
        output_media_bytes=0,
        completed_streams=completed_streams,
        failed_streams=0,
        cancelled_streams=cancelled_streams,
        missing_terminal_streams=0,
        cancellation_requests=cancellation_requests,
    )


def test_teardown_sweeps_reissued_orphan_instance() -> None:
    # Original id 404s (superseded), but a re-IDed instance is still live and
    # must be swept so it does not starve the next cell.
    client = _FakeClient(
        live_placements=[PlacementResult(model_id="m/Foo", instance_id="new-id")],
        not_found_ids={"orig-id"},
    )
    runner = _runner()
    report = _report()

    deleted = runner._teardown_harness_instances(client, "m/Foo", "orig-id", report)  # type: ignore[arg-type]

    assert client.deleted == ["orig-id", "new-id"]
    assert deleted is True
    # The 404 on the original id is benign and must not raise a warning.
    assert [i.message for i in report.issues] == []


def test_teardown_surfaces_non_404_delete_failure() -> None:
    class _Boom(_FakeClient):
        def delete_instance(self, instance_id: str) -> None:
            self.deleted.append(instance_id)
            raise SkulkApiError("DELETE", f"/instance/{instance_id}", 500, "boom")

    client = _Boom()
    runner = _runner()
    report = _report()

    deleted = runner._teardown_harness_instances(client, "m/Foo", "only-id", report)  # type: ignore[arg-type]

    assert client.deleted == ["only-id"]
    assert deleted is False
    assert any("Failed to delete" in i.message for i in report.issues)


def test_resolved_thinking_toggle_reads_resolved_capabilities() -> None:
    client = SkulkClient("http://localhost:9")
    models = [
        {
            "id": "m/Toggle",
            "resolved_capabilities": {"supports_thinking_toggle": True},
        },
        {
            "id": "m/NoToggle",
            "resolved_capabilities": {"supports_thinking_toggle": False},
        },
        {"id": "m/Missing"},
    ]
    client.list_models = lambda: models  # type: ignore[method-assign]
    try:
        toggles = client.resolved_thinking_toggle_by_model()
    finally:
        client.close()
    # m/Missing has no resolved_capabilities block, so it is absent from the
    # map -- the harness then falls back to omitting the toggle for it.
    assert toggles == {"m/Toggle": True, "m/NoToggle": False}


def test_run_test_defaults_thinking_off_for_toggle_models(tmp_path: Path) -> None:
    client = _FakeClient()
    runner = _runner()
    test = PromptTest(name="t", prompt="hi")  # enable_thinking unset
    runner._run_test(
        client,  # type: ignore[arg-type]
        model_id="m/Foo",
        test=test,
        repetition=1,
        artifact_dir=tmp_path,
        thinking_default=False,
    )
    assert client.thinking_seen == [False]


def test_run_test_explicit_thinking_overrides_default(tmp_path: Path) -> None:
    client = _FakeClient()
    runner = _runner()
    test = PromptTest(name="t", prompt="hi", enable_thinking=True)
    runner._run_test(
        client,  # type: ignore[arg-type]
        model_id="m/Foo",
        test=test,
        repetition=1,
        artifact_dir=tmp_path,
        thinking_default=False,
    )
    assert client.thinking_seen == [True]


def test_vision_data_plane_proves_local_and_remote_media_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _ThreeOwnerClient(_FakeClient):
        def get_cluster_api_owners(self) -> list[ClusterApiOwner]:
            return [
                ClusterApiOwner(node_id="node-a", base_url="http://owner-a"),
                ClusterApiOwner(node_id="node-b", base_url="http://owner-b"),
                ClusterApiOwner(node_id="node-c", base_url="http://owner-c"),
            ]

    client = _ThreeOwnerClient(
        live_placements=[
            PlacementResult(
                model_id="org/VLM",
                instance_id="vlm-instance",
                node_ids=["node-a", "node-c"],
                ready=True,
            )
        ]
    )
    runner = _runner()
    monkeypatch.setattr(runner, "_client_for_url", lambda _url: _FakeClient())
    before = {
        "node-a": _vision_snapshot("node-a"),
        "node-b": _vision_snapshot("node-b"),
        "node-c": _vision_snapshot("node-c"),
    }
    after = {
        "node-a": _vision_snapshot(
            "node-a",
            local_short_circuits=4,
            completed_streams=2,
        ),
        "node-b": _vision_snapshot(
            "node-b",
            remote_frames_enqueued=4,
            remote_frames_published=4,
        ),
        "node-c": _vision_snapshot("node-c", completed_streams=2),
    }
    monkeypatch.setattr(
        runner, "_capture_vision_media_diagnostics", lambda _owners: before
    )
    monkeypatch.setattr(runner, "_wait_for_vision_media_idle", lambda _owners: after)
    test = PromptTest(
        name="vision-local-remote",
        kind="vision_data_plane",
        prompt="What color is the image?",
        images=[PromptImage(url="data:image/png;base64,AAAA")],
        success=SuccessCriteria(min_chars=2, required_substrings=["ok"]),
    )

    result = runner._run_test(
        client,  # type: ignore[arg-type]
        model_id="org/VLM",
        test=test,
        repetition=1,
        artifact_dir=tmp_path,
    )

    assert result.passed is True
    assert result.output_text == ("owner-1-serving_local: ok\nowner-2-remote_owner: ok")
    assert result.artifact_path is not None
    payload = json.loads(result.artifact_path.read_text())
    assert [owner["owner"] for owner in payload["owners"]] == [
        "owner-1-serving_local",
        "owner-2-serving_participant",
        "owner-3-remote_owner",
    ]
    assert payload["owners"][0]["delta"]["local_short_circuits"] == 4
    assert payload["owners"][1]["delta"]["completed_streams"] == 2
    assert payload["owners"][2]["delta"]["remote_frames_published"] == 4


def test_vision_data_plane_rejects_non_idle_baseline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient(
        live_placements=[
            PlacementResult(
                model_id="org/VLM",
                instance_id="vlm-instance",
                node_ids=["node-a"],
                ready=True,
            )
        ]
    )
    runner = _runner()
    monkeypatch.setattr(
        runner,
        "_capture_vision_media_diagnostics",
        lambda _owners: {
            "node-a": _vision_snapshot("node-a", retained_bytes=1024),
            "node-b": _vision_snapshot("node-b"),
        },
    )
    test = PromptTest(
        name="vision-local-remote",
        kind="vision_data_plane",
        prompt="What color is the image?",
        images=[PromptImage(url="data:image/png;base64,AAAA")],
    )

    result = runner._run_test(
        client,  # type: ignore[arg-type]
        model_id="org/VLM",
        test=test,
        repetition=1,
        artifact_dir=tmp_path,
    )

    assert result.passed is False
    assert result.issues[0].message == (
        "Vision media diagnostics baseline is not idle; routing attribution "
        "would be inconclusive"
    )
    assert result.issues[0].evidence == {
        "owner": "owner-1-serving_local",
        "live_gauges": {"retained_bytes": 1024},
    }


def test_run_test_dispatches_audio_speech(tmp_path: Path) -> None:
    client = _FakeClient()
    runner = _runner()
    test = PromptTest(
        name="tts",
        kind="audio_speech",
        prompt="hello",
        speech_voice="angus",
        speech_lang_code="English",
        max_tokens=256,
        temperature=0.0,
        top_p=0.8,
        success=SuccessCriteria(min_chars=0, min_audio_bytes=1024),
    )

    result = runner._run_test(
        client,  # type: ignore[arg-type]
        model_id="org/TTS",
        test=test,
        repetition=1,
        artifact_dir=tmp_path,
    )

    assert result.passed is True
    assert "audio_bytes=" in result.output_text
    assert client.speech_requests[0]["model_id"] == "org/TTS"
    assert client.speech_requests[0]["voice"] == "angus"
    assert client.speech_requests[0]["lang_code"] == "English"
    assert client.speech_requests[0]["temperature"] == 0.0
    assert client.speech_requests[0]["top_p"] == 0.8
    assert client.speech_requests[0]["max_tokens"] == 256
    assert client.speech_requests[0]["seed"] == 42
    assert result.artifact_path is not None
    assert result.artifact_path == tmp_path / "org-tts--tts--rep-1.wav"
    assert result.artifact_path.read_bytes() == _wav_bytes()


def test_run_test_dispatches_streaming_audio_speech(tmp_path: Path) -> None:
    client = _FakeClient()
    runner = _runner()
    test = PromptTest(
        name="tts-stream",
        kind="audio_speech_streaming",
        prompt="hello",
        audio_response_format="mp3",
        speech_streaming_interval=0.25,
        success=SuccessCriteria(
            min_chars=0,
            min_audio_bytes=1024,
            min_stream_chunks=2,
            min_stream_span_s=0.5,
        ),
    )

    result = runner._run_test(
        client,  # type: ignore[arg-type]
        model_id="org/TTS",
        test=test,
        repetition=1,
        artifact_dir=tmp_path,
    )

    assert result.passed is True
    artifact_path = result.artifact_path
    assert artifact_path == tmp_path / "org-tts--tts-stream--rep-1.mp3"
    assert artifact_path is not None
    assert artifact_path.read_bytes().startswith(b"ID3")
    assert result.metrics.ttft_s == 0.01
    assert result.metrics.chunks == 3
    assert "streaming=True" in result.output_text
    assert "chunks=3" in result.output_text
    assert "stream_span_s=0.740" in result.output_text
    assert client.speech_requests[0]["stream"] is True
    assert client.speech_requests[0]["streaming_interval"] == 0.25

    sidecar = artifact_path.with_suffix(".mp3.stream.json")
    assert f"stream_metadata={sidecar}" in result.output_text
    assert json.loads(sidecar.read_text()) == {
        "chunks": 3,
        "first_byte_s": 0.01,
        "stream_span_s": 0.74,
        "chunk_sizes": [3, 1024, 1024],
        "chunk_arrival_s": [0.01, 0.35, 0.75],
    }


def test_run_test_drives_multi_owner_speech_pressure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    pressure_clients: list[_FakeClient] = []
    runner = _runner()

    def client_for_url(_url: str) -> _FakeClient:
        pressure_client = _FakeClient()
        pressure_clients.append(pressure_client)
        return pressure_client

    monkeypatch.setattr(runner, "_client_for_url", client_for_url)
    test = PromptTest(
        name="tts-pressure",
        kind="audio_speech_pressure",
        prompt="hello",
        audio_response_format="mp3",
        speech_concurrency=4,
        speech_requests_per_worker=2,
        speech_owner_count=2,
        speech_slow_workers=1,
        speech_slow_reader_delay_s=0.25,
        success=SuccessCriteria(
            min_chars=0,
            min_audio_bytes=1024,
            min_stream_chunks=2,
            min_stream_span_s=0.5,
        ),
    )

    result = runner._run_test(
        client,  # type: ignore[arg-type]
        model_id="org/TTS",
        test=test,
        repetition=1,
        artifact_dir=tmp_path,
    )

    assert result.passed is True
    assert "speech_requests=8 speech_successes=8" in result.output_text
    assert "chat_requests=0 chat_successes=0 failures=0 owners=2" in result.output_text
    assert len(pressure_clients) == 4
    assert sum(len(item.speech_requests) for item in pressure_clients) == 8
    assert (
        sum(
            request["read_delay_s"] == 0.25
            for item in pressure_clients
            for request in item.speech_requests
        )
        == 2
    )
    assert len(list(tmp_path.glob("*.mp3"))) == 8
    assert len(list(tmp_path.glob("*.stream.json"))) == 8


def test_speech_pressure_proves_local_remote_paths_and_diagnostics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient(
        live_placements=[
            PlacementResult(
                model_id="org/TTS",
                instance_id="tts-instance",
                node_ids=["node-a"],
                ready=True,
            )
        ]
    )
    runner = _runner()
    monkeypatch.setattr(runner, "_client_for_url", lambda _url: _FakeClient())
    before = {
        "node-a": _data_snapshot("node-a"),
        "node-b": _data_snapshot("node-b"),
    }
    after = {
        "node-a": _data_snapshot(
            "node-a",
            started_frames=2,
            completed_frames=2,
            local_short_circuits=8,
            remote_frames_enqueued=8,
            remote_frames_published=8,
        ),
        "node-b": _data_snapshot(
            "node-b",
            started_frames=2,
            completed_frames=2,
        ),
    }
    monkeypatch.setattr(
        runner, "_capture_data_plane_diagnostics", lambda _owners: before
    )
    monkeypatch.setattr(
        runner,
        "_wait_for_data_plane_idle",
        lambda _owners: after,
    )
    test = PromptTest(
        name="tts-local-remote",
        kind="audio_speech_pressure",
        prompt="hello",
        audio_response_format="mp3",
        speech_concurrency=4,
        speech_owner_count=2,
        speech_owner_topology="local_remote",
        speech_assert_data_plane_diagnostics=True,
        success=SuccessCriteria(
            min_chars=0,
            min_audio_bytes=1024,
            min_stream_chunks=2,
            min_stream_span_s=0.5,
        ),
    )

    result = runner._run_test(
        client,  # type: ignore[arg-type]
        model_id="org/TTS",
        test=test,
        repetition=1,
        artifact_dir=tmp_path,
    )

    assert result.passed is True
    assert "topology=local_remote" in result.output_text
    diagnostics = list(tmp_path.glob("*.data-plane.json"))
    assert len(diagnostics) == 1
    payload = json.loads(diagnostics[0].read_text())
    assert [owner["owner"] for owner in payload["owners"]] == [
        "owner-1-serving_local",
        "owner-2-remote_owner",
    ]
    assert payload["owners"][0]["delta"]["local_short_circuits"] == 8
    assert payload["owners"][0]["delta"]["remote_frames_published"] == 8


def test_model_owner_selection_settles_through_partial_topology_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _SettlingOwnerClient(_FakeClient):
        def __init__(self) -> None:
            super().__init__(
                live_placements=[
                    PlacementResult(
                        model_id="org/TTS",
                        instance_id="tts-instance",
                        node_ids=["node-a"],
                        ready=True,
                    )
                ]
            )
            self.owner_reads = 0

        def get_cluster_api_owners(self) -> list[ClusterApiOwner]:
            self.owner_reads += 1
            if self.owner_reads == 1:
                return [
                    ClusterApiOwner(
                        node_id="node-b", base_url="http://owner-b"
                    )
                ]
            return [
                ClusterApiOwner(node_id="node-a", base_url="http://owner-a"),
                ClusterApiOwner(node_id="node-b", base_url="http://owner-b"),
                ClusterApiOwner(node_id="node-c", base_url="http://owner-c"),
            ]

    sleeps: list[float] = []
    monkeypatch.setattr(
        "skulk_test_harness.orchestrator.time.sleep", sleeps.append
    )
    client = _SettlingOwnerClient()
    issues: list[Issue] = []

    owners, serving_node_id = _runner()._select_model_owners(
        client,  # type: ignore[arg-type]
        model_id="org/TTS",
        test_name="tts-local-remote",
        owner_count=3,
        owner_topology="local_remote",
        workload_name="speech test",
        issues=issues,
    )

    assert [owner.node_id for owner in owners] == ["node-a", "node-b", "node-c"]
    assert serving_node_id == "node-a"
    assert client.owner_reads == 2
    assert sleeps == [2.0]
    assert issues == []


def test_model_owner_selection_fails_after_bounded_topology_settle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _PersistentlyPartialOwnerClient(_FakeClient):
        def __init__(self) -> None:
            super().__init__(
                live_placements=[
                    PlacementResult(
                        model_id="org/TTS",
                        instance_id="tts-instance",
                        node_ids=["node-a"],
                        ready=True,
                    )
                ]
            )
            self.owner_reads = 0

        def get_cluster_api_owners(self) -> list[ClusterApiOwner]:
            self.owner_reads += 1
            return [
                ClusterApiOwner(node_id="node-b", base_url="http://owner-b"),
                ClusterApiOwner(node_id="node-c", base_url="http://owner-c"),
            ]

    sleeps: list[float] = []
    monkeypatch.setattr(
        "skulk_test_harness.orchestrator.time.sleep", sleeps.append
    )
    client = _PersistentlyPartialOwnerClient()
    issues: list[Issue] = []

    owners, serving_node_id = _runner()._select_model_owners(
        client,  # type: ignore[arg-type]
        model_id="org/TTS",
        test_name="tts-local-remote",
        owner_count=3,
        owner_topology="local_remote",
        workload_name="speech test",
        issues=issues,
    )

    assert owners == []
    assert serving_node_id is None
    assert client.owner_reads == 6
    assert sleeps == [2.0] * 5
    assert len(issues) == 1
    assert issues[0].evidence == {
        "serving_owner_count": 0,
        "remote_owner_count": 2,
        "required_owner_count": 3,
    }


def test_speech_pressure_rejects_non_idle_baseline_as_inconclusive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient(
        live_placements=[
            PlacementResult(
                model_id="org/TTS",
                instance_id="tts-instance",
                node_ids=["node-a"],
                ready=True,
            )
        ]
    )
    runner = _runner()
    monkeypatch.setattr(
        runner,
        "_capture_data_plane_diagnostics",
        lambda _owners: {
            "node-a": _data_snapshot("node-a", active_stream_queues=1),
            "node-b": _data_snapshot("node-b"),
        },
    )
    monkeypatch.setattr(
        runner,
        "_wait_for_data_plane_idle",
        lambda _owners: pytest.fail("contaminated baseline must not run pressure"),
    )
    test = PromptTest(
        name="tts-local-remote",
        kind="audio_speech_pressure",
        prompt="hello",
        audio_response_format="mp3",
        speech_concurrency=2,
        speech_owner_count=2,
        speech_owner_topology="local_remote",
        speech_assert_data_plane_diagnostics=True,
        success=SuccessCriteria(
            min_chars=0,
            min_audio_bytes=1024,
            min_stream_chunks=2,
            min_stream_span_s=0.5,
        ),
    )

    result = runner._run_test(
        client,  # type: ignore[arg-type]
        model_id="org/TTS",
        test=test,
        repetition=1,
        artifact_dir=tmp_path,
    )

    assert result.passed is False
    assert result.output_text == "speech pressure did not start"
    assert result.issues[0].message == (
        "DATA diagnostics baseline is not idle; pressure attribution would be "
        "inconclusive"
    )
    assert result.issues[0].evidence == {
        "owner": "owner-1-serving_local",
        "live_gauges": {"active_stream_queues": 1},
    }


def test_speech_pressure_treats_idle_reclamation_as_a_workload_anomaly() -> None:
    owners = [ClusterApiOwner(node_id="node-a", base_url="http://owner-a")]
    before = {"node-a": _data_snapshot("node-a")}
    after = {
        "node-a": _data_snapshot(
            "node-a",
            started_frames=1,
            completed_frames=1,
            idle_stream_reclaims=1,
        )
    }

    issues, _records = _score_data_plane_diagnostics(
        model_id="org/TTS",
        test_name="tts-pressure",
        owners=owners,
        serving_node_id="node-a",
        before=before,
        after=after,
        successful_streams=1,
        require_local_remote=False,
    )

    assert any(
        issue.evidence
        == {
            "owner": "owner-1-serving_local",
            "anomalies": {"idle_stream_reclaims": 1},
        }
        for issue in issues
    )


def test_speech_pressure_runs_chat_and_tts_concurrently(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient(
        models=[{"id": "org/Chat"}],
        live_placements=[
            PlacementResult(
                model_id="org/TTS",
                instance_id="tts-instance",
                node_ids=["node-a"],
                ready=True,
            ),
            PlacementResult(
                model_id="org/Chat",
                instance_id="chat-instance",
                node_ids=["node-b"],
                ready=True,
            ),
        ],
    )
    pressure_clients: list[_FakeClient] = []
    runner = _runner()

    def client_for_url(_url: str) -> _FakeClient:
        pressure_client = _FakeClient()
        pressure_clients.append(pressure_client)
        return pressure_client

    monkeypatch.setattr(runner, "_client_for_url", client_for_url)
    test = PromptTest(
        name="tts-chat-mixed",
        kind="audio_speech_pressure",
        prompt="hello",
        audio_response_format="mp3",
        max_tokens=64,
        speech_concurrency=2,
        speech_owner_count=2,
        speech_chat_model_id="org/Chat",
        speech_chat_concurrency=2,
        speech_chat_prompt="Reply with a short healthy response.",
        success=SuccessCriteria(
            min_chars=2,
            min_audio_bytes=1024,
            min_stream_chunks=2,
            min_stream_span_s=0.5,
        ),
    )
    spec = RunSpec(model_set="speech", test_set="pressure", mode="execute")
    report = RunReport.start("run-mixed", spec, [])

    result = runner._run_test(
        client,  # type: ignore[arg-type]
        model_id="org/TTS",
        test=test,
        repetition=1,
        artifact_dir=tmp_path,
        spec=spec,
        report=report,
    )

    assert result.passed is True
    assert "speech_requests=2 speech_successes=2" in result.output_text
    assert "chat_requests=2 chat_successes=2 failures=0" in result.output_text
    assert sum(len(item.speech_requests) for item in pressure_clients) == 2
    assert all(
        request["max_tokens"] is None
        for item in pressure_clients
        for request in item.speech_requests
    )
    assert sum(len(item.thinking_seen) for item in pressure_clients) == 2


def test_speech_pressure_releases_secondary_placement_after_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    runner = _runner()
    placement = PlacementResult(
        model_id="org/Chat",
        instance_id="chat-instance",
        created_by_harness=True,
        ready=True,
    )

    def fail_after_placement(_client: object, **kwargs: object) -> Never:
        secondary = kwargs["secondary_placements"]
        assert isinstance(secondary, list)
        secondary.append(("org/Chat", placement))
        raise RuntimeError("mixed pressure failed")

    monkeypatch.setattr(
        runner, "_run_audio_speech_pressure_test_inner", fail_after_placement
    )
    test = PromptTest(name="mixed", kind="audio_speech_pressure", prompt="hello")
    spec = RunSpec(
        model_set="speech",
        test_set="pressure",
        mode="execute",
        retain_instances=False,
    )
    report = RunReport.start("run-cleanup", spec, [])

    with pytest.raises(RuntimeError, match="mixed pressure failed"):
        runner._run_audio_speech_pressure_test(
            client,  # type: ignore[arg-type]
            model_id="org/TTS",
            test=test,
            repetition=1,
            artifact_dir=tmp_path,
            spec=spec,
            report=report,
            writer=None,
        )

    assert client.deleted == ["chat-instance"]


def test_score_streaming_audio_output_rejects_burst_chunks() -> None:
    execution = AudioSpeechExecution(
        audio=b"ID3" + (b"\x00" * 2048),
        media_type="audio/mpeg",
        elapsed_s=31.63,
        response_format="mp3",
        chunks=46,
        first_byte_s=31.62,
        chunk_sizes=[1024, 1024],
        chunk_arrival_s=[31.62, 31.626],
        streaming=True,
    )

    issues = _score_streaming_audio_output(
        "org/TTS",
        "tts-stream",
        execution,
        SuccessCriteria(min_stream_chunks=2, min_stream_span_s=0.5),
    )

    assert len(issues) == 1
    assert (
        issues[0].message == "Streaming response did not span the configured duration"
    )
    assert issues[0].evidence["min_stream_span_s"] == 0.5
    stream_span_s = issues[0].evidence["stream_span_s"]
    assert isinstance(stream_span_s, float)
    assert math.isclose(stream_span_s, 0.006, abs_tol=0.001)


def test_run_test_dispatches_audio_transcription(tmp_path: Path) -> None:
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt " + (b"\x00" * 32))
    client = _FakeClient()
    runner = _runner()
    test = PromptTest(
        name="stt",
        kind="audio_transcription",
        prompt="transcribe this",
        input_audio_path=audio_path,
        success=SuccessCriteria(min_chars=5, required_substrings=["hello"]),
    )

    result = runner._run_test(
        client,  # type: ignore[arg-type]
        model_id="org/STT",
        test=test,
        repetition=1,
        artifact_dir=tmp_path,
    )

    assert result.passed is True
    assert result.output_text == "hello world"
    assert client.transcription_requests[0]["filename"] == "sample.wav"


def test_run_test_dispatches_audio_translation_fixture(tmp_path: Path) -> None:
    audio_path = tmp_path / "french.wav"
    audio_path.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt " + (b"\x00" * 32))
    client = _FakeClient()
    runner = _runner()
    test = PromptTest(
        name="translation",
        kind="audio_translation",
        prompt="",
        input_audio_path=audio_path,
        transcription_language="fr",
        success=SuccessCriteria(
            min_chars=5,
            required_substrings=["hello", "project"],
        ),
    )

    result = runner._run_test(
        client,  # type: ignore[arg-type]
        model_id="org/Translation",
        test=test,
        repetition=1,
        artifact_dir=tmp_path,
    )

    assert result.passed is True
    assert result.output_text == "hello project"
    assert client.speech_requests == []
    assert client.translation_requests[0]["filename"] == "french.wav"
    assert client.translation_requests[0]["language"] == "fr"


def test_audio_transcription_infers_fixture_media_type(tmp_path: Path) -> None:
    audio_path = tmp_path / "sample.mp3"
    audio_path.write_bytes(b"ID3" + (b"\x00" * 32))
    client = _FakeClient()
    runner = _runner()
    test = PromptTest(
        name="stt",
        kind="audio_transcription",
        prompt="transcribe this",
        input_audio_path=audio_path,
        success=SuccessCriteria(min_chars=5, required_substrings=["hello"]),
    )

    result = runner._run_test(
        client,  # type: ignore[arg-type]
        model_id="org/STT",
        test=test,
        repetition=1,
        artifact_dir=tmp_path,
    )

    assert result.passed is True
    assert client.transcription_requests[0]["media_type"] == "audio/mpeg"


def test_run_test_persists_streaming_transcription_timeline(tmp_path: Path) -> None:
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(_wav_bytes())
    client = _FakeClient()
    runner = _runner()
    test = PromptTest(
        name="streaming-stt",
        kind="audio_transcription_streaming",
        prompt="transcribe this",
        input_audio_path=audio_path,
        transcription_cancel_after_deltas=1,
        success=SuccessCriteria(
            min_chars=5,
            min_transcript_deltas=2,
            required_substrings=["hello"],
        ),
    )

    result = runner._run_test(
        client,  # type: ignore[arg-type]
        model_id="org/STT",
        test=test,
        repetition=1,
        artifact_dir=tmp_path,
    )

    assert result.passed is True
    assert result.output_text == "hello world"
    assert result.metrics.chunks == 2
    assert result.artifact_path is not None
    timeline = json.loads(result.artifact_path.read_text())
    assert timeline["text"] == "hello world"
    assert timeline["cancellation_probe"]["canceled"] is True
    assert len(client.streaming_transcription_requests) == 2


def test_generated_streaming_transcription_fixture_is_normalized_to_24khz(
    tmp_path: Path,
) -> None:
    tts_placement = PlacementResult(
        model_id="org/TTS",
        instance_id="tts-instance",
        ready=True,
    )
    client = _FakeClient(
        live_placements=[tts_placement],
        models=[{"id": "org/STT"}, {"id": "org/TTS"}],
    )
    test = PromptTest(
        name="streaming-stt-generated",
        kind="audio_transcription_streaming",
        prompt="transcribe this",
        speech_synthesis_model_id="org/TTS",
        success=SuccessCriteria(
            min_chars=5,
            min_audio_bytes=1024,
            min_transcript_deltas=2,
            required_substrings=["hello"],
        ),
    )

    result = _runner()._run_test(
        client,  # type: ignore[arg-type]
        model_id="org/STT",
        test=test,
        repetition=1,
        artifact_dir=tmp_path,
        spec=RunSpec(model_set="m", test_set="t", mode="execute"),
        report=_report(),
    )

    assert result.passed is True
    submitted = client.streaming_transcription_requests[0]["audio"]
    assert isinstance(submitted, bytes)
    with wave.open(io.BytesIO(submitted), "rb") as reader:
        assert reader.getnchannels() == 1
        assert reader.getsampwidth() == 2
        assert reader.getframerate() == 24_000


def test_pcm16_from_wav_downmixes_stereo() -> None:
    pcm16, sample_rate = _pcm16_from_wav(_wav_bytes(channels=2, sample_rate=16_000))

    assert sample_rate == 16_000
    assert len(pcm16) == 800 * 2
    assert pcm16[:2] == b"\x00\x01"


def test_pcm16_from_wav_resamples_realtime_fixture_to_24khz() -> None:
    pcm16, sample_rate = _pcm16_from_wav(
        _wav_bytes(sample_rate=16_000),
        target_sample_rate=24_000,
    )

    assert sample_rate == 24_000
    assert len(pcm16) == 1_200 * 2
    normalized = _wav_from_pcm16(pcm16, sample_rate=sample_rate)
    with wave.open(io.BytesIO(normalized), "rb") as reader:
        assert reader.getnchannels() == 1
        assert reader.getsampwidth() == 2
        assert reader.getframerate() == 24_000
        assert reader.getnframes() == 1_200


def test_realtime_transcription_roundtrip_runs_local_remote_and_cancel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stt_placement = PlacementResult(
        model_id="org/RealtimeSTT",
        instance_id="stt-instance",
        node_ids=["node-a"],
        ready=True,
    )
    tts_placement = PlacementResult(
        model_id="org/TTS",
        instance_id="tts-instance",
        node_ids=["node-b"],
        ready=True,
    )
    client = _FakeClient(
        live_placements=[stt_placement, tts_placement],
        models=[
            {"id": "org/RealtimeSTT"},
            {"id": "org/TTS"},
            {"id": "org/Chat", "tasks": ["TextGeneration"]},
        ],
    )
    owner_clients: list[_FakeClient] = []
    cancellation_release_checks: list[int] = []
    runner = _runner()

    def client_for_url(_url: str) -> _FakeClient:
        owner_client = _FakeClient()
        owner_clients.append(owner_client)
        return owner_client

    monkeypatch.setattr(runner, "_client_for_url", client_for_url)
    monkeypatch.setattr(
        runner,
        "_capture_provider_diagnostics",
        lambda _owners: {"node-a": _provider_snapshot("node-a")},
    )

    def wait_for_cancellation_release(
        _owners: list[ClusterApiOwner],
        *,
        before: dict[str, ProviderCapabilityDiagnosticsSnapshot],
    ) -> dict[str, ProviderCapabilityDiagnosticsSnapshot]:
        assert before["node-a"].active_streams == 0
        request_count = sum(
            len(owner_client.realtime_requests) for owner_client in owner_clients
        )
        cancellation_release_checks.append(request_count)
        return before

    monkeypatch.setattr(
        runner,
        "_wait_for_realtime_cancellation_release",
        wait_for_cancellation_release,
    )
    test = PromptTest(
        name="realtime-roundtrip",
        kind="realtime_transcription",
        prompt="Hello world from Skulk realtime speech.",
        speech_synthesis_model_id="org/TTS",
        speech_owner_count=2,
        speech_owner_topology="local_remote",
        realtime_pace_audio=False,
        realtime_cancel_after_frames=2,
        success=SuccessCriteria(
            min_chars=5,
            min_audio_bytes=1024,
            min_transcript_deltas=1,
            required_substrings=["hello"],
        ),
    )
    spec = RunSpec(model_set="m", test_set="t", mode="execute")
    report = RunReport.start("run-realtime", spec, [])

    result = runner._run_test(
        client,  # type: ignore[arg-type]
        model_id="org/RealtimeSTT",
        test=test,
        repetition=1,
        artifact_dir=tmp_path,
        spec=spec,
        report=report,
    )

    assert result.passed is True
    assert result.output_text.count("hello world") == 2
    assert len(owner_clients) == 3
    requests = [
        request
        for owner_client in owner_clients
        for request in owner_client.realtime_requests
    ]
    assert requests[0]["cancel_after_frames"] == 2
    assert [request["cancel_after_frames"] for request in requests[1:]] == [0, 0]
    assert cancellation_release_checks == [1]
    assert all(request["model_id"] == "org/RealtimeSTT" for request in requests)
    assert all(request["sample_rate"] == 24_000 for request in requests)
    assert all(request["response_model_id"] is None for request in requests)
    assert all(request["response_tts_model_id"] is None for request in requests)
    assert result.artifact_path is not None
    assert result.artifact_path.exists()
    metadata_path = result.artifact_path.with_suffix(
        f"{result.artifact_path.suffix}.realtime.json"
    )
    metadata = json.loads(metadata_path.read_text())
    assert metadata["speech_synthesis_model_id"] == "org/TTS"
    assert [session["owner"] for session in metadata["sessions"]] == [
        "owner-1-serving_local",
        "owner-2-remote_owner",
    ]
    assert metadata["cancellation"]["canceled"] is True


def test_fabric_speech_chain_mounts_participants_and_persists_response_audio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The chain suite must exercise STT, chat, and TTS through its public edge."""

    placements = [
        PlacementResult(
            model_id=model_id,
            instance_id=f"instance-{index}",
            node_ids=["node-a"],
            ready=True,
        )
        for index, model_id in enumerate(
            ("org/RealtimeSTT", "org/TTS", "org/Chat"), start=1
        )
    ]
    client = _FakeClient(
        live_placements=placements,
        models=[{"id": placement.model_id} for placement in placements],
    )
    owner_client = _FakeClient()
    runner = _runner()
    monkeypatch.setattr(runner, "_client_for_url", lambda _url: owner_client)
    fixture_path = tmp_path / "deterministic.wav"
    fixture_audio = _wav_bytes()
    fixture_path.write_bytes(fixture_audio)

    test = PromptTest(
        name="fabric-speech-chain",
        kind="fabric_speech_chain",
        prompt="Hello world from the Skulk realtime speech battery.",
        input_audio_path=fixture_path,
        realtime_response_model_id="org/Chat",
        realtime_response_tts_model_id="org/TTS",
        max_tokens=96,
        enable_thinking=False,
        realtime_pace_audio=False,
        success=SuccessCriteria(
            min_chars=5,
            min_audio_bytes=1024,
            min_transcript_deltas=1,
            required_substrings=["hello"],
        ),
    )
    spec = RunSpec(model_set="m", test_set="t", mode="execute")
    report = RunReport.start("run-fabric-speech", spec, [])

    result = runner._run_test(
        client,  # type: ignore[arg-type]
        model_id="org/RealtimeSTT",
        test=test,
        repetition=1,
        artifact_dir=tmp_path,
        spec=spec,
        report=report,
    )

    assert result.passed is True
    assert "hello world" in result.output_text
    assert "hello from the assistant" in result.output_text
    request = owner_client.realtime_requests[0]
    assert request["fabric_chain"] is True
    assert request["response_model_id"] == "org/Chat"
    assert request["response_tts_model_id"] == "org/TTS"
    assert request["response_max_output_tokens"] == 96
    assert request["response_enable_thinking"] is False
    assert client.speech_requests == []
    assert list(tmp_path.glob("*.mp3"))
    assert {placement.model_id for placement in report.placements} == {
        "org/TTS",
        "org/Chat",
    }
    assert result.artifact_path is not None
    metadata = json.loads(
        result.artifact_path.with_suffix(
            f"{result.artifact_path.suffix}.realtime.json"
        ).read_text()
    )
    assert metadata["speech_synthesis_model_id"] is None
    assert metadata["input_audio_source"] == "configured_fixture"
    assert metadata["input_audio_sha256"] == hashlib.sha256(
        _wav_from_pcm16(
            _pcm16_from_wav(fixture_audio, target_sample_rate=24_000)[0],
            sample_rate=24_000,
        )
    ).hexdigest()


def test_realtime_conversation_persists_vad_and_barge_in_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The conversational suite must prove two automatic turns and interruption."""

    placements = [
        PlacementResult(
            model_id=model_id,
            instance_id=f"instance-{index}",
            node_ids=["node-a"],
            ready=True,
        )
        for index, model_id in enumerate(
            ("org/RealtimeSTT", "org/TTS", "org/Chat"), start=1
        )
    ]
    client = _FakeClient(
        live_placements=placements,
        models=[{"id": placement.model_id} for placement in placements],
    )
    owner_client = _FakeClient()
    runner = _runner()
    monkeypatch.setattr(runner, "_client_for_url", lambda _url: owner_client)

    test = PromptTest(
        name="realtime-conversation",
        kind="realtime_conversation",
        prompt="Hello world from the conversational speech battery.",
        speech_synthesis_model_id="org/TTS",
        realtime_response_model_id="org/Chat",
        realtime_response_tts_model_id="org/TTS",
        realtime_pace_audio=False,
        realtime_server_vad=True,
        realtime_turn_count=2,
        realtime_barge_in=True,
        success=SuccessCriteria(
            min_chars=5,
            min_audio_bytes=1024,
            min_transcript_deltas=1,
            required_substrings=["hello"],
        ),
    )
    spec = RunSpec(model_set="m", test_set="t", mode="execute")
    report = RunReport.start("run-conversation", spec, [])

    result = runner._run_test(
        client,  # type: ignore[arg-type]
        model_id="org/RealtimeSTT",
        test=test,
        repetition=1,
        artifact_dir=tmp_path,
        spec=spec,
        report=report,
    )

    assert result.passed is True
    request = owner_client.realtime_requests[0]
    assert request["fabric_chain"] is False
    assert request["server_vad"] is True
    assert request["turn_count"] == 2
    assert request["barge_in"] is True
    assert list(tmp_path.glob("*.mp3"))
    assert result.artifact_path is not None
    metadata_path = result.artifact_path.with_suffix(
        f"{result.artifact_path.suffix}.realtime.json"
    )
    metadata = json.loads(metadata_path.read_text())
    assert metadata["sessions"][0]["turns"] == 2
    assert metadata["sessions"][0]["response_statuses"] == [
        "cancelled",
        "completed",
    ]
    assert metadata["sessions"][0]["barge_in_sent"] is True


def test_realtime_transcription_retries_transient_busy_admission() -> None:
    class BusyOnceClient(_FakeClient):
        attempts = 0

        def realtime_transcription(
            self, **kwargs: object
        ) -> RealtimeTranscriptionExecution:
            self.attempts += 1
            if self.attempts == 1:
                raise SkulkApiError(
                    "WS",
                    "/v1/realtime",
                    0,
                    "All realtime STT runners for this model are already busy",
                )
            return super().realtime_transcription(**kwargs)  # type: ignore[arg-type]

    client = BusyOnceClient()

    execution = HarnessRunner._run_realtime_transcription_after_release(
        client,  # type: ignore[arg-type]
        model_id="org/RealtimeSTT",
        pcm16=b"\x00\x00" * 800,
        sample_rate=8_000,
        frame_duration_ms=100,
        pace_audio=False,
    )

    assert client.attempts == 2
    assert execution.text == "hello world"


def test_realtime_transcription_releases_unready_secondary_placement(
    tmp_path: Path,
) -> None:
    client = _FakeClient(models=[{"id": "org/RealtimeSTT"}, {"id": "org/TTS"}])
    runner = _runner()
    runner._ensure_model_placed = lambda *_args, **_kwargs: PlacementResult(  # type: ignore[method-assign]
        model_id="org/TTS",
        instance_id="tts-instance",
        created_by_harness=True,
        ready=False,
    )
    test = PromptTest(
        name="realtime-roundtrip",
        kind="realtime_transcription",
        prompt="Hello world from Skulk realtime speech.",
        speech_synthesis_model_id="org/TTS",
    )
    spec = RunSpec(
        model_set="m",
        test_set="t",
        mode="execute",
        retain_instances=False,
    )
    report = RunReport.start("run-realtime-cleanup", spec, [])

    result = runner._run_realtime_transcription_test(
        client,  # type: ignore[arg-type]
        model_id="org/RealtimeSTT",
        test=test,
        repetition=1,
        artifact_dir=tmp_path,
        spec=spec,
        report=report,
        writer=None,
    )

    assert result.passed is False
    assert client.deleted == ["tts-instance"]
    assert client.speech_requests == []


def test_realtime_transcription_records_secondary_placement_transport_error(
    tmp_path: Path,
) -> None:
    client = _FakeClient(models=[{"id": "org/RealtimeSTT"}, {"id": "org/TTS"}])
    runner = _runner()

    def raise_timeout(*_args: object, **_kwargs: object) -> Never:
        raise httpx.ReadTimeout("preview timed out")

    runner._ensure_model_placed = raise_timeout  # type: ignore[method-assign]
    test = PromptTest(
        name="realtime-roundtrip",
        kind="realtime_transcription",
        prompt="Hello world from Skulk realtime speech.",
        speech_synthesis_model_id="org/TTS",
    )
    spec = RunSpec(model_set="m", test_set="t", mode="execute")
    report = RunReport.start("run-realtime-timeout", spec, [])

    result = runner._run_test(
        client,  # type: ignore[arg-type]
        model_id="org/RealtimeSTT",
        test=test,
        repetition=1,
        artifact_dir=tmp_path,
        spec=spec,
        report=report,
    )

    assert result.passed is False
    assert result.issues[0].message == "Realtime transcription roundtrip failed"
    assert "preview timed out" in str(result.issues[0].evidence["error"])
    assert result.issues[0].evidence["speech_synthesis_model_id"] == "org/TTS"


def test_realtime_provider_diagnostics_cover_success_and_cancel() -> None:
    before = {
        "node-a": _provider_snapshot("node-a"),
        "node-b": _provider_snapshot("node-b"),
    }
    successful = RealtimeTranscriptionExecution(
        text="hello world",
        elapsed_s=0.2,
        first_transcript_s=0.1,
        input_bytes=3200,
        input_frames=10,
        transcript_deltas=2,
        event_types=[],
    )
    cancelled = RealtimeTranscriptionExecution(
        text="",
        elapsed_s=0.05,
        first_transcript_s=None,
        input_bytes=640,
        input_frames=2,
        transcript_deltas=0,
        event_types=[],
        canceled=True,
    )
    after = {
        "node-a": _provider_snapshot(
            "node-a",
            admitted_streams=2,
            input_frames=16,
            input_media_bytes=3840,
            output_frames=3,
            completed_streams=1,
            cancelled_streams=1,
            cancellation_requests=1,
        ),
        "node-b": _provider_snapshot("node-b"),
    }

    issues, records = _score_realtime_provider_diagnostics(
        model_id="org/RealtimeSTT",
        test_name="realtime",
        owners=[
            ClusterApiOwner(node_id="node-a", base_url="http://node-a"),
            ClusterApiOwner(node_id="node-b", base_url="http://node-b"),
        ],
        serving_node_id="node-a",
        before=before,
        after=after,
        successful_sessions=[successful],
        cancellation_session=cancelled,
    )

    assert issues == []
    assert len(records) == 2


def test_speech_roundtrip_records_secondary_placement_transport_error(
    tmp_path: Path,
) -> None:
    client = _FakeClient()
    runner = _runner()

    def _raise_timeout(*_args: object, **_kwargs: object) -> None:
        raise httpx.ReadTimeout("preview timed out")

    runner._ensure_model_placed = _raise_timeout  # type: ignore[method-assign]
    test = PromptTest(
        name="roundtrip",
        kind="speech_roundtrip",
        prompt="hello",
        transcription_model_id="org/STT",
    )
    spec = RunSpec(model_set="m", test_set="t", mode="execute")
    report = _report()

    result = runner._run_test(
        client,  # type: ignore[arg-type]
        model_id="org/TTS",
        test=test,
        repetition=1,
        artifact_dir=tmp_path,
        spec=spec,
        report=report,
    )

    assert result.passed is False
    assert result.issues[0].message == "Speech roundtrip request failed"
    assert "preview timed out" in str(result.issues[0].evidence["error"])
    assert result.issues[0].evidence["transcription_model_id"] == "org/STT"


def test_speech_roundtrip_records_stt_discovery_transport_error(
    tmp_path: Path,
) -> None:
    class _TimeoutListModelsClient(_FakeClient):
        def list_models(self) -> list[dict[str, object]]:
            raise httpx.ReadTimeout("models timed out")

    runner = _runner()
    test = PromptTest(
        name="roundtrip",
        kind="speech_roundtrip",
        prompt="hello",
    )
    spec = RunSpec(model_set="m", test_set="t", mode="execute")
    report = _report()

    result = runner._run_test(
        _TimeoutListModelsClient(),  # type: ignore[arg-type]
        model_id="org/TTS",
        test=test,
        repetition=1,
        artifact_dir=tmp_path,
        spec=spec,
        report=report,
    )

    assert result.passed is False
    assert result.issues[0].message == "Speech roundtrip request failed"
    assert "models timed out" in str(result.issues[0].evidence["error"])
    assert result.issues[0].evidence["transcription_model_id"] is None


def test_speech_roundtrip_persists_generated_audio_artifact(
    tmp_path: Path,
) -> None:
    client = _FakeClient()
    runner = _runner()
    runner._ensure_model_placed = lambda *_args, **_kwargs: PlacementResult(  # type: ignore[method-assign]
        model_id="org/STT",
        instance_id="stt-instance",
        ready=True,
        created_by_harness=False,
    )
    test = PromptTest(
        name="roundtrip",
        kind="speech_roundtrip",
        prompt="hello",
        transcription_model_id="org/STT",
        success=SuccessCriteria(
            min_chars=5,
            min_audio_bytes=1024,
            required_substrings=["hello"],
        ),
    )
    spec = RunSpec(model_set="m", test_set="t", mode="execute")
    report = _report()

    result = runner._run_test(
        client,  # type: ignore[arg-type]
        model_id="org/TTS",
        test=test,
        repetition=1,
        artifact_dir=tmp_path,
        spec=spec,
        report=report,
    )

    assert result.passed is True
    assert result.output_text == "hello world"
    assert result.metrics.word_error_rate == 1.0
    assert result.artifact_path is not None
    assert result.artifact_path == tmp_path / "org-tts--roundtrip--rep-1.wav"
    audio = result.artifact_path.read_bytes()
    assert audio.startswith(b"RIFF")
    assert client.transcription_requests[0]["audio"] == audio


def test_word_error_rate_normalizes_case_and_punctuation() -> None:
    assert _word_error_rate("Hello, WORLD!", "hello world") == 0.0
    assert _word_error_rate("one two three four", "one two four") == 0.25


def test_score_transcript_fidelity_rejects_unrelated_speech() -> None:
    issues = _score_transcript_fidelity(
        "org/TTS",
        "semantic-roundtrip",
        reference="the quick brown fox jumps over the lazy dog",
        transcript="have a little",
        criteria=SuccessCriteria(max_word_error_rate=0.25),
    )

    assert len(issues) == 1
    assert issues[0].severity == "error"
    assert "word error rate exceeded" in issues[0].message.lower()
    measured_word_error_rate = issues[0].evidence["word_error_rate"]
    assert isinstance(measured_word_error_rate, float)
    assert measured_word_error_rate > 0.25


def test_speech_roundtrip_applies_word_error_rate_gate(tmp_path: Path) -> None:
    client = _FakeClient()
    runner = _runner()
    runner._ensure_model_placed = lambda *_args, **_kwargs: PlacementResult(  # type: ignore[method-assign]
        model_id="org/STT",
        instance_id="stt-instance",
        ready=True,
        created_by_harness=False,
    )
    test = PromptTest(
        name="semantic-roundtrip",
        kind="speech_roundtrip",
        prompt="the quick brown fox jumps over the lazy dog",
        transcription_model_id="org/STT",
        success=SuccessCriteria(
            min_chars=5,
            min_audio_bytes=1024,
            max_word_error_rate=0.25,
        ),
    )

    result = runner._run_test(
        client,  # type: ignore[arg-type]
        model_id="org/TTS",
        test=test,
        repetition=1,
        artifact_dir=tmp_path,
        spec=RunSpec(model_set="m", test_set="t", mode="execute"),
        report=_report(),
    )

    assert result.passed is False
    assert result.metrics.word_error_rate is not None
    assert result.metrics.word_error_rate > 0.25
    assert any(
        "word error rate exceeded" in issue.message.lower() for issue in result.issues
    )


def test_speech_translation_roundtrip_uses_translation_endpoint(
    tmp_path: Path,
) -> None:
    """Translation roundtrips should synthesize, translate, score, and persist."""

    client = _FakeClient()
    runner = _runner()
    runner._ensure_model_placed = lambda *_args, **_kwargs: PlacementResult(  # type: ignore[method-assign]
        model_id="org/Canary",
        instance_id="translation-instance",
        ready=True,
        created_by_harness=False,
    )
    test = PromptTest(
        name="translation-roundtrip",
        kind="speech_translation_roundtrip",
        prompt="Bonjour du projet Skulk.",
        transcription_model_id="org/Canary",
        transcription_language="fr",
        success=SuccessCriteria(
            min_chars=5,
            min_audio_bytes=1024,
            required_substrings=["project"],
            max_word_error_rate=0,
        ),
    )

    result = runner._run_test(
        client,  # type: ignore[arg-type]
        model_id="org/TTS",
        test=test,
        repetition=1,
        artifact_dir=tmp_path,
        spec=RunSpec(model_set="m", test_set="t", mode="execute"),
        report=_report(),
    )

    assert result.passed is True
    assert result.output_text == "hello project"
    assert result.metrics.word_error_rate is None
    assert client.translation_requests[0]["model_id"] == "org/Canary"
    assert client.translation_requests[0]["language"] == "fr"
    assert result.artifact_path is not None
    assert result.artifact_path.read_bytes().startswith(b"RIFF")


def test_speech_reference_roundtrip_generates_and_conditions_audio(
    tmp_path: Path,
) -> None:
    client = _FakeClient()
    runner = _runner()
    runner._ensure_model_placed = lambda *_args, **_kwargs: PlacementResult(  # type: ignore[method-assign]
        model_id="org/Donor",
        instance_id="donor-instance",
        ready=True,
        created_by_harness=False,
    )
    test = PromptTest(
        name="reference-roundtrip",
        kind="speech_reference_roundtrip",
        prompt="hello world",
        reference_model_id="org/Donor",
        reference_text="reference words",
        transcription_model_id="org/STT",
        success=SuccessCriteria(
            min_chars=5,
            min_audio_bytes=1024,
            max_word_error_rate=0.25,
        ),
    )

    result = runner._run_test(
        client,  # type: ignore[arg-type]
        model_id="org/QwenBase",
        test=test,
        repetition=1,
        artifact_dir=tmp_path,
        spec=RunSpec(model_set="m", test_set="t", mode="execute"),
        report=_report(),
    )

    assert result.passed is True
    assert result.output_text == "hello world"
    assert result.metrics.word_error_rate == 0.0
    assert len(client.speech_requests) == 2
    assert len(client.transcription_requests) == 1
    reference_audio = client.speech_requests[0]["reference_audio"]
    assert reference_audio is None
    assert client.speech_requests[1]["reference_audio"] == _wav_bytes()
    assert client.speech_requests[1]["reference_text"] == "reference words"
    assert (
        tmp_path / "org-qwenbase--reference-roundtrip-reference--rep-1.wav"
    ).exists()
    assert result.artifact_path is not None
    assert result.artifact_path.exists()


def test_speech_reference_roundtrip_requires_stt_for_wer(tmp_path: Path) -> None:
    donor_placement = PlacementResult(
        model_id="org/Donor",
        instance_id="donor-instance",
        ready=True,
    )
    client = _FakeClient(
        live_placements=[donor_placement],
        models=[{"id": "org/QwenBase"}, {"id": "org/Donor"}],
    )
    test = PromptTest(
        name="reference-roundtrip-no-stt",
        kind="speech_reference_roundtrip",
        prompt="hello world",
        reference_model_id="org/Donor",
        success=SuccessCriteria(
            min_audio_bytes=1024,
            max_word_error_rate=0.25,
        ),
    )

    result = _runner()._run_test(
        client,  # type: ignore[arg-type]
        model_id="org/QwenBase",
        test=test,
        repetition=1,
        artifact_dir=tmp_path,
        spec=RunSpec(model_set="m", test_set="t", mode="execute"),
        report=_report(),
    )

    assert result.passed is False
    assert any("No STT model found" in str(issue.evidence) for issue in result.issues)


def test_audio_voices_requires_expected_inventory(tmp_path: Path) -> None:
    client = _FakeClient()
    result = _runner()._run_test(
        client,  # type: ignore[arg-type]
        model_id="org/CustomVoice",
        test=PromptTest(
            name="voices",
            kind="audio_voices",
            prompt="",
            expected_voice_ids=["angus", "ember"],
            require_exact_voice_ids=True,
            expected_voice_kind="reference",
            expected_voice_language="en",
            success=SuccessCriteria(min_chars=0),
        ),
        repetition=1,
        artifact_dir=tmp_path,
    )

    assert result.passed is True
    assert "angus" in result.output_text


def test_audio_voices_rejects_extra_or_mistyped_inventory(tmp_path: Path) -> None:
    result = _runner()._run_test(
        _FakeClient(),  # type: ignore[arg-type]
        model_id="org/ManagedVoices",
        test=PromptTest(
            name="voices",
            kind="audio_voices",
            prompt="",
            expected_voice_ids=["angus"],
            require_exact_voice_ids=True,
            expected_voice_kind="builtin",
            expected_voice_language="fr",
            success=SuccessCriteria(min_chars=0),
        ),
        repetition=1,
        artifact_dir=tmp_path,
    )

    assert result.passed is False
    messages = {issue.message for issue in result.issues}
    assert "Voice catalog included unexpected identifiers" in messages
    assert "Voice catalog reported an unexpected source kind" in messages
    assert "Voice catalog omitted the required language tag" in messages


def test_ensure_model_placed_fast_fails_when_instance_never_appears() -> None:
    class _NoAppearanceClient(_FakeClient):
        def get_store_registry(self) -> None:
            return None

        def get_placement_previews(
            self, model_id: str, *, excluded_node_ids=None
        ) -> list[dict[str, object]]:
            del model_id, excluded_node_ids
            return [
                {
                    "sharding": "Pipeline",
                    "instance_meta": "MlxRing",
                    "instance": {
                        "MlxRingInstance": {
                            "shardAssignments": {
                                "modelId": "m/Foo",
                                "nodeToRunner": {"node-a": "runner-a"},
                                "runnerToShard": {"runner-a": {}},
                            }
                        }
                    },
                }
            ]

        def place_model(self, **_kwargs) -> None:
            return None

    client = _NoAppearanceClient(models=[{"id": "m/Foo"}])
    runner = HarnessRunner(
        config=HarnessConfig(
            placement_appearance_timeout_s=0.01,
            poll_interval_s=0.001,
        ),
        model_sets={},
        test_sets={},
    )
    report = _report()
    spec = RunSpec(model_set="m", test_set="t", mode="execute")

    placement = runner._ensure_model_placed(client, "m/Foo", spec, report)  # type: ignore[arg-type]

    assert placement is not None
    assert placement.created_by_harness is True
    assert placement.ready is False
    # The model-scoped wait returns a typed cause; issue reporting is now the
    # single responsibility of _run_model_lifecycle, so no issue is appended here.
    assert placement.unavailable_reason == "never_appeared"
    assert placement.instance_id is None


def test_ensure_model_placed_reports_unverified_requested_sharding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _PlacementClient(_FakeClient):
        def get_placement_previews(
            self, model_id: str, *, excluded_node_ids=None
        ) -> list[dict[str, object]]:
            del model_id, excluded_node_ids
            return [
                {
                    "sharding": "Tensor",
                    "instance_meta": "MlxRing",
                    "instance": {
                        "MlxRingInstance": {
                            "shardAssignments": {
                                "modelId": "m/Foo",
                                "nodeToRunner": {
                                    "node-a": "runner-a",
                                    "node-b": "runner-b",
                                },
                                "runnerToShard": {
                                    "runner-a": {"TensorShardMetadata": {}},
                                    "runner-b": {"TensorShardMetadata": {}},
                                },
                            }
                        }
                    },
                }
            ]

        def place_model(self, **_kwargs: object) -> None:
            return None

    client = _PlacementClient(models=[{"id": "m/Foo"}])
    runner = _runner()
    monkeypatch.setattr(
        runner,
        "_wait_for_model_ready",
        lambda *_args, **_kwargs: PlacementResult(
            model_id="m/Foo",
            instance_id="instance-a",
            node_ids=["node-a", "node-b"],
            sharding=None,
            instance_meta="MlxRingInstance",
            ready=True,
        ),
    )
    report = _report()
    spec = RunSpec(
        model_set="m",
        test_set="t",
        mode="execute",
        placement=PlacementPolicy(
            strategy="exact",
            sharding="Tensor",
            instance_meta="MlxRing",
            min_nodes=2,
        ),
    )

    placement = runner._ensure_model_placed(client, "m/Foo", spec, report)  # type: ignore[arg-type]

    assert placement is not None
    assert placement.ready is False
    assert placement.unavailable_reason == "placement_contract_mismatch"
    assert placement.sharding is None
    assert [(issue.severity, issue.message) for issue in report.issues] == [
        (
            "error",
            "Live placement did not satisfy the requested placement contract",
        )
    ]
    assert report.issues[0].evidence == {
        "requested_sharding": "Tensor",
        "observed_sharding": "unverifiable",
        "requested_instance_meta": "MlxRing",
        "observed_instance_meta": "MlxRingInstance",
        "requested_min_nodes": 2,
        "requested_max_nodes": "",
        "observed_node_count": 2,
        "instance_id": "instance-a",
    }


def test_ensure_store_download_reports_transport_timeout() -> None:
    class _TimeoutDownloadClient(_FakeClient):
        def request_store_download(self, model_id: str) -> None:
            del model_id
            raise httpx.ReadTimeout("timed out")

    runner = _runner()
    report = _report()

    runner._ensure_store_download(
        _TimeoutDownloadClient(),  # type: ignore[arg-type]
        "m/Slow",
        report,
    )

    assert [(issue.severity, issue.message) for issue in report.issues] == [
        ("warning", "Failed to request model-store download")
    ]
    assert "timed out" in str(report.issues[0].evidence["error"])


def test_clear_deferred_placement_issues_keeps_real_run_errors() -> None:
    report = _report()
    report.issues.extend(
        [
            Issue(
                severity="error",
                model_id="m/Foo",
                message="No usable placement preview found before execution",
            ),
            Issue(
                severity="error",
                model_id="m/Foo",
                message="Placement request failed",
            ),
            Issue(
                severity="error",
                model_id="m/Foo",
                message=(
                    "Timed out waiting for placed model to appear in cluster "
                    "state; treating as a placement refusal/give-up"
                ),
            ),
            Issue(
                severity="error",
                model_id="m/Foo",
                message="Model run failed; continuing to next model",
            ),
            Issue(
                severity="error",
                model_id="m/Bar",
                message="No usable placement preview found before execution",
            ),
        ]
    )

    _clear_deferred_placement_issues(report, "m/Foo")

    assert [(issue.model_id, issue.message) for issue in report.issues] == [
        ("m/Foo", "Model run failed; continuing to next model"),
        ("m/Bar", "No usable placement preview found before execution"),
    ]


def test_model_lifecycle_reports_when_every_test_excludes_model(
    tmp_path: Path,
) -> None:
    client = _FakeClient()
    runner = _runner()
    runner._ensure_model_placed = lambda *_a, **_k: PlacementResult(  # type: ignore[method-assign]
        model_id="m/Foo",
        instance_id="inst-1",
        created_by_harness=True,
        ready=True,
    )
    spec = RunSpec(model_set="m", test_set="scoped", mode="execute")
    report = RunReport.start("run-1", spec, [])

    placed = runner._run_model_lifecycle(
        client,  # type: ignore[arg-type]
        ModelRef(model_id="m/Foo", source="explicit"),
        spec,
        report,
        HarnessTestSet(
            name="scoped",
            tests=[
                PromptTest(
                    name="other-model-only",
                    prompt="hello",
                    model_ids=["m/Bar"],
                )
            ],
        ),
        ReportWriter(tmp_path),
        {},
    )

    assert placed is True
    assert report.results == []
    assert [
        (issue.severity, issue.model_id, issue.message) for issue in report.issues
    ] == [
        (
            "error",
            "m/Foo",
            "No tests in the selected test set apply to this model",
        )
    ]


# --- staged-model eviction gating (only after a real harness teardown) -----


def _drive_lifecycle(
    runner: HarnessRunner,
    client: "_FakeClient",
    *,
    retain_instances: bool,
    delete_staged_models: bool,
    created_by_harness: bool,
    tmp_path: Path,
) -> None:
    placement = PlacementResult(
        model_id="m/Foo",
        instance_id="inst-1",
        created_by_harness=created_by_harness,
        ready=True,
    )
    runner._ensure_model_placed = lambda *_a, **_k: placement  # type: ignore[method-assign]
    spec = RunSpec(
        model_set="m",
        test_set="t",
        mode="execute",
        retain_instances=retain_instances,
        delete_staged_models=delete_staged_models,
    )
    report = RunReport.start("run-1", spec, [])
    runner._run_model_lifecycle(
        client,  # type: ignore[arg-type]
        ModelRef(model_id="m/Foo", source="explicit"),
        spec,
        report,
        HarnessTestSet(name="t", tests=[]),
        ReportWriter(tmp_path),
        {},
    )


def test_eviction_skipped_when_instance_retained(tmp_path: Path) -> None:
    # --delete-staged-models WITHOUT --delete-created-instances: the instance is
    # kept, so its weights MUST NOT be evicted out from under it.
    client = _FakeClient()
    _drive_lifecycle(
        _runner(),
        client,
        retain_instances=True,
        delete_staged_models=True,
        created_by_harness=True,
        tmp_path=tmp_path,
    )
    assert client.deleted == []  # retained: no teardown
    assert client.evicted == []  # and therefore no eviction


def test_eviction_skipped_for_reused_user_instance(tmp_path: Path) -> None:
    # Placement reused an existing (user-owned) instance the harness did not
    # create: never tear it down, never evict its weights.
    client = _FakeClient()
    _drive_lifecycle(
        _runner(),
        client,
        retain_instances=False,
        delete_staged_models=True,
        created_by_harness=False,
        tmp_path=tmp_path,
    )
    assert client.deleted == []
    assert client.evicted == []


def test_eviction_runs_after_harness_teardown(tmp_path: Path) -> None:
    # The intended path: a harness-created instance with teardown enabled is torn
    # down, and only then are its staged weights evicted.
    client = _FakeClient()
    _drive_lifecycle(
        _runner(),
        client,
        retain_instances=False,
        delete_staged_models=True,
        created_by_harness=True,
        tmp_path=tmp_path,
    )
    assert client.deleted == ["inst-1"]
    assert client.evicted == ["m/Foo"]


def test_eviction_skipped_when_teardown_delete_fails(tmp_path: Path) -> None:
    class _Boom(_FakeClient):
        def delete_instance(self, instance_id: str) -> None:
            self.deleted.append(instance_id)
            raise SkulkApiError("DELETE", f"/instance/{instance_id}", 500, "boom")

    client = _Boom()
    _drive_lifecycle(
        _runner(),
        client,
        retain_instances=False,
        delete_staged_models=True,
        created_by_harness=True,
        tmp_path=tmp_path,
    )

    assert client.deleted == ["inst-1"]
    assert client.evicted == []


def test_eviction_skipped_when_placement_never_appears(tmp_path: Path) -> None:
    client = _FakeClient()
    runner = _runner()
    runner._ensure_model_placed = lambda *_a, **_k: PlacementResult(  # type: ignore[method-assign]
        model_id="m/Foo",
        created_by_harness=True,
        ready=False,
    )
    spec = RunSpec(
        model_set="m",
        test_set="t",
        mode="execute",
        delete_staged_models=True,
    )
    report = RunReport.start("run-1", spec, [])

    placed = runner._run_model_lifecycle(
        client,  # type: ignore[arg-type]
        ModelRef(model_id="m/Foo", source="explicit"),
        spec,
        report,
        HarnessTestSet(name="t", tests=[]),
        ReportWriter(tmp_path),
        {},
    )

    assert placed is False
    assert client.deleted == []
    assert client.evicted == []


# --- default deletion of models the run itself downloaded ------------------


class _StoreClient(_FakeClient):
    """Fake store that reports a model as absent, in flight, or already present."""

    def __init__(
        self,
        *,
        prior_status: str = "not_found",
        request_status: str = "pending",
        destination: str = "store",
        delete_error: Exception | None = None,
        live_placements: list[PlacementResult] | None = None,
    ) -> None:
        super().__init__(live_placements=live_placements)
        self._prior_status = prior_status
        self._request_status = request_status
        self._destination = destination
        self._delete_error = delete_error
        self._requested = False
        self.download_requests: list[str] = []

    def get_store_download_status(self, model_id: str) -> dict[str, object]:
        del model_id
        # Before the request the store reports its prior state; afterwards the
        # transfer this request started (or the model it already had) is done.
        return {"status": "complete" if self._requested else self._prior_status}

    def request_store_download(self, model_id: str) -> dict[str, object]:
        self._requested = True
        self.download_requests.append(model_id)
        return {
            "model_id": model_id,
            "status": self._request_status,
            "destination": self._destination,
        }

    def delete_store_model(
        self, model_id: str, *, timeout_s: float | None = None
    ) -> None:
        del timeout_s
        self.evicted.append(model_id)
        if self._delete_error is not None:
            raise self._delete_error


def _run_downloading_lifecycle(
    client: _StoreClient,
    tmp_path: Path,
    *,
    keep_downloaded_models: bool = False,
    delete_staged_models: bool = False,
    retain_instances: bool = False,
) -> tuple[HarnessRunner, RunReport]:
    """Drive one model lifecycle whose placement first ensures the store download."""

    runner = _runner()

    def _place(
        place_client: _StoreClient, model_id: str, _spec: RunSpec, report: RunReport
    ) -> PlacementResult:
        runner._ensure_store_download(place_client, model_id, report)  # type: ignore[arg-type]
        return PlacementResult(
            model_id=model_id,
            instance_id="inst-1",
            created_by_harness=True,
            ready=True,
        )

    runner._ensure_model_placed = _place  # type: ignore[method-assign,assignment]
    spec = RunSpec(
        model_set="m",
        test_set="t",
        mode="execute",
        ensure_store_downloads=True,
        retain_instances=retain_instances,
        delete_staged_models=delete_staged_models,
        keep_downloaded_models=keep_downloaded_models,
    )
    report = RunReport.start("run-1", spec, [])
    runner._run_model_lifecycle(
        client,  # type: ignore[arg-type]
        ModelRef(model_id="m/Foo", source="explicit"),
        spec,
        report,
        HarnessTestSet(name="t", tests=[]),
        ReportWriter(tmp_path),
        {},
    )
    return runner, report


def test_model_already_in_store_is_never_deleted(tmp_path: Path) -> None:
    # The store answers "complete": the model was there before this run, so an
    # operator may rely on it. Teardown happens; the model stays.
    client = _StoreClient(prior_status="complete", request_status="complete")
    runner, report = _run_downloading_lifecycle(client, tmp_path)
    runner._evict_remaining_harness_downloads(client, report.spec, report)  # type: ignore[arg-type]

    assert client.deleted == ["inst-1"]
    assert client.evicted == []


def test_model_downloading_before_the_run_is_never_deleted(tmp_path: Path) -> None:
    # Someone else's transfer was already under way; the harness only joined it.
    client = _StoreClient(prior_status="downloading", request_status="downloading")
    runner, report = _run_downloading_lifecycle(client, tmp_path)
    runner._evict_remaining_harness_downloads(client, report.spec, report)  # type: ignore[arg-type]

    assert client.deleted == ["inst-1"]
    assert client.evicted == []


def test_model_the_run_downloaded_is_deleted_after_teardown(tmp_path: Path) -> None:
    client = _StoreClient(prior_status="not_found", request_status="pending")
    runner, report = _run_downloading_lifecycle(client, tmp_path)

    assert client.deleted == ["inst-1"]
    assert client.evicted == ["m/Foo"]
    assert [(i.severity, i.model_id) for i in report.issues] == [("info", "m/Foo")]
    # Deleted once: the end-of-run sweep has nothing left to do.
    runner._evict_remaining_harness_downloads(client, report.spec, report)  # type: ignore[arg-type]
    assert client.evicted == ["m/Foo"]


def test_keep_downloaded_models_opts_out(tmp_path: Path) -> None:
    client = _StoreClient(prior_status="not_found", request_status="pending")
    runner, report = _run_downloading_lifecycle(
        client, tmp_path, keep_downloaded_models=True
    )
    runner._evict_remaining_harness_downloads(client, report.spec, report)  # type: ignore[arg-type]

    assert client.deleted == ["inst-1"]
    assert client.evicted == []
    assert report.issues == []


def test_downloaded_model_kept_while_its_instance_is_retained(tmp_path: Path) -> None:
    # Without --delete-created-instances the instance keeps running, so its
    # weights stay, at teardown and at the end-of-run sweep alike.
    live = PlacementResult(model_id="m/Foo", instance_id="inst-1", ready=True)
    client = _StoreClient(request_status="pending", live_placements=[live])
    runner, report = _run_downloading_lifecycle(
        client, tmp_path, retain_instances=True
    )
    runner._evict_remaining_harness_downloads(client, report.spec, report)  # type: ignore[arg-type]

    assert client.deleted == []
    assert client.evicted == []
    assert report.issues == []


def test_failed_deletion_is_a_warning_not_a_crash(tmp_path: Path) -> None:
    client = _StoreClient(
        request_status="pending",
        delete_error=SkulkApiError("DELETE", "/store/models/m/Foo", 500, "busy"),
    )
    runner, report = _run_downloading_lifecycle(client, tmp_path)

    assert client.evicted == ["m/Foo"]
    assert [(i.severity, i.message) for i in report.issues] == [
        ("warning", "Failed to delete harness-downloaded model from store")
    ]
    assert "busy" in str(report.issues[0].evidence["error"])
    # Not retried by the sweep: one warning per model, never a crash.
    runner._evict_remaining_harness_downloads(client, report.spec, report)  # type: ignore[arg-type]
    assert client.evicted == ["m/Foo"]


@pytest.mark.parametrize(
    "probe_failure",
    [httpx.ReadTimeout("timed out"), {"status": "error", "error": "unreachable"}],
)
def test_failed_status_probe_never_claims_the_download(
    tmp_path: Path, probe_failure: Exception | dict[str, object]
) -> None:
    # The pre-request probe fails or is inconclusive, so an operator's
    # in-flight transfer cannot be ruled out: the model is kept, with a warning.
    class _ProbeFailsClient(_StoreClient):
        def get_store_download_status(self, model_id: str) -> dict[str, object]:
            if self._requested:
                return super().get_store_download_status(model_id)
            if isinstance(probe_failure, Exception):
                raise probe_failure
            return probe_failure

    client = _ProbeFailsClient(request_status="pending")
    runner, report = _run_downloading_lifecycle(client, tmp_path)
    runner._evict_remaining_harness_downloads(client, report.spec, report)  # type: ignore[arg-type]

    assert client.deleted == ["inst-1"]
    assert client.evicted == []
    assert runner._harness_downloaded_models == set()
    assert [(i.severity, i.model_id) for i in report.issues] == [
        ("warning", "m/Foo")
    ]
    assert report.issues[0].evidence["status_probe"]


def test_downloaded_model_kept_while_protected_instance_serves_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A forced placement beside an operator-owned instance: teardown deletes
    # only the harness's instance, so the weights stay while the operator's
    # instance serves them, now and at the end-of-run sweep (with a warning).
    monkeypatch.setattr(
        "skulk_test_harness.orchestrator._DOWNLOAD_EVICTION_SETTLE_S", 0.0
    )
    operator = PlacementResult(model_id="m/Foo", instance_id="op-1", ready=True)
    client = _StoreClient(request_status="pending", live_placements=[operator])
    runner = _runner()

    def _place(
        place_client: _StoreClient, model_id: str, _spec: RunSpec, report: RunReport
    ) -> PlacementResult:
        runner._ensure_store_download(place_client, model_id, report)  # type: ignore[arg-type]
        return PlacementResult(
            model_id=model_id,
            instance_id="inst-1",
            created_by_harness=True,
            ready=True,
            protected_instance_ids=["op-1"],
        )

    runner._ensure_model_placed = _place  # type: ignore[method-assign,assignment]
    spec = RunSpec(
        model_set="m",
        test_set="t",
        mode="execute",
        ensure_store_downloads=True,
        reuse_existing_instances=False,
        retain_instances=False,
    )
    report = RunReport.start("run-1", spec, [])
    runner._run_model_lifecycle(
        client,  # type: ignore[arg-type]
        ModelRef(model_id="m/Foo", source="explicit"),
        spec,
        report,
        HarnessTestSet(name="t", tests=[]),
        ReportWriter(tmp_path),
        {},
    )

    assert client.deleted == ["inst-1"]
    assert client.evicted == []
    assert runner._harness_downloaded_models == {"m/Foo"}

    runner._evict_remaining_harness_downloads(client, spec, report)  # type: ignore[arg-type]
    assert client.evicted == []
    assert [(i.severity, i.evidence) for i in report.issues] == [
        ("warning", {"instance_ids": ["op-1"]})
    ]


def test_node_destination_download_is_not_tracked() -> None:
    # Store-less cluster: the download lands on a node, which the store DELETE
    # cannot reach, so the harness does not claim it.
    client = _StoreClient(request_status="downloading", destination="node")
    runner = _runner()
    report = _report()
    runner._ensure_store_download(client, "m/Foo", report)  # type: ignore[arg-type]

    assert runner._harness_downloaded_models == set()


def test_delete_staged_models_still_deletes_preexisting_models(tmp_path: Path) -> None:
    client = _StoreClient(prior_status="complete", request_status="complete")
    _runner_unused, report = _run_downloading_lifecycle(
        client, tmp_path, delete_staged_models=True
    )

    assert client.evicted == ["m/Foo"]
    assert report.issues == []


def test_sweep_deletes_downloaded_model_that_never_placed() -> None:
    # Placement refused even on the deferred retry: no instance ever existed,
    # so the end-of-run sweep frees the weights the run downloaded.
    client = _StoreClient(request_status="pending")
    runner = _runner()
    report = _report()
    runner._ensure_store_download(client, "m/Big", report)  # type: ignore[arg-type]
    runner._evict_remaining_harness_downloads(client, report.spec, report)  # type: ignore[arg-type]

    assert client.evicted == ["m/Big"]
    assert [(i.severity, i.model_id) for i in report.issues] == [("info", "m/Big")]


def test_sweep_keeps_downloaded_model_still_served_after_settle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "skulk_test_harness.orchestrator._DOWNLOAD_EVICTION_SETTLE_S", 0.0
    )
    live = PlacementResult(model_id="m/Foo", instance_id="inst-9", ready=True)
    client = _StoreClient(request_status="pending", live_placements=[live])
    runner = _runner()
    spec = RunSpec(
        model_set="m", test_set="t", mode="execute", retain_instances=False
    )
    report = RunReport.start("run-1", spec, [])
    runner._ensure_store_download(client, "m/Foo", report)  # type: ignore[arg-type]
    runner._evict_remaining_harness_downloads(client, spec, report)  # type: ignore[arg-type]

    assert client.evicted == []
    assert [(i.severity, i.evidence) for i in report.issues] == [
        ("warning", {"instance_ids": ["inst-9"]})
    ]


def test_deferred_attempt_keeps_downloaded_model_for_its_retry(tmp_path: Path) -> None:
    # A retryable not-ready placement is torn down and deferred; deleting the
    # weights now would only force the retry to download them again.
    class _LateInstanceClient(_StoreClient):
        """No instance before placement; a stray one shows up for teardown."""

        def __init__(self) -> None:
            super().__init__(request_status="pending")
            self._lookups = 0

        def find_placements_for_model(self, model_id: str) -> list[PlacementResult]:
            self._lookups += 1
            if self._lookups == 1:
                return []
            return [PlacementResult(model_id=model_id, instance_id="inst-2")]

    client = _LateInstanceClient()
    runner = _runner()

    def _place(
        place_client: _StoreClient, model_id: str, _spec: RunSpec, report: RunReport
    ) -> PlacementResult:
        runner._ensure_store_download(place_client, model_id, report)  # type: ignore[arg-type]
        return PlacementResult(
            model_id=model_id,
            created_by_harness=True,
            ready=False,
            unavailable_reason="never_appeared",
        )

    runner._ensure_model_placed = _place  # type: ignore[method-assign,assignment]
    spec = RunSpec(
        model_set="m",
        test_set="t",
        mode="execute",
        ensure_store_downloads=True,
        retain_instances=False,
    )
    report = RunReport.start("run-1", spec, [])
    placed = runner._run_model_lifecycle(
        client,  # type: ignore[arg-type]
        ModelRef(model_id="m/Foo", source="explicit"),
        spec,
        report,
        HarnessTestSet(name="t", tests=[]),
        ReportWriter(tmp_path),
        {},
    )

    assert placed is False
    assert client.deleted == ["inst-2"]
    assert client.evicted == []
    assert runner._harness_downloaded_models == {"m/Foo"}


def test_resolve_model_set_explicit_list_never_touches_store() -> None:
    """Explicit models: lists must resolve on store-less nodes (issue #47).

    A node without a configured model store answers /store/registry with 503;
    resolution of an explicit list has no reason to make that request at all.
    """

    class _StorelessClient(_FakeClient):
        def get_store_registry(self) -> dict[str, object] | None:
            raise AssertionError("explicit-list resolution must not query the store")

    runner = HarnessRunner(
        config=HarnessConfig(),
        model_sets={
            "explicit-only": ModelSet(
                name="explicit-only",
                models=["org/ModelA", "org/ModelB"],
            )
        },
        test_sets={},
    )

    refs = runner.resolve_model_set("explicit-only", _StorelessClient())  # type: ignore[arg-type]

    assert [ref.model_id for ref in refs] == ["org/ModelA", "org/ModelB"]
    assert all(ref.source == "explicit" for ref in refs)


def test_resolve_model_set_store_selector_still_queries_store() -> None:
    """Store-targeting selectors keep hitting the registry (lazily)."""

    calls: list[str] = []

    class _StoreClient(_FakeClient):
        def get_store_registry(self) -> dict[str, object] | None:
            calls.append("registry")
            return {"entries": [{"model_id": "org/StoreModel"}]}

    runner = HarnessRunner(
        config=HarnessConfig(),
        model_sets={
            "store-set": ModelSet(
                name="store-set",
                selectors=[ModelSelector(source="store")],
            )
        },
        test_sets={},
    )

    refs = runner.resolve_model_set("store-set", _StoreClient())  # type: ignore[arg-type]

    assert calls == ["registry"]
    assert [ref.model_id for ref in refs] == ["org/StoreModel"]


def test_default_test_sets_all_declare_a_description() -> None:
    # The results ledger surfaces each suite's description to explain what it
    # measures. A suite that ships without one shows only its bare name, so
    # keep every default suite described.
    root = Path(__file__).parents[1]
    test_sets = load_test_sets(root / "configs/test_sets.yaml").test_sets
    undescribed = sorted(
        name for name, suite in test_sets.items() if not suite.description.strip()
    )
    assert undescribed == []


def _metric() -> GenerationMetrics:
    return GenerationMetrics(elapsed_s=0.0, word_error_rate=0.125)


def test_report_carries_and_renders_suite_and_test_metadata() -> None:
    # Mirrors the orchestrator: the suite description is stamped on the report,
    # and each result is copied with its test's kind + description at the append
    # point. Assert both survive a JSON round-trip (the ledger reads JSON) and
    # that the suite description renders in the Markdown summary.
    spec = RunSpec(model_set="s", test_set="chat-tests")
    report = RunReport.start("run-meta", spec, [])
    report.test_set_description = "General chat sanity and instruction-following tests."
    result = TestResult(
        model_id="m",
        test_name="concise-factual-answer",
        repetition=1,
        passed=True,
        output_text="Paris",
        metrics=_metric(),
    ).model_copy(update={"kind": "chat", "description": "Answers a factual prompt."})
    report.results.append(result)

    restored = RunReport.model_validate_json(report.model_dump_json())
    assert restored.test_set_description == (
        "General chat sanity and instruction-following tests."
    )
    assert restored.results[0].kind == "chat"
    assert restored.results[0].description == "Answers a factual prompt."
    assert restored.results[0].metrics.word_error_rate == 0.125

    markdown = _markdown(report.finish())
    assert "General chat sanity and instruction-following tests." in markdown
    assert "| WER |" in markdown
    assert "| 0.12 |" in markdown


def test_legacy_report_without_descriptions_validates_with_defaults() -> None:
    # A report produced before these fields existed (or a test/suite that
    # declares no description) must still validate, defaulting to empty prose
    # and kind "chat" rather than failing the read.
    legacy = {
        "run_id": "legacy",
        "started_at": "2026-01-01T00:00:00Z",
        "finished_at": "2026-01-01T00:00:01Z",
        "spec": {"model_set": "s", "test_set": "chat-tests"},
        "results": [
            {
                "model_id": "m",
                "test_name": "t",
                "repetition": 1,
                "passed": True,
                "output_text": "ok",
                "metrics": {"elapsed_s": 0.0},
            }
        ],
    }
    restored = RunReport.model_validate(legacy)
    assert restored.test_set_description == ""
    assert restored.results[0].kind == "chat"
    assert restored.results[0].description == ""


def test_plan_report_stamps_suite_description(monkeypatch) -> None:
    # A plan / dry-run report is written without executing tests; it must still
    # carry the suite description so it is self-describing like an executed one.
    from skulk_test_harness import orchestrator as orch

    runner = HarnessRunner(
        config=HarnessConfig(),
        model_sets={},
        test_sets={
            "described": HarnessTestSet(
                name="described",
                description="What the suite measures.",
                tests=[],
            )
        },
    )
    monkeypatch.setattr(runner, "resolve_model_set", lambda *_a, **_k: [])
    monkeypatch.setattr(orch, "gather_fingerprint", lambda *_a, **_k: (None, []))

    class _PlanClient(_FakeClient):
        def detect_runner_state_drift(self) -> list[Issue]:
            return []

    monkeypatch.setattr(runner, "_client", lambda: _PlanClient())

    report = runner.plan(RunSpec(model_set="any", test_set="described"))
    assert report.test_set_description == "What the suite measures."


# --- concurrency benchmark ------------------------------------------------


def test_percentile_interpolates_and_handles_empty() -> None:
    assert _percentile([], 50) is None
    assert _percentile([42.0], 90) == 42.0
    assert _percentile([0.0, 10.0], 50) == pytest.approx(5.0)
    assert _percentile([1.0, 2.0, 3.0, 4.0], 90) == pytest.approx(3.7)


def _concurrent_execution(
    *,
    text: str = "x" * 600,
    generation_tps: float | None = 50.0,
    generation_tokens: int | None = 100,
    ttft_s: float | None = 0.2,
    serving_batches: bool | None = None,
    in_flight_at_admission: int | None = None,
) -> ChatExecution:
    """Build a fixed streamed-chat result for concurrent-benchmark fakes."""

    return ChatExecution(
        text=text,
        reasoning_text="",
        tool_calls=[],
        metrics=GenerationMetrics(
            elapsed_s=2.0,
            ttft_s=ttft_s,
            skulk_generation_tps=generation_tps,
            skulk_generation_tokens=generation_tokens,
            approx_output_tokens=generation_tokens,
            serving_batches=serving_batches,
            in_flight_at_admission=in_flight_at_admission,
        ),
        command_id=None,
        raw_events=[],
    )


def _patch_concurrent_stream(
    monkeypatch: pytest.MonkeyPatch,
    runner: HarnessRunner,
    respond: Callable[[], ChatExecution],
) -> None:
    """Replace the concurrent driver's per-request seam with a fake responder.

    The fake stands in for ``stream_chat_async``; ``respond`` may raise to
    simulate a failed request. A tiny real await keeps the per-request
    timestamp span (the aggregate-throughput denominator) reliably positive.
    """

    async def fake_stream_chat(
        _async_client: object, **_kwargs: object
    ) -> ChatExecution:
        await asyncio.sleep(0.005)
        return respond()

    monkeypatch.setattr(runner, "_concurrent_stream_chat", fake_stream_chat)


def _concurrent_test(concurrency: int, per_worker: int) -> PromptTest:
    return PromptTest(
        name=f"concurrent-{concurrency}",
        kind="concurrent",
        prompt="Write a long paragraph about distributed inference batching.",
        max_tokens=128,
        concurrency=concurrency,
        concurrent_requests_per_worker=per_worker,
        success=SuccessCriteria(min_chars=100),
    )


def test_concurrent_test_aggregates_throughput_and_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _runner()
    _patch_concurrent_stream(monkeypatch, runner, _concurrent_execution)
    # The driver client is only read for its base_url; requests go through the
    # patched async seam above, so no network call is made.
    driver = SkulkClient("http://api")

    result = runner._run_concurrent_test(
        driver, model_id="m", test=_concurrent_test(4, 2), repetition=1
    )

    assert result.passed is True
    metrics = result.metrics
    assert metrics.concurrency == 4
    assert metrics.concurrent_total_requests == 8
    assert metrics.concurrent_succeeded == 8
    assert metrics.concurrent_failed == 0
    # 8 requests * 100 tokens each over a positive wall span -> positive rate.
    assert metrics.aggregate_generation_tps is not None
    assert metrics.aggregate_generation_tps > 0
    assert metrics.skulk_generation_tps == metrics.aggregate_generation_tps
    assert metrics.per_request_generation_tps_mean == pytest.approx(50.0)
    assert metrics.ttft_p90_s == pytest.approx(0.2)


def test_concurrent_test_fails_when_runner_reports_sequential_serving(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _runner()
    _patch_concurrent_stream(
        monkeypatch,
        runner,
        lambda: _concurrent_execution(
            serving_batches=False,
            in_flight_at_admission=1,
        ),
    )
    test = _concurrent_test(4, 1).model_copy(update={"require_batched_serving": True})

    result = runner._run_concurrent_test(
        SkulkClient("http://api"),
        model_id="m",
        test=test,
        repetition=1,
    )

    assert result.passed is False
    assert result.metrics.concurrent_batched_requests == 0
    assert result.metrics.max_in_flight_at_admission == 1
    assert any("sequential generation" in issue.message for issue in result.issues)
    assert any("never overlapped" in issue.message for issue in result.issues)


def test_concurrent_test_accepts_runner_proven_batching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _runner()
    _patch_concurrent_stream(
        monkeypatch,
        runner,
        lambda: _concurrent_execution(
            serving_batches=True,
            in_flight_at_admission=4,
        ),
    )
    test = _concurrent_test(4, 1).model_copy(update={"require_batched_serving": True})

    result = runner._run_concurrent_test(
        SkulkClient("http://api"),
        model_id="m",
        test=test,
        repetition=1,
    )

    assert result.passed is True
    assert result.metrics.serving_batches is True
    assert result.metrics.concurrent_batching_reported == 4
    assert result.metrics.concurrent_batched_requests == 4
    assert result.metrics.max_in_flight_at_admission == 4


def test_concurrent_test_fails_flat_throughput_against_prior_baseline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _runner()
    _patch_concurrent_stream(
        monkeypatch,
        runner,
        lambda: _concurrent_execution(
            serving_batches=True,
            in_flight_at_admission=4,
        ),
    )
    report = RunReport.start(
        "run",
        RunSpec(model_set="models", test_set="concurrency"),
        [],
    )
    report.results.append(
        TestResult(
            model_id="m",
            test_name="concurrent-1",
            kind="concurrent",
            repetition=1,
            passed=True,
            output_text="baseline",
            metrics=GenerationMetrics(
                elapsed_s=1,
                aggregate_generation_tps=1_000_000,
            ),
        )
    )
    test = _concurrent_test(4, 1).model_copy(
        update={
            "require_batched_serving": True,
            "throughput_baseline_test": "concurrent-1",
            "min_aggregate_tps_multiplier": 1.2,
        }
    )

    result = runner._run_concurrent_test(
        SkulkClient("http://api"),
        model_id="m",
        test=test,
        repetition=1,
        report=report,
    )

    assert result.passed is False
    assert result.metrics.aggregate_tps_multiplier_vs_baseline is not None
    assert result.metrics.aggregate_tps_multiplier_vs_baseline < 1.2
    assert any("did not scale" in issue.message for issue in result.issues)


def test_concurrent_test_fails_when_a_request_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _runner()

    def raise_api_error() -> ChatExecution:
        # Every request raises, so the whole test must fail loudly.
        raise SkulkApiError("POST", "/v1/chat/completions", 503, "busy")

    _patch_concurrent_stream(monkeypatch, runner, raise_api_error)
    driver = SkulkClient("http://api")

    result = runner._run_concurrent_test(
        driver, model_id="m", test=_concurrent_test(3, 1), repetition=1
    )

    assert result.passed is False
    assert result.metrics.concurrent_failed == 3
    assert result.metrics.concurrent_succeeded == 0
    assert any(
        issue.severity == "error" and "Concurrent request failed" in issue.message
        for issue in result.issues
    )


def test_concurrent_test_records_unexpected_worker_error_without_aborting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _runner()

    def raise_unexpected() -> ChatExecution:
        # An unexpected (non-API) exception must be recorded as a failed
        # request, not propagate out and abort the whole benchmark run.
        raise ValueError("unexpected worker fault")

    _patch_concurrent_stream(monkeypatch, runner, raise_unexpected)
    driver = SkulkClient("http://api")

    result = runner._run_concurrent_test(
        driver, model_id="m", test=_concurrent_test(2, 1), repetition=1
    )

    assert result.passed is False
    assert result.metrics.concurrent_failed == 2
    assert result.metrics.concurrent_succeeded == 0
    assert any(
        "worker error" in str((i.evidence or {}).get("error", ""))
        for i in result.issues
    )


def test_concurrent_test_counts_tokens_from_scoring_failed_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A request that completed generation but failed scoring already widened the
    # wall-span denominator with its elapsed time, so its tokens must stay in
    # the aggregate numerator (issue #70: min_chars failures that generated
    # hundreds of chars each used to count as pure dead time). Scoring pass/fail
    # is a separate axis and must still fail the test.
    runner = _runner()
    responses = iter(
        [
            # 5 chars < min_chars=100 -> scoring failure, but 80 real tokens.
            _concurrent_execution(text="short", generation_tokens=80),
            _concurrent_execution(),
        ]
    )
    _patch_concurrent_stream(monkeypatch, runner, lambda: next(responses))
    driver = SkulkClient("http://api")

    result = runner._run_concurrent_test(
        driver, model_id="m", test=_concurrent_test(2, 1), repetition=1
    )

    assert result.passed is False
    metrics = result.metrics
    assert metrics.concurrent_succeeded == 1
    assert metrics.concurrent_failed == 1
    # Both requests' tokens count toward the aggregate: 80 + 100.
    assert metrics.skulk_generation_tokens == 180
    assert metrics.aggregate_generation_tps is not None
    assert metrics.aggregate_generation_tps > 0
    # TTFT is a load observation for every returned request; the per-request
    # decode distribution keeps its documented successful-requests definition.
    assert metrics.ttft_p50_s == pytest.approx(0.2)
    assert metrics.per_request_generation_tps_mean == pytest.approx(50.0)


def test_concurrent_test_rejects_tool_mocks_loudly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _runner()
    # Should never dispatch a request; the guard returns before any client use.
    monkeypatch.setattr(
        runner,
        "_concurrent_async_client",
        lambda *_args, **_kwargs: pytest.fail(
            "tool_mocks concurrent test must not dispatch"
        ),
    )
    test = _concurrent_test(4, 2)
    test = test.model_copy(update={"tool_mocks": [ToolMock(name="t", content="x")]})
    driver = SkulkClient("http://api")

    result = runner._run_concurrent_test(driver, model_id="m", test=test, repetition=1)

    assert result.passed is False
    assert any("does not support tool_mocks" in i.message for i in result.issues)


def test_concurrent_test_counts_dropped_worker_slots_as_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = _runner()

    def raise_unexpected() -> ChatExecution:
        # An unexpected fault on the first request aborts the worker, so the
        # remaining two planned requests are never issued. They must still be
        # counted as failures so total == succeeded + failed.
        raise ValueError("boom")

    _patch_concurrent_stream(monkeypatch, runner, raise_unexpected)
    driver = SkulkClient("http://api")

    # One worker, three planned requests; the worker aborts on the first.
    result = runner._run_concurrent_test(
        driver, model_id="m", test=_concurrent_test(1, 3), repetition=1
    )

    assert result.metrics.concurrent_total_requests == 3
    assert result.metrics.concurrent_succeeded == 0
    assert result.metrics.concurrent_failed == 3
    assert result.passed is False
    assert any(
        "not issued" in i.message
        or "worker error" in str((i.evidence or {}).get("error", ""))
        for i in result.issues
    )


# --- model-scoped readiness wait: follow re-placement, prefer ready, fail fast,
# --- and record transitions (Codex's disk-full re-placement diagnosis) --------


def _placement(
    instance_id: str,
    *,
    ready: bool = False,
    terminal_failure: bool = False,
    node_ids: list[str] | None = None,
) -> PlacementResult:
    return PlacementResult(
        model_id="m",
        instance_id=instance_id,
        ready=ready,
        terminal_failure=terminal_failure,
        node_ids=node_ids or [],
    )


class _ScriptedPlacementClient(_FakeClient):
    """Returns a scripted placement snapshot per poll (index clamps at the last)."""

    def __init__(self, snapshots: list[list[PlacementResult]]) -> None:
        super().__init__()
        self._snapshots = snapshots
        self.calls = 0

    def find_placements_for_model(self, model_id: str) -> list[PlacementResult]:
        index = min(self.calls, len(self._snapshots) - 1)
        self.calls += 1
        return [p for p in self._snapshots[index] if p.model_id == model_id]


def _fast_runner() -> HarnessRunner:
    # Tiny timeouts so the readiness loop runs in milliseconds; the failure-mode
    # assertions below prove fail-fast without measuring wall-clock.
    return HarnessRunner(
        config=HarnessConfig(
            placement_ready_timeout_s=0.2,
            placement_appearance_timeout_s=0.05,
            poll_interval_s=0.01,
        ),
        model_sets={},
        test_sets={},
    )


def _wait(client: _ScriptedPlacementClient, **kwargs: object) -> PlacementResult:
    spec = RunSpec(model_set="m", test_set="t", mode="execute")
    return _fast_runner()._wait_for_model_ready(
        client,  # type: ignore[arg-type]
        "m",
        spec,
        _report(),
        created_by_harness=bool(kwargs.get("created_by_harness", True)),
        reused=bool(kwargs.get("reused", False)),
    )


def test_wait_for_model_ready_follows_replacement_and_prefers_ready() -> None:
    # The first instance never readies; the cluster re-places under a NEW id that
    # comes up ready. The wait must follow the replacement, not pin the old id.
    client = _ScriptedPlacementClient(
        [[_placement("old")], [_placement("old"), _placement("new", ready=True)]]
    )
    result = _wait(client)
    assert result.ready is True
    assert result.instance_id == "new"
    assert result.created_by_harness is True
    assert result.readiness_transitions  # history recorded for diagnosability


def test_wait_for_model_ready_returns_immediately_when_ready() -> None:
    client = _ScriptedPlacementClient([[_placement("r", ready=True)]])
    result = _wait(client, reused=True)
    assert result.ready is True
    assert result.reused_existing is True
    assert client.calls == 1  # no polling loop


def test_wait_for_model_ready_ignores_ready_incidental_duplicate() -> None:
    incidental = _placement(
        "incidental",
        ready=True,
        node_ids=["incidental-node"],
    )
    eligible_loading = _placement("eligible", node_ids=["eligible-node"])
    eligible_ready = _placement(
        "eligible",
        ready=True,
        node_ids=["eligible-node"],
    )
    client = _ScriptedPlacementClient(
        [
            [incidental, eligible_loading],
            [incidental, eligible_ready],
        ]
    )
    spec = RunSpec(
        model_set="m",
        test_set="t",
        mode="execute",
        placement=PlacementPolicy(
            eligible_nodes=["eligible-node"],
            excluded_nodes=["incidental-node"],
        ),
    )

    result = _fast_runner()._wait_for_model_ready(
        client,  # type: ignore[arg-type]
        "m",
        spec,
        _report(),
        created_by_harness=False,
        reused=True,
    )

    assert result.ready is True
    assert result.instance_id == "eligible"
    assert result.node_ids == ["eligible-node"]


def test_wait_for_model_ready_fails_fast_on_disappearance() -> None:
    # Seen once, then gone forever with no replacement: give up (retryable), do
    # NOT poll the vanished instance to the readiness timeout.
    client = _ScriptedPlacementClient([[_placement("gone")], []])
    result = _wait(client)
    assert result.ready is False
    assert result.unavailable_reason == "disappeared_without_replacement"
    assert result.instance_id is None  # -> retryable give-up (defer)


def test_wait_for_model_ready_never_appeared_is_retryable() -> None:
    client = _ScriptedPlacementClient([[]])
    result = _wait(client)
    assert result.ready is False
    assert result.unavailable_reason == "never_appeared"
    assert result.instance_id is None


def test_wait_for_model_ready_load_failure_is_non_retryable() -> None:
    client = _ScriptedPlacementClient([[_placement("boom", terminal_failure=True)]])
    result = _wait(client)
    assert result.ready is False
    assert result.unavailable_reason == "load_failed"
    assert result.instance_id == "boom"  # kept -> hard failure, not a defer
    assert result.terminal_failure is True


def test_wait_for_model_ready_timeout_when_loading_forever() -> None:
    client = _ScriptedPlacementClient([[_placement("slow")]])
    result = _wait(client)
    assert result.ready is False
    assert result.unavailable_reason == "ready_timeout"
    assert result.instance_id == "slow"


def test_wait_for_model_ready_clock_starts_at_appearance_not_request() -> None:
    # A placement that surfaces LATE (after several empty polls) must still get
    # its full runner-readiness allowance: the appearance window must not eat
    # into placement_ready_timeout_s. With the readiness clock counted from
    # request time this would false-fail as never_appeared / ready_timeout with
    # no instance; counted from appearance it is a real ready_timeout on the
    # instance that appeared.
    empties: list[list[PlacementResult]] = [[] for _ in range(5)]
    client = _ScriptedPlacementClient([*empties, [_placement("late")]])
    runner = HarnessRunner(
        config=HarnessConfig(
            # appearance window comfortably longer than the empty-poll stretch,
            # readiness allowance short so the loading instance times out fast.
            placement_appearance_timeout_s=1.0,
            placement_ready_timeout_s=0.05,
            poll_interval_s=0.005,
        ),
        model_sets={},
        test_sets={},
    )
    spec = RunSpec(model_set="m", test_set="t", mode="execute")
    result = runner._wait_for_model_ready(
        client,  # type: ignore[arg-type]
        "m",
        spec,
        _report(),
        created_by_harness=True,
        reused=False,
    )
    assert result.unavailable_reason == "ready_timeout"
    assert result.instance_id == "late"  # clock started when it appeared


def test_wait_for_model_ready_resets_deadline_for_replacement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Injected clock so the timing is deterministic. Instance A loads, disappears,
    # then a replacement B loads and only becomes ready AFTER A's original
    # readiness deadline would have expired. With the deadline re-anchored to B,
    # B is returned ready; with a single request-time deadline, B would falsely
    # time out on A's stale allowance.
    from skulk_test_harness import orchestrator as orch

    clock = {"t": 0.0}
    monkeypatch.setattr(orch.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(
        orch.time, "sleep", lambda seconds: clock.__setitem__("t", clock["t"] + seconds)
    )

    a = _placement("A")
    b_loading = _placement("B")
    b_ready = _placement("B", ready=True)
    client = _ScriptedPlacementClient(
        [[a], [a], [], [b_loading], [b_loading], [b_ready]]
    )
    runner = HarnessRunner(
        config=HarnessConfig(
            placement_ready_timeout_s=1.0,
            placement_appearance_timeout_s=100.0,  # long grace: no disappearance failfast
            poll_interval_s=0.5,
        ),
        model_sets={},
        test_sets={},
    )
    spec = RunSpec(model_set="m", test_set="t", mode="execute")
    result = runner._wait_for_model_ready(
        client,  # type: ignore[arg-type]
        "m",
        spec,
        _report(),
        created_by_harness=True,
        reused=False,
    )
    assert result.ready is True
    assert result.instance_id == "B"


def test_wait_for_model_ready_bounds_total_wait_under_placement_churn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Issue #71: every poll surfaces a NEW replacement instance, so per-lineage
    # re-anchoring alone grants a fresh allowance forever (observed live as ~80
    # minutes of silent waiting under an OOM-race re-place loop). The total
    # ceiling must end the wait loudly, naming the churn.
    from skulk_test_harness import orchestrator as orch

    clock = {"t": 0.0}
    monkeypatch.setattr(orch.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(
        orch.time, "sleep", lambda seconds: clock.__setitem__("t", clock["t"] + seconds)
    )

    client = _ScriptedPlacementClient(
        [[_placement(f"generation-{index}")] for index in range(64)]
    )
    runner = HarnessRunner(
        config=HarnessConfig(
            placement_ready_timeout_s=1.0,
            placement_appearance_timeout_s=100.0,
            placement_ready_total_timeout_s=2.0,
            poll_interval_s=0.5,
        ),
        model_sets={},
        test_sets={},
    )
    spec = RunSpec(model_set="m", test_set="t", mode="execute")
    result = runner._wait_for_model_ready(
        client,  # type: ignore[arg-type]
        "m",
        spec,
        _report(),
        created_by_harness=True,
        reused=False,
    )
    assert result.ready is False
    assert result.unavailable_reason == "churn"
    assert result.instance_id is not None  # hard failure, not a silent defer
    # The transitions carry the churn evidence: every observed placement plus a
    # final entry naming the ceiling and re-anchor count.
    assert any("churn_ceiling_s" in entry for entry in result.readiness_transitions)
    ceiling_entry = next(
        entry for entry in result.readiness_transitions if "churn_ceiling_s" in entry
    )
    assert ceiling_entry["churn_ceiling_s"] == 2.0
    assert isinstance(ceiling_entry["re_anchor_count"], int)
    assert ceiling_entry["re_anchor_count"] >= 2


def test_wait_for_model_ready_default_churn_ceiling_derivation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # With placement_ready_total_timeout_s unset, the ceiling derives as
    # 2 * placement_ready_timeout_s + placement_appearance_timeout_s -- one full
    # allowance for the original placement, one for a single replacement, and
    # one appearance window for the gap -- so the #65 single-replacement fix is
    # preserved by construction while sustained churn still terminates.
    from skulk_test_harness import orchestrator as orch

    clock = {"t": 0.0}
    monkeypatch.setattr(orch.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(
        orch.time, "sleep", lambda seconds: clock.__setitem__("t", clock["t"] + seconds)
    )

    client = _ScriptedPlacementClient(
        [[_placement(f"generation-{index}")] for index in range(64)]
    )
    runner = HarnessRunner(
        config=HarnessConfig(
            placement_ready_timeout_s=1.0,
            placement_appearance_timeout_s=0.5,
            poll_interval_s=0.5,
        ),
        model_sets={},
        test_sets={},
    )
    spec = RunSpec(model_set="m", test_set="t", mode="execute")
    result = runner._wait_for_model_ready(
        client,  # type: ignore[arg-type]
        "m",
        spec,
        _report(),
        created_by_harness=True,
        reused=False,
    )
    assert result.unavailable_reason == "churn"
    # Ceiling = 2 * 1.0 + 0.5 = 2.5 from the first appearance at t = 0.
    assert clock["t"] == pytest.approx(2.5)


def test_wait_for_model_ready_ignores_preexisting_instance_on_forced_placement() -> (
    None
):
    # A forced placement (reuse=False) must never adopt a pre-existing user-owned
    # instance that is already ready: it would run the "fresh" test against it and
    # then tear it down. The wait must select the harness's own placement.
    pre = _placement("preexisting", ready=True)
    client = _ScriptedPlacementClient(
        [[pre, _placement("mine")], [pre, _placement("mine", ready=True)]]
    )
    spec = RunSpec(model_set="m", test_set="t", mode="execute")
    result = _fast_runner()._wait_for_model_ready(
        client,  # type: ignore[arg-type]
        "m",
        spec,
        _report(),
        created_by_harness=True,
        reused=False,
        ignore_instance_ids=frozenset({"preexisting"}),
    )
    assert result.ready is True
    assert result.instance_id == "mine"
    # The protected boundary rides on the placement so teardown honors it too.
    assert result.protected_instance_ids == ["preexisting"]


def test_teardown_never_deletes_protected_preexisting_instance() -> None:
    # The whole point of the ignore-set: teardown's sweep must skip an
    # operator-owned instance even though it still serves the model.
    client = _FakeClient(
        live_placements=[_placement("mine"), _placement("preexisting")]
    )
    torn = _runner()._teardown_harness_instances(
        client,  # type: ignore[arg-type]
        "m",
        "mine",
        _report(),
        protected_instance_ids=frozenset({"preexisting"}),
    )
    assert "mine" in client.deleted
    assert "preexisting" not in client.deleted
    assert torn is True


def test_lifecycle_interrupt_sweeps_new_instance_and_preserves_preexisting(
    tmp_path: Path,
) -> None:
    """Ctrl-C during readiness must not orphan the placement it just created."""

    preexisting = PlacementResult(
        model_id="m/Foo",
        instance_id="preexisting",
        ready=True,
    )
    created = PlacementResult(
        model_id="m/Foo",
        instance_id="created-during-wait",
        ready=False,
    )
    client = _FakeClient(live_placements=[preexisting])
    runner = _runner()

    def interrupted_placement(*_args: object, **_kwargs: object) -> None:
        client._live.append(created)
        raise KeyboardInterrupt

    runner._ensure_model_placed = interrupted_placement  # type: ignore[method-assign]
    spec = RunSpec(
        model_set="m",
        test_set="t",
        mode="execute",
        retain_instances=False,
    )

    with pytest.raises(KeyboardInterrupt):
        runner._run_model_lifecycle(
            client,  # type: ignore[arg-type]
            ModelRef(model_id="m/Foo", source="explicit"),
            spec,
            RunReport.start("run-1", spec, []),
            HarnessTestSet(name="t", tests=[]),
            ReportWriter(tmp_path),
            {},
        )

    assert "created-during-wait" in client.deleted
    assert "preexisting" not in client.deleted


def test_wait_for_model_ready_never_adopts_ignored_ready_instance() -> None:
    # If the ONLY ready instance is the ignored pre-existing one and the harness's
    # own placement never appears, do not adopt it -- report a give-up instead.
    pre = _placement("preexisting", ready=True)
    client = _ScriptedPlacementClient([[pre]])
    spec = RunSpec(model_set="m", test_set="t", mode="execute")
    result = _fast_runner()._wait_for_model_ready(
        client,  # type: ignore[arg-type]
        "m",
        spec,
        _report(),
        created_by_harness=True,
        reused=False,
        ignore_instance_ids=frozenset({"preexisting"}),
    )
    assert result.ready is False
    assert result.instance_id != "preexisting"
    assert result.unavailable_reason == "never_appeared"


def test_not_ready_message_names_each_cause() -> None:
    from skulk_test_harness.orchestrator import _not_ready_message

    def msg(reason: str, *, terminal: bool = False) -> str:
        return _not_ready_message(
            PlacementResult(
                model_id="m",
                instance_id=None,
                ready=False,
                terminal_failure=terminal,
                unavailable_reason=reason,
            )
        )

    assert "never appeared" in msg("never_appeared").lower()
    assert "not re-placed" in msg("disappeared_without_replacement").lower()
    assert "failed while loading" in msg("load_failed").lower()
    assert "readiness timeout" in msg("ready_timeout").lower()
    assert "churn" in msg("churn").lower()


def test_catalog_entry_model_id_prefers_card_id_over_source_repository() -> None:
    """An alias card resolves to its card ID, not the repository it downloads from.

    ``GET /models`` reports ``hugging_face_id`` as the card's artifact repository.
    For audio.cpp speech cards that repository (``audio-cpp/audio.cpp-gguf``) is
    not a model ID, and placing it answers 404.
    """
    from skulk_test_harness.orchestrator import _model_id_from_catalog_entry

    entry: dict[str, object] = {
        "id": "audio-cpp/Kokoro-82M-GGUF",
        "hugging_face_id": "audio-cpp/audio.cpp-gguf",
    }
    assert _model_id_from_catalog_entry(entry) == "audio-cpp/Kokoro-82M-GGUF"
    assert (
        _model_id_from_catalog_entry({"model_id": "a/b", "id": "c/d"}) == "a/b"
    )
    assert _model_id_from_catalog_entry({"hugging_face_id": "e/f"}) == "e/f"
