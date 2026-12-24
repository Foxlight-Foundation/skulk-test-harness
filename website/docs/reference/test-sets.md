---
title: Test Sets
---

Test sets live in a YAML file with one top-level key: `test_sets`.

## File Shape

```yaml
test_sets:
  chat-tests:
    name: chat-tests
    description: General chat sanity and instruction-following tests.
    tests:
      - name: concise-factual-answer
        kind: chat
        prompt: What is the capital of France?
        max_tokens: 64
        temperature: 0
        success:
          min_chars: 5
          required_substrings:
            - Paris
```

Each map key must match the test set's `name`.

## Test Kinds

| Kind | Purpose |
| --- | --- |
| `chat` | General chat completion behavior |
| `code` | Code generation with code-shaped checks |
| `artifact` | Artifact-style generation checks |
| `tool` | OpenAI-style tool call behavior |
| `cancel` | Streaming cancellation and follow-up health |
| `concurrent` | Aggregate decode throughput and correctness under many simultaneous requests; reports aggregate tokens per second and per-request decode-rate distribution. Streaming cells also report time-to-first-token under load. Single-turn: it forwards `tools` for tool-call emission under load but does not run the tool-result round trip (`tool_mocks` is rejected; use `kind: tool` for that) |
| `error` | Expected API error behavior |
| `embedding` | Embeddings endpoint behavior |
| `audio_speech` | Text-to-speech endpoint behavior; generated audio is saved as an artifact |
| `audio_speech_streaming` | Stable card-qualified text-to-speech streaming behavior; generated audio and timing sidecar are saved as artifacts |
| `audio_speech_pressure` | Concurrent streaming TTS across discovered API owners, with deterministic local/remote routing, DATA diagnostics, optional chat workers, and one audio/timing artifact per speech request |
| `audio_voices` | Static voice-catalog behavior for a mounted TTS model |
| `audio_transcription` | Speech-to-text endpoint behavior with an audio fixture |
| `audio_translation` | Speech-to-English translation behavior with a fixed uploaded audio fixture; it does not exercise or imply multilingual TTS support |
| `audio_transcription_streaming` | Uploaded-audio SSE transcript deltas, terminal lifecycle, early-close cancellation, and saved input/timeline artifacts |
| `realtime_transcription` | Semantic TTS-to-realtime-STT WebSocket roundtrip, disconnect recovery, local/remote ownership, and provider diagnostics |
| `realtime_conversation` | Persistent server-VAD voice loop with automatic commits, multiple turns, assistant text/audio, optional barge-in, local/remote ownership, and saved event evidence |
| `fabric_speech_chain` | Explicit Fabric STT-to-chat-to-TTS composition with transcript, assistant text, response audio, cancellation, local/remote ownership, and provider diagnostics |
| `speech_roundtrip` | TTS output saved as an artifact and piped into a mounted STT model, with optional semantic fidelity scoring |
| `speech_translation_roundtrip` | TTS output saved and translated to English by a mounted translation model |
| `speech_reference_roundtrip` | A donor TTS clip conditions a multipart TTS request; both clips are saved, with optional STT/WER scoring of the conditioned output |
| `vision_data_plane` | Send the same image through colocated and remote API owners, require equivalent output, prove local/remote vision-media routing, reject transport anomalies, and save sanitized diagnostics |
| `image_generation` | Text-to-image through `/v1/images/generations`; every image must be a PNG of exactly `image_size` and is saved as an artifact |
| `image_edit` | Image-to-image through the multipart `/v1/images/edits` with one `images` fixture; every result must be a valid PNG and is saved as an artifact |

## Prompt Test Fields

| Field | Meaning |
| --- | --- |
| `name` | Test name used in reports |
| `kind` | One of the supported test kinds |
| `description` | Optional human explanation |
| `system` | Optional system message |
| `prompt` | Main user prompt |
| `max_tokens` | Output token budget for chat and TTS; for realtime conversation and Fabric-chain tests, bounds the automatic chat response before TTS |
| `omit_max_tokens` | Send no output limit, so Skulk's own default applies, as in the built-in chat. `max_tokens` is ignored. `chat`, `code`, `artifact` and `tool` tests only |
| `conversation` | Further user messages, sent one at a time after `prompt` with the whole conversation so far. Finish reason, first-text, pause and repetition checks apply to every reply; other checks apply to the last |
| `temperature` | Sampling temperature for chat and TTS requests |
| `top_p` | Optional nucleus sampling value for chat and TTS requests |
| `enable_thinking` | Optional reasoning toggle; also controls automatic chat reasoning in realtime conversation and Fabric-chain tests |
| `reasoning_effort` | Optional reasoning effort value |
| `prompt_repetitions` | Repeat prompt text before sending |
| `images` | OpenAI-style image input parts |
| `tools` | OpenAI-style tool schemas |
| `tool_choice` | Tool choice policy |
| `parallel_tool_calls` | Whether parallel tool calls are allowed |
| `tool_mocks` | Static tool results |
| `cancel_after_chunks` | Stream chunks before cancellation |
| `concurrency` | Simultaneous in-flight requests for `kind: concurrent` (asyncio workers on one event loop, sharing a client that opens a fresh connection per request) |
| `concurrent_requests_per_worker` | Sequential requests each concurrent worker issues; total load is `concurrency * concurrent_requests_per_worker` |
| `require_batched_serving` | For `kind: concurrent`, use the non-streaming benchmark endpoint and require every successful response to carry runner-ground-truth `serving_batches: true`; widths above one must also prove that at least two requests overlapped at runner admission. TTFT is unavailable for these cells because ordinary chat streams intentionally do not expose live admission state |
| `throughput_baseline_test` | Name of an earlier concurrent test in the same set whose same-model, same-repetition aggregate throughput is the baseline |
| `min_aggregate_tps_multiplier` | Minimum aggregate-throughput multiplier over `throughput_baseline_test`; configured together with the baseline name to reject flat serialized throughput |
| `followup_prompt` | Health check after cancel or expected error |
| `expected_error_statuses` | Acceptable statuses for `kind: error` |
| `expected_error_substrings` | Required text in an expected error |
| `embedding_input` | Embedding request input |
| `expected_embedding_dimensions` | Required vector dimensionality |
| `min_embedding_norm` | Minimum L2 norm for embedding vectors |
| `image_size` | Requested `size` for image tests, such as `512x512`; generated images must match it exactly |
| `image_count` | Images requested per image test (`n`, 1 to 4) |
| `image_advanced_params` | Optional image `advanced_params`, such as `seed`, `num_inference_steps` and `guidance` |
| `audio_response_format` | TTS audio response format, such as `wav` |
| `speech_voice` | Optional voice name for TTS |
| `speech_lang_code` | Optional model-language value sent as `lang_code` for TTS |
| `speech_speed` | Optional speech speed multiplier for TTS |
| `speech_seed` | Optional unsigned 32-bit TTS sampling seed; defaults to `42` to mirror the shipped dashboard, while `null` omits the API field and exercises advancing RNG |
| `reference_model_id` | Donor TTS model for `kind: speech_reference_roundtrip` |
| `reference_text` | Transcript spoken in the generated reference clip; defaults to `prompt` |
| `expected_voice_ids` | Voice identifiers required for `kind: audio_voices` |
| `require_exact_voice_ids` | Reject voice identifiers not listed in `expected_voice_ids` |
| `expected_voice_kind` | Require every listed voice to be `builtin` or `reference` |
| `expected_voice_language` | Require every listed voice to advertise this preferred language tag |
| `speech_streaming_interval` | Optional `streaming_interval` hint for `kind: audio_speech_streaming` |
| `speech_concurrency` | Concurrent workers for `kind: audio_speech_pressure` |
| `speech_requests_per_worker` | Sequential requests issued by each pressure worker |
| `speech_owner_count` | Distinct reachable API owners selected from cluster diagnostics |
| `speech_owner_topology` | `any` or `local_remote`; the latter selects one owner on the TTS serving node and the rest away from it |
| `speech_assert_data_plane_diagnostics` | Require an idle pre-test baseline, lifecycle/egress counters that cover successful requests, zero live gauges after the workload, and no new anomalies (including idle stream reclamation); saves a sanitized diagnostics sidecar |
| `speech_chat_model_id` | Optional secondary text model mounted for mixed chat-plus-TTS pressure |
| `speech_chat_concurrency` | Concurrent streaming chat workers run beside speech pressure |
| `speech_chat_prompt` | Prompt sent by mixed-pressure chat workers |
| `speech_slow_workers` | Leading pressure workers that intentionally delay stream reads |
| `speech_slow_reader_delay_s` | Delay after each received chunk for slow pressure workers |
| `input_audio_path` | Optional deterministic local fixture path for batch, streaming, realtime, conversational realtime, or Fabric speech-chain tests; realtime WAV input is normalized to mono 24 kHz PCM16 |
| `input_audio_mime_type` | Optional MIME type for transcription fixture upload; inferred from the fixture extension when omitted |
| `transcription_model_id` | Optional STT model used by `kind: speech_roundtrip` |
| `speech_synthesis_model_id` | Optional TTS fixture model used when realtime or uploaded-audio streaming transcription does not provide `input_audio_path`; generated WAV fixtures are normalized to mono 24 kHz PCM16 |
| `realtime_response_model_id` | Mounted chat participant required by conversational realtime and Fabric-chain tests |
| `realtime_response_tts_model_id` | Mounted response TTS participant required by conversational realtime and Fabric-chain tests |
| `transcription_response_format` | STT response format, such as `json` or `text` |
| `transcription_language` | Optional STT language hint |
| `transcription_cancel_after_deltas` | Close a secondary uploaded-audio stream after this many transcript deltas; zero disables the probe |
| `realtime_frame_duration_ms` | PCM16 append-frame duration; defaults to the dashboard's 100 ms |
| `realtime_pace_audio` | Send frames at media cadence instead of bursting them |
| `realtime_cancel_after_frames` | Run a disconnect probe after this many uncommitted frames |
| `realtime_assert_provider_diagnostics` | Require lifecycle/media counters and drained realtime provider gauges |
| `realtime_server_vad` | Enable server VAD and automatic input commits |
| `realtime_turn_count` | Number of utterances sent over one persistent socket, from 1 through 4 |
| `realtime_barge_in` | Send the next turn after response audio begins and require cancellation of the superseded response |
| `top_logprobs` | Request ranked logprob alternatives |
| `repetitions` | Number of times to repeat the test |
| `success` | Scoring rules |

## Success Criteria

| Field | Meaning |
| --- | --- |
| `min_chars` | Minimum visible output characters |
| `min_code_block_chars` | Minimum fenced code block characters |
| `min_list_items` | Minimum structured list items |
| `min_generated_chars` | Minimum visible plus reasoning characters |
| `min_tool_calls` | Minimum tool call count |
| `in_order_integers` | Require integers 1 through N in order |
| `complete_integers` | Require exactly the integers 1 through N, each once and in order; a skipped or lost number fails |
| `min_code_blocks` | Minimum fenced code blocks; every opened block must also be closed |
| `valid_code_languages` | For `python` and `json`, require at least one marked block and require all such blocks to parse. Code is never run |
| `python_definitions` | Functions or classes the reply's Python blocks must define |
| `required_substrings` | Strings that must appear |
| `forbidden_substrings` | Strings that must not appear |
| `required_regexes` | Regex patterns that must match |
| `expected_tool_calls` | Expected function names and arguments |
| `require_html_artifact` | Require an HTML artifact |
| `require_logprobs` | Require token logprobs in streamed output |
| `min_reasoning_chars` | Minimum separated reasoning characters |
| `forbid_in_reasoning` | Apply forbidden strings to reasoning too |
| `min_wall_tps` | Minimum wall-clock decode tokens per second |
| `min_audio_bytes` | Minimum encoded audio bytes for speech synthesis |
| `max_word_error_rate` | Maximum STT word error rate against the source prompt for `speech_roundtrip` |
| `min_stream_chunks` | Minimum streamed response chunk count |
| `max_first_byte_s` | Optional maximum time to first streamed byte/token |
| `required_finish_reasons` | For chat, the finish reasons every reply may end with. `[stop]` fails a reply that was cut off (`length`) or a stream that ended without a reason |
| `min_completion_tokens` | Minimum generated tokens reported by Skulk for the scored reply |
| `max_text_gap_s` | For chat, the longest allowed pause between two pieces of streamed text |
| `forbid_repetition_loop` | For chat, fail a reply that ends up repeating one passage |
| `min_stream_span_s` | Minimum elapsed seconds between first and last streamed chunks |
| `min_transcript_deltas` | Minimum incremental transcript events before the realtime final transcript |

## Public Built-In Sets

| Name | Purpose |
| --- | --- |
| `chat-tests` | General chat sanity |
| `real-world-chat` | Everyday chat with no output limit: long replies, code generation and repair, whole files, mixed languages, long pasted text and growing conversations |
| `code-tests` | Code generation checks |
| `tool-tests` | Tool-call coverage with static mocks |
| `throughput` | Sustained decode throughput smoke |
| `cancellation` | Streaming cancellation coverage |
| `context-admission` | Oversized request guard |
| `embeddings` | Embeddings endpoint coverage |
| `speech-synthesis` | Text-to-speech endpoint coverage |
| `speech-synthesis-semantic` | TTS-to-STT prompt-fidelity coverage using word error rate |
| `speech-synthesis-streaming` | Experimental text-to-speech streaming coverage |
| `speech-data-pressure` | Concurrent local/remote TTS pressure with DATA diagnostics |
| `speech-roundtrip` | TTS-to-STT endpoint coverage |
| `realtime-transcription` | Realtime WebSocket STT, semantic transcript, cancellation, and provider diagnostics |
| `vision` | Multimodal image input coverage |
| `vision-data-plane` | Multi-node local/remote VLM media routing and cleanup qualification |
| `served-speculation` | Served speculation correctness and throughput |

## Validation

List sets after editing:

```bash
uv run skulk-harness tests sets --config skulk-harness.yaml
```

Plan one set before executing it:

```bash
uv run skulk-harness plan --model-set store-smoke --test-set my-test-set
```
