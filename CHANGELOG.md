# Changelog

All notable changes to skulk-test-harness are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `skulk-harness fleet run` leases only the machines one command needs, for
  exactly as long as it runs. Test jobs share a machine while their declared
  memory fits; exclusive jobs share with nobody; others wait in line. A job
  whose supervisor dies or loses the network is stopped before anyone else may
  take its machines. `fleet stop`, `fleet installed` and `fleet reserve` go with
  it, and `fleet status` shows every machine. The older `fleet acquire` leases
  keep working, and the two kinds refuse to overlap. All of it is off until
  `fleet_lock.machine_leases` is configured.
- Every executed run, and `doctor`, now asks each machine directly how far it has
  followed the cluster, and fails when one falls behind and does not catch up
  within a minute. A Skulk 2.6 machine stayed connected and "healthy" for twelve
  hours while ignoring every placement, and no test noticed.
- `skulk-harness chat-page` checks that the built-in chat page stays usable
  while a very long reply arrives. It streams one fixed 34,000-character coding
  reply into the real page, types while it arrives, and fails when the page is
  unresponsive for more than 10% of the reply, a typical keystroke takes over
  100 ms, the reply is cut short, or the page sends an output limit. The
  fresh-install dashboard stage runs it too.
- The `real-world-chat` test set exercises chat the way a person uses it, and
  sends no output limit: a reply longer than 4096 tokens, a long guide, a whole
  web page, mixed formatting and languages, a question about long pasted text, a
  six-turn conversation, thinking followed by an answer, and four coding tasks
  (a full command-line program, a pasted file repaired and returned whole, a
  six-file project in six languages, and a module that grows over three
  messages). Every other set
  sends `max_tokens`, so none of them could see Skulk's own default cut a reply
  short. The E2E battery and its fresh-fleet variant run it on one MLX model and
  one llama-server model.
- Code checks `min_code_blocks`, `valid_code_languages` and
  `python_definitions`, which require generated code to arrive whole, parse and
  define what was asked for without running it, and `complete_integers`.
- `omit_max_tokens` and `conversation` for ordinary text tests, and the checks
  `required_finish_reasons`, `min_completion_tokens`, `max_text_gap_s` and
  `forbid_repetition_loop`. `max_first_byte_s` now applies to chat too. Chat
  results record `finish_reason` and `max_text_gap_s`.
- `image_generation` and `image_edit` test kinds cover Skulk's image
  endpoints: a generation must return PNGs of exactly the requested size, an
  edit must return valid PNGs, and every image is saved as an artifact. The
  example `image-generation` model and test sets (FLUX.1-schnell and
  FLUX.1-Kontext) join the E2E battery and its fresh-fleet variant.
- `examples/foxlight/run_e2e_battery_fresh_fleet.sh` runs the full E2E battery
  without its two GGUF models of 40 GB and more, for physical fresh-install
  fleets whose randomly elected store host cannot hold them: `gguf-big` runs as
  the new `gguf-big-fresh` model set, and the `pooled-rpc`, `concurrency-120b`
  and `concurrency-gguf-pooled` cells are absent. A test keeps it identical to
  `run_e2e_battery.sh` in every other cell and line of shell code.

- `skulk-harness steward qualify` records a private, machine-readable release
  check for the enabled intelligent fabric: ready/idle status consistency,
  unique virtual-model discovery, Skulk identity, and named-node diagnostics.
  It prefers a worker advertising `apiAvailable=false`, proving the steward can
  inspect a non-API host without exposing its internal node identity.

### Changed

- `run --ensure-store-downloads` now deletes, after teardown, exactly the models
  the run downloaded into the store, so a battery no longer fills a fresh
  store's disk partway through. Models already in the store (or already
  downloading) before the run are never deleted. Deletions appear in the report
  as `info` issues and failures as warnings. `--keep-downloaded-models` keeps
  them; the E2E battery scripts map `SKULK_E2E_KEEP_DOWNLOADED_MODELS=1` to it.
  A model used by several battery cells is downloaded again by each later cell.

- The Foxlight fresh-install example expects the dashboard's `skulk` voice:
  Skulk 2.0 speech cards default to that English-preferring signature voice,
  so automatic selection chooses it for English text instead of `angus`.

- Speech cells now send unsigned sampling seed `42` by default, matching the
  shipped dashboard's deterministic TTS behavior. Tests can set
  `speech_seed: null` to exercise the API's advancing random stream.

- Exercise speech-to-English translation with a fixed French WAV uploaded
  directly to the mounted translation model, rather than synthesizing the
  fixture through an unsupported multilingual TTS/voice path.

- Align Foxlight speech qualification with Skulk's managed-reference voice
  catalog and Qwen Base 6-bit card, including typed voice metadata, TTS language
  propagation, and dashboard assertions that pin voice and language across
  separately synthesized assistant sentences.

- Documented the handoff from an all-green automated candidate matrix to human
  first-install acceptance. Human testing supplements the physical-fleet and
  clean RunPod verdict; it cannot replace either leg, and a product/default/
  installer/dashboard/model-card fix creates a new candidate that must repeat
  fresh-install qualification.

- Physical fresh-install release qualification now installs every explicitly
  declared fleet member together with normal networking, requires the exact
  topology and all-member commit/backend/transport contracts throughout model
  journeys, and restores the complete original fleet before releasing its
  lease. Sandboxed single-node legs remain diagnostic-only.

### Fixed

- Eligible candidate and shipping targets must require the production
  dashboard. Explicitly headless installs remain diagnostic-only and cannot
  weaken the fresh-install release gate.

- Authoritative fleet-lease reads now retry bounded, read-only Git fetch
  transport failures before failing closed, so one transient 30-second fetch
  timeout cannot abort and restore an otherwise healthy multi-hour
  qualification run.
- Fresh-install restoration now suppresses the supervised service's automatic
  update only for the recovery start and reapplies archived configuration after
  API readiness, preserving the exact pre-run commit and config bytes. Eligible
  launchd/systemd targets must archive their `skulk.env` so this cannot silently
  become a no-op.
- Randomized vision qualification still rejects unbounded or immediately
  repeated output, but accepts a correct exact final answer after a bounded
  explanatory response.
- Fresh-install temporary homes now live on each target user's home filesystem
  instead of `/tmp`, preventing Linux tmpfs capacity from producing false
  low-storage warnings or model-download failures that a real new user would
  not experience.

## [0.2.0] - 2026-07-19

The first versioned cut of the harness since the initial 0.1.0 (which was
never tagged). It gathers everything the harness grew while feeding the
public Skulk benchmarks ledger.

### Added

- Report fingerprint schema 2.2: every `report.json` carries a
  self-describing block with source context (git provenance), harness
  runtime, cluster hardware per node, and cache/warmth conditions, so a
  measurement is never separated from what produced it.
- `skulk-harness fleet acquire` / `extend` / `release` / `status`: an
  optional git-backed fleet lease that gives one operator or agent exclusive
  access to a shared test fleet. Execute-mode commands refuse to run while
  another holder has the lease.
- `skulk-harness submit`: one-command submission of a finished run to the
  community benchmarks ledger, with client-side slimming and redaction
  (generated text, operator notes, run-name labels, repo paths, API URLs,
  and node names never leave the machine) and a `--dry-run` payload preview.
- Stability suites (`stability soak` / `failover` / `churn` / `refusal`)
  for operational behavior: sustained concurrent load, master crash
  mid-stream, repeated node crash/relaunch rounds, and impossible-placement
  refusal, with destructive suites gated behind `--execute-destructive`.
- `skulk-harness compare`: like-for-like deltas between two run sets with
  trust guards that call out unfair comparisons (node-set or cache
  mismatch, low sample counts, short-output noise).
- Concurrent load test kind (`kind: concurrent`) with aggregate-throughput
  and per-request latency distributions under load.
- `skulk-harness --version` prints the installed harness version.

### Fixed

- Concurrent-measurement honesty (issues #69, #70, #71; PR #72): the async
  HTTP client is force-closed so a stalled stream cannot leak sockets into
  the next request; the concurrent driver runs all workers on a single
  event loop with symmetric token accounting, so aggregate throughput
  counts tokens from every request that returned them regardless of scoring
  outcome; and per-model readiness waiting has a bounded total ceiling
  across replacement instances, so instance churn fails loudly instead of
  waiting forever.

## [0.1.0] - 2026-06-15

Initial release: an agent-controlled end-to-end test and benchmark harness
for Skulk clusters. Named model sets and test sets, dry-run-by-default
`run`/`plan`/`goal` commands, placement via the Skulk API, real
chat/tool/vision/speech requests with correctness scoring, TTFT and decode
throughput measurement, and per-run report directories (`report.json`,
`summary.md`, `events.jsonl`, artifacts).
