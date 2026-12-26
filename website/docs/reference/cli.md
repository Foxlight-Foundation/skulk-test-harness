---
title: CLI Reference
---

Run commands with:

```bash
uv run skulk-harness <command>
```

Most commands accept `--config` or `-c` (default: `skulk-harness.yaml` in the
current directory, falling back to built-in defaults if absent).

## Top-Level Commands

| Command | Needs live cluster | Mutates cluster | Purpose |
| --- | --- | --- | --- |
| `doctor` | Yes | No | Print API and cluster summary, and check that every machine still follows the cluster |
| `chat-page` | Yes | No | Check that the chat page stays usable during a very long reply |
| `plan` | Yes | No | Resolve models and preview run work |
| `run` without `--execute` | Yes | No | Dry-run form of `run` |
| `run --execute` | Yes | Yes | Place models and run tests |
| `goal` without `--execute` | Yes | No | Parse a constrained natural-language goal into a plan |
| `goal --execute` | Yes | Yes | Execute the parsed goal |
| `compare` | No | No | Compare two local run sets like-for-like |
| `submit` | No | No | Submit a local run to the community benchmarks ledger |
| `steward qualify` | Yes | No placement/config mutation | Qualify the enabled resident intelligent fabric and record evidence |
| `fresh-install qualify` | Existing services are snapshotted and stopped | Yes, every selected physical-fleet member | Install and qualify the candidate or shipping product experience on the real topology |

`compare` and `submit` work entirely from local report files under
`output_dir`; neither contacts a Skulk cluster (`submit` contacts only the
ledger's ingest API).

## Model Commands

| Command | Needs live cluster | Purpose |
| --- | --- | --- |
| `models sets` | No | List named model sets |
| `models catalog` | Yes | List live Skulk catalog models |
| `models store` | Yes | List models in the Skulk model store |
| `models add <model-id>` | Yes | Ask Skulk to add or fetch a model card |
| `models download <model-id>` | Yes | Request a model-store download |
| `models download <model-id> --wait` | Yes | Wait for the download to finish |

## Test Commands

| Command | Needs live cluster | Purpose |
| --- | --- | --- |
| `tests sets` | No | List named test sets |

## Fleet Commands

For operators who share machines; every command needs a
[`fleet_lock` section](../guides/fleet-coordination.md). The first five also need
`fleet_lock.machine_leases`, except `status`.

| Command | Purpose |
| --- | --- |
| `fleet run --machines A,B --mode test --memory-gb N -- COMMAND` | Hold machines while one command runs. Also `--mode exclusive`, `--needs-commit`, `--wait [MINUTES]`, `--purpose`, `--detach` |
| `fleet status` | Show machines, installed commits, jobs and the waiting line; `--json` for scripts, `--segment` for one segment lease |
| `fleet stop JOB` | Ask a job to stop, or end a reservation; `--force` for someone else's |
| `fleet installed MACHINE COMMIT --why TEXT` | Record what is installed, from inside an exclusive `fleet run` |
| `fleet reserve --machines A --until TIME --owner` | Hold machines without a job; the human owner only |
| `fleet acquire`, `fleet extend`, `fleet release` | The older lease on a whole fleet or segment, for a fixed time |

`fleet run` exits with the command's own code, 75 if the command never started,
or 76 if the lease ended while it ran.

## Stability Commands

| Command | Needs live cluster | Destructive opt-in | Purpose |
| --- | --- | --- | --- |
| `stability soak` | Yes | No | Sustained concurrent load |
| `stability failover` | Yes | `--execute-destructive` | Kill and relaunch during failover coverage |
| `stability churn` | Yes | `--execute-destructive` | Repeated crash and relaunch rounds |
| `stability refusal` | Yes | `--execute-destructive` | Impossible placement behavior coverage |

Stability suites also accept `--model`/`-m` (the model to exercise), and
per-suite knobs: `--min-nodes` (failover), `--rounds` (churn), and
`--concurrency` plus `--duration-s` (soak).

## Steward Command

```bash
uv run skulk-harness steward qualify --config skulk-harness.yaml
```

The command requires Intelligent Fabric to be enabled with a ready, idle
resident. It checks `GET /v1/steward`, unique `skulk/steward` discovery,
first-person identity, and a named-node diagnostic/doctor investigation. By
default it prefers a node whose resource telemetry says `apiAvailable=false`,
then a remote API node, then the local node. Pass
`--diagnostic-node <friendly-name>` to make the target exact. Pass
`--segment <name>` when qualification is protected by an independent named
fleet lease. Evidence defaults
to a mode-600 JSON file under `output_dir`; `--output` selects another path.
The checks create only transient generation tasks and do not change placement
or configuration. Fleet-lease refusal still applies so a qualification cannot
add load while another holder owns the shared fleet.

## Fresh-install Command

```bash
uv run skulk-harness fresh-install qualify \
  --profile candidate \
  --expected-commit <full-sha> \
  --config skulk-harness.fresh-install.yaml

uv run skulk-harness fresh-install qualify \
  --profile shipping \
  --expected-commit <full-promoted-main-sha> \
  --config skulk-harness.fresh-install.yaml
```

`candidate` requires a full 40-character SHA and passes it to the official
installer's `--ref` option. `shipping` runs the literal public
`main/install.sh | bash` path and uses the expected commit only to assert what
that command resolved. Repeat `--target` to select a subset; omitting it runs
every explicitly eligible inventory entry.

## Common Flags

| Flag | Applies to | Meaning |
| --- | --- | --- |
| `--config`, `-c` | Most commands | Path to harness config YAML |
| `--model-set`, `-m` | `plan`, `run` | Named model set |
| `--test-set`, `-t` | `plan`, `run` | Named test set |
| `--execute` | `run`, `goal` | Actually run live requests |
| `--dry-run` | `run`, `goal` | Plan only (the default) |
| `--ensure-store-downloads` | `run` | Request model-store downloads before placement |
| `--retain-instances` | `run` | Leave created instances running (the default) |
| `--delete-created-instances` | `run` | Delete instances the harness created |
| `--delete-staged-models` | `run` | Evict staged model weights after a run |
| `--keep-downloaded-models` | `run` | Keep models this run downloaded into the store (see below) |
| `--sharding` | `plan`, `run` | Exact contract: `Pipeline` or `Tensor` |
| `--instance-meta` | `plan`, `run` | Exact contract: `MlxRing`, `MlxJaccl`, or `LlamaRpc` |
| `--min-nodes` | `plan`, `run` | Set a hard minimum node count |
| `--max-nodes` | `plan`, `run` | Set a hard maximum node count |
| `--exclude-nodes` | `run` | Comma-separated friendly node names to exclude from placement |
| `--fail-on-issue` | `run` | Exit non-zero on failed results or error issues (the default; disable with `--no-fail-on-issue`) |

With `--ensure-store-downloads`, the harness remembers which models it caused
to be downloaded: models that were neither in the store nor already downloading
when it asked for them. Once a model's instance is torn down
(`--delete-created-instances`), the harness deletes exactly those models from
the store, so a long battery frees the disk it uses as it goes. Models placed
only as a test's helper (for example a chat or speech model in a chain test),
and models that never got an instance, are deleted at the end of the run.
Models already in the store before the run are never deleted this way, and
neither is a model whose prior download state the harness could not read (the
report records a warning instead). Each
deletion is recorded as an `info` issue in the report, and a failed deletion
as a warning. `--keep-downloaded-models` turns this off;
`--delete-staged-models` still deletes every model a run used, whether or not
the run downloaded it.

`plan` and `run` do not substitute another placement shape when the requested
sharding or instance metadata is unavailable. Preview selection fails visibly
instead, so a Tensor or `LlamaRpc` qualification cannot pass by exercising a
Pipeline or `MlxRing` placement.

## Compare Flags

`compare` aggregates two run sets from `output_dir` and prints per-model
deltas with trust guards. See [Compare runs](../guides/compare-runs.md).

| Flag | Required | Meaning |
| --- | --- | --- |
| `--baseline`, `-b` | Yes | Baseline run selector: a run directory, or a substring matched against run-directory names |
| `--candidate`, `-n` | Yes | Candidate run selector, same matching rules |
| `--out` | No | Write the machine-readable comparison record JSON to this path |
| `--config`, `-c` | No | Harness config YAML (locates `output_dir`) |

## Submit Flags

`submit` takes one argument (a run directory or `report.json` path), redacts
it client-side, and sends it to the community benchmarks ledger. See
[Submit to the ledger](../guides/submit-to-the-ledger.md).

| Flag | Meaning |
| --- | --- |
| `--dry-run` | Print the exact payload instead of sending |
| `--github-token` | GitHub token for attribution (also read from `GH_TOKEN`, `GITHUB_TOKEN`, or the `gh` CLI) |
| `--ingest-url` | Override the ingest API base URL (also read from the `SKULK_INGEST_URL` environment variable; defaults to the public ledger) |

## Examples

List local sets:

```bash
uv run skulk-harness models sets
uv run skulk-harness tests sets
```

Plan a run:

```bash
uv run skulk-harness plan --model-set store-smoke --test-set chat-tests
```

Execute and clean up:

```bash
uv run skulk-harness run \
  --model-set store-smoke \
  --test-set chat-tests \
  --execute \
  --delete-created-instances
```

Compare two run sets:

```bash
uv run skulk-harness compare -b 20260701 -n 20260709 --out comparison.json
```

Inspect, then submit a run to the ledger:

```bash
uv run skulk-harness submit runs/<run-id> --dry-run
uv run skulk-harness submit runs/<run-id>
```

Use Foxlight production config:

```bash
uv run skulk-harness tests sets --config examples/foxlight/skulk-harness.yaml
```
