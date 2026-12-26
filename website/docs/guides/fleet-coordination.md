---
title: Coordinate A Shared Fleet
---

This guide is for organizations (or multi-agent setups) where more than one
operator deploys branches to the **same** physical test fleet. If you are the
only one touching your cluster, you do not need any of this: the fleet lease
is optional and disabled by default, and every `fleet` command is a no-op
until you configure it.

## The problem it solves

Skulk does not support mixed-version clusters: every node must run the same
build before serving workloads. So when two people (or two coding agents)
each deploy their own branch to one shared fleet and run end-to-end batteries
at the same time, one deploy silently corrupts the other's run. The results
look plausible and are wrong.

The **fleet lease** is a mutex over the fleet, backed by a small JSON file
(`coordination/fleet-lock.json` by default) in a git repository both sides
can push to. The mutex is git itself: acquiring the lease means committing a
claim and pushing it, and a push rejected as non-fast-forward means the other
side got there first. Git's atomic ref update is the compare-and-swap, so
there is no cross-host race window. Operations that share one controller are
also serialized with a filesystem lock around the local clone; a concurrent
status read therefore cannot reset the clone while another process is
committing a lease update. Every apparent no-op write is accepted only after
an authoritative remote reread matches the intended lease.

## Configuration

Add a `fleet_lock` section to your harness config (`skulk-harness.yaml`).
Both operators point at the same coordination repository; each uses their own
`holder` name:

```yaml
fleet_lock:
  # Git remote both operators can push to. Any small shared repo works;
  # a private one is typical.
  remote: https://github.com/your-org/your-coordination-repo.git

  # This operator's stable name. The other operator uses a different one.
  # Only the holder can extend or release the lease without --force.
  holder: operator-a

  # Optional. Branch carrying the lock file (default: main).
  branch: main

  # Optional. Path of the lock JSON inside the repo
  # (default: coordination/fleet-lock.json).
  path: coordination/fleet-lock.json

  # Optional. Default lease lifetime in seconds (default: 1800).
  # A lease past its TTL is treated as free.
  default_ttl_s: 1800
```

The harness keeps a local clone of the coordination repo (by default under
`~/.cache/skulk-test-harness/fleet-lock`; override with `cache_dir`). You
never touch that clone directly. Multiple harness processes may use it safely;
they coordinate through a sibling lock file.

## The session bracket

Wrap every fleet session, from deploy to final teardown, in an
acquire/release bracket:

```bash
# 1. Take the fleet before deploying anything.
uv run skulk-harness fleet acquire --branch feature/my-work --battery e2e

# 2. Deploy your branch to the fleet and run your batteries.
uv run skulk-harness run --model-set store-smoke --test-set chat-tests --execute

# 3. On a long battery, push the TTL forward so the lease stays live.
uv run skulk-harness fleet extend --ttl-minutes 90

# 4. Free the fleet when you are done.
uv run skulk-harness fleet release

# At any point, see who holds it:
uv run skulk-harness fleet status
```

`fleet acquire` refuses (exit code 1) when the other operator holds an
unexpired lease, printing the holder, their branch, and the expiry. That
refusal is the feature: wait, or coordinate out-of-band.

As a backstop, the execute paths (`run --execute`, `goal --execute`, and the
stability suites) also refuse to touch the fleet while another holder has the
lease. The explicit bracket is still the primary mechanism, because it covers
the deploy itself, not just the harness runs. `--force` overrides the
backstop when you know the lease is wrong.

## TTL: the safety valve

Every lease has an expiry (`default_ttl_s`, or `--ttl-minutes` on
`acquire`/`extend`). A lease past its expiry is treated as **free**: a
crashed run that never released cannot wedge the fleet forever. Acquiring
over an expired lease is normal and reported as taking over a stale lock.

Two practical consequences:

- Long batteries must call `fleet extend` before the TTL runs out, or the
  other side may legitimately take the fleet mid-run.
- A malformed lock file (unparseable expiry) is also treated as expired, on
  the principle that a lock nobody can reason about must not hold the fleet.

## Troubleshooting a stale holder

**`fleet status` shows HELD but you believe nobody is running anything.**
First check `expires_at`: if it is in the past, the lease is already treated
as free (status says so) and a plain `fleet acquire` will take it over.

**The lease is unexpired but its holder is genuinely gone** (machine died,
run abandoned): confirm out-of-band that no deploy or battery is actually in
flight, then break the lock:

```bash
uv run skulk-harness fleet release --force
```

`--force` releases a lease held by someone else. Use it only after human
confirmation; the whole point of the lease is that the harness cannot tell a
slow battery from a dead one until the TTL expires.

**`acquire` reports a lost race.** The other operator pushed their claim
between your read and your push. Nothing is broken: re-run `fleet status`
and wait your turn.

## Leases that last as long as one job

The lease above is held for a time you guess in advance, and nobody notices when
it sits idle. `fleet run` ties the lease to a command instead. It takes the
machines you name, runs the command, and frees them when the command ends for
any reason.

### Configure the machines

Add this inside `fleet_lock`, with the same machines, sizes and segments in
every operator's config. Each harness decides from its own copy, so a machine
missing from one copy is not protected from that operator. Update the harness
everywhere first: older versions reject a config that has this section.

```yaml
fleet_lock:
  # ... remote and holder as above ...
  machine_leases:
    machines:
      machine-a:
        memory_gb: 128      # what test jobs may share
        critical: true      # the whole cluster depends on it
      machine-b:
        memory_gb: 64
    # Optional. Which machines each `fleet acquire --segment` lease covers.
    # A segment that is not listed counts as covering every machine.
    legacy_segments:
      left: [machine-a]
      right: [machine-b]
    # Optional. Branch for the lease record (default: fleet-leases).
    branch: fleet-leases
    # Optional. Only in the human owner's config; see "Reservations".
    owner: false
```

### Run something

```bash
uv run skulk-harness fleet run --machines machine-b --mode test --memory-gb 20 \
  -- ./my-test.sh
```

- `--mode test` shares a machine with other test jobs while the memory they
  declare fits. `--memory-gb` is what your job uses on **each** machine. It is a
  promise: nothing measures or limits what the job really uses.
- `--mode exclusive` shares its machines with nobody. Use it to install, restart
  or benchmark. If it includes a `critical` machine it must be for
  `--machines all`, because disturbing that machine disturbs everyone. The
  cluster's elected main machine matters just as much, but it changes and is not
  in any config: if a job might restart it, use `--machines all`.
- Without `--wait`, busy machines are refused at once, with who holds them, what
  for and since when. With `--wait` the job stands in line; `--wait 30` gives up
  after 30 minutes. The line is first come, first served. A later job starts
  first only if it shares no machine with anyone ahead of it.
- `--needs-commit SHA` refuses to start unless every machine is recorded as
  having that commit.
- `--purpose` is what others see. The default is the program's name, never its
  arguments, which could hold secrets.

The command's output and exit code pass through. Two codes are the harness's
own: **75** means the command never started, and **76** means the lease ended
while it ran, so the result cannot be trusted. The command runs without a
terminal, so a tool that asks for a password fails instead of hanging.

`--detach` runs the job in the background, prints its job id, and survives the
terminal or tool that started it. Its output goes to `fleet-jobs/JOB.log` next
to the lease cache (`~/.cache/skulk-test-harness/` by default).
`fleet stop JOB` asks any job to stop, from any host; the job sees the request
at its next check-in, within about two minutes. Interrupted or stopped commands
get 30 seconds to clean up before they are killed.

### Record what is installed

```bash
# Inside a script started by `fleet run --mode exclusive`:
uv run skulk-harness fleet installed machine-b "$COMMIT" --why "try the new cache"
```

`fleet run` tells the command its job id in `SKULK_FLEET_JOB`, and `installed`
accepts only a job that holds that machine exclusively. The note is what somebody
wrote, not a measurement. If a job is killed between installing and writing it,
the note is out of date, so write it straight after the installation.

### Reservations

`fleet reserve --machines machine-b --until 2030-01-31T18:00 --owner` holds
machines with no job running, for a person who needs them by hand. It works only
where the config sets `owner: true`. This is a convention, not security: anyone
who can push to the coordination repository could write anything into the record.
End a reservation early with `fleet stop` and the id it printed.

### When something goes wrong

A running job checks in every 2 minutes. After 10 minutes of silence others may
take its machines.

- **The network fails.** A git error never counts as winning or losing a lease.
  The job keeps trying, and if no check-in has been confirmed for 7.5 minutes it
  stops its own command, so that nothing is running by the time others may start.
- **The supervisor is killed or frozen.** A small guard process stops the
  command. The machines become free after the 10 minutes.
- **The record no longer lists the job.** The command is stopped at the next
  check-in.
- **Clocks disagree.** Times written by one host are read by another. An old
  time is therefore only a reason to look closer: before taking over, a job
  watches the other's check-in counter for 2.5 minutes by its own clock, and any
  movement proves that the other is alive. A job whose clock runs fast is
  declared dead once its counter stands still for 10 minutes. Clocks more than
  two minutes apart can cause an overlap only if the holder is also cut off from
  the network at that moment.

What a lease cannot do:

- Stopping a command stops the processes in its group on the host where it was
  started. It does not reach something that command started on **another**
  machine, for example over ssh. Scripts should clean up there when they are told
  to stop.
- It cannot stop processes that moved to a session of their own, or that run as
  another user.
- It protects only against others who use it.

### Moving over from `fleet acquire`

Both kinds of lease can be in use at once and refuse to overlap, whoever holds
them. This needs the updated harness and the `machine_leases` section on every
host: an operator without them can still take a segment over a running job. The
waiting line does not bind `fleet acquire`; only running jobs do.

### What it writes to the repository

The whole record, with all leases, the line and the installed notes, is one file
on a branch of its own, so check-ins never touch `main`. Each check-in replaces
the previous one instead of adding a commit. History therefore grows by a few
small commits per job, however long the job runs, and reads as a log of who used
what. The harness replaces commits on that branch, so allow non-fast-forward
pushes to it, and keep nothing else there. Commits carry `[skip ci]`. When nobody
holds or waits for anything you may delete the branch to clear its history; that
also forgets the installed notes.

## Related pages

- [Configuration](../reference/configuration.md): the rest of the harness config
- [Stability suites](stability-suites.md): the destructive suites that must
  never share a fleet with anything else
