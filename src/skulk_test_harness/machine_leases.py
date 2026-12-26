"""Per-machine leases that last exactly as long as one running job.

One JSON record in the coordination repository holds every lease, the waiting
line, and a note of what is installed on each machine. Git's atomic update of
one branch is the compare-and-swap, as it is for the older segment leases in
``fleet_lock``.

Invariants
----------
1. **A machine is never promised twice.** At any moment a machine is held by
   one exclusive job, or by test jobs whose declared memory fits it together,
   or by nobody. Leases, line and notes live in one file, and every change
   replaces the exact version it was computed from, so taking several machines
   happens entirely or not at all.
2. **Only the remote's answer changes who holds what.** A job holds a lease
   once the remote has accepted the write. A failed or unanswered git command
   is reported as ``CoordinationUnavailableError``; it never counts as winning,
   losing, or freeing a lease. It only lets time run out (3).
3. **A holder stops before anyone may take over.** Others may take a job's
   machines ``dead_after_s`` after its last check-in. The job's own command is
   told to stop ``stop_margin_s`` earlier, counted from before that check-in
   was sent, and is killed ``kill_grace_s`` later. What remains of the margin
   absorbs clocks that disagree.
4. **A job that is seen checking in is never taken over.** Timestamps come from
   different clocks, so an old-looking one is only a suspicion. Before acting
   on it, a taker watches the job's check-in counter with its own steady clock
   for ``takeover_watch_s``, longer than one check-in interval. A counter that
   stays still for the whole of ``dead_after_s`` is dead whatever its
   timestamps claim, so a holder with a fast clock cannot block for ever.
5. **First come, first served.** A job starts only when no earlier live waiter
   wants any of its machines, so overtaking can never delay anyone.
6. **A job changes only its own lease**, identified by its job id. The
   exceptions are removing a dead job (4), and a person asking a job to stop.
7. **The installed note of a machine changes only under an exclusive lease on
   it**, so it cannot change while a test job relies on it.
8. **Old and new leases exclude each other by announcing first.** The two kinds
   live on different branches, so no single write covers both. Each side writes
   its own claim, then reads the other side's, and withdraws on overlap. Of two
   simultaneous claims at least one therefore sees the other.
"""

from __future__ import annotations

import random
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError

from skulk_test_harness.git_command import run_git
from skulk_test_harness.models import FleetLock, MachineLeases
from skulk_test_harness.process_group import steady_seconds

JobMode = Literal["test", "exclusive"]

RECORD_FILE = "fleet-leases.json"
JOB_ENVIRONMENT_VARIABLE = "SKULK_FLEET_JOB"
"""Carries the job id from ``fleet run`` to the command it runs."""

_SCHEMA_VERSION = 1
_WRITE_ATTEMPTS = 10
_CHECK_IN_SUBJECT = "check in"


class CoordinationUnavailableError(RuntimeError):
    """The lease record could not be read or written. Says nothing about leases."""


class LeaseRefusedError(RuntimeError):
    """The request cannot start, and waiting would not change that."""


class LeaseLostError(RuntimeError):
    """The record was read successfully and no longer contains this job."""


@dataclass(frozen=True)
class LeaseTimings:
    """Every interval of the lease protocol. All hosts must use the same ones."""

    check_in_s: float = 120.0
    dead_after_s: float = 600.0
    stop_margin_s: float = 150.0
    kill_grace_s: float = 30.0
    takeover_watch_s: float = 150.0
    poll_s: float = 20.0

    @property
    def stop_after_s(self) -> float:
        """Age of the last confirmed check-in at which a job stops its command."""

        return self.dead_after_s - self.stop_margin_s


class _RecordModel(BaseModel):
    # Every harness rewrites the whole file, so fields added by a newer version
    # must survive a round trip through an older one.
    model_config = ConfigDict(frozen=True, extra="allow", populate_by_name=True)


class LeaseJob(_RecordModel):
    """One lease or place in the line: a job, or an owner's reservation."""

    job_id: str
    holder: str
    host: str
    purpose: str
    mode: JobMode
    machines: tuple[str, ...]
    memory_gb: float | None = Field(
        default=None, description="Memory used on each machine; test mode only."
    )
    requested_at: AwareDatetime
    started_at: AwareDatetime | None = None
    checked_in_at: AwareDatetime
    check_ins: int = Field(
        default=0, description="Grows with every check-in; compared, never timed."
    )
    stop_requested: bool = False
    reserved_until: AwareDatetime | None = Field(
        default=None, description="Set only for a reservation, which never checks in."
    )

    def looks_dead(self, now: datetime, timings: LeaseTimings) -> bool:
        """Whether this entry's timestamps say it is over, by the caller's clock."""

        if self.reserved_until is not None:
            return now >= self.reserved_until
        return now - self.checked_in_at >= timedelta(seconds=timings.dead_after_s)

    def describe(self, now: datetime) -> str:
        """Who this is, what for and since when, for a refusal message."""

        since = self.started_at or self.requested_at
        silence = max(0.0, (now - self.checked_in_at).total_seconds())
        life = (
            f"reserved until {format_time(self.reserved_until)}"
            if self.reserved_until is not None
            else f"last check-in {silence:.0f} s ago"
        )
        return (
            f"{self.holder} (job {self.job_id} on {self.host}, {self.mode}, "
            f"for {self.purpose!r}, since {format_time(since)}, {life})"
        )


class InstalledNote(_RecordModel):
    """What somebody last recorded as installed on one machine."""

    commit: str
    holder: str
    at: AwareDatetime
    why: str


class FleetRecord(_RecordModel):
    """The whole lease file: running jobs, the line in order, installed notes."""

    schema_version: int = Field(default=_SCHEMA_VERSION, alias="schema")
    running: tuple[LeaseJob, ...] = ()
    waiting: tuple[LeaseJob, ...] = ()
    installed: dict[str, InstalledNote] = Field(default_factory=dict)

    def find(self, job_id: str) -> LeaseJob | None:
        """The running or waiting entry with this id."""

        entries = (*self.running, *self.waiting)
        return next((job for job in entries if job.job_id == job_id), None)

    def replacing(self, job: LeaseJob) -> FleetRecord:
        """This record with the entry of the same id swapped for ``job``."""

        def swap(entries: tuple[LeaseJob, ...]) -> tuple[LeaseJob, ...]:
            return tuple(job if job.job_id == old.job_id else old for old in entries)

        return self.model_copy(
            update={"running": swap(self.running), "waiting": swap(self.waiting)}
        )

    def without(self, job_ids: Iterable[str]) -> FleetRecord:
        """This record with these entries removed."""

        gone = frozenset(job_ids)
        return self.model_copy(
            update={
                "running": tuple(j for j in self.running if j.job_id not in gone),
                "waiting": tuple(j for j in self.waiting if j.job_id not in gone),
            }
        )


@dataclass(frozen=True)
class Blocker:
    """One reason a job cannot start yet."""

    message: str
    suspected_dead: bool = False


@dataclass(frozen=True)
class StartAttempt:
    """Outcome of one successful conversation with the lease record."""

    started: bool
    blockers: tuple[Blocker, ...] = ()
    stop_requested: bool = False
    confirmed_at: float = 0.0


@dataclass(frozen=True)
class _Change:
    """A new record to publish. ``None`` instead of this means write nothing."""

    record: FleetRecord
    subject: str


@dataclass(frozen=True)
class _Tip:
    """The commit that holds the current record."""

    commit: str
    parent: str | None
    subject: str


@dataclass(frozen=True)
class _Sighting:
    """What this process itself has seen of one job's check-in counter."""

    check_ins: int
    since: float
    moved: bool


def format_time(moment: datetime) -> str:
    """A timestamp in UTC, to the second."""

    return moment.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%SZ")


def new_job(
    config: MachineLeases,
    *,
    holder: str,
    host: str,
    purpose: str,
    mode: JobMode,
    machines: str,
    memory_gb: float | None = None,
    reserved_until: datetime | None = None,
) -> LeaseJob:
    """Validate a request against the configured machines and give it an id.

    ``machines`` is a comma-separated list or ``all``. Raises ``LeaseRefusedError``
    for a request that could never be granted.
    """

    names = {name.strip() for name in machines.split(",") if name.strip()}
    if names == {"all"}:
        names = set(config.machines)
    unknown = sorted(names - set(config.machines))
    if unknown or not names:
        raise LeaseRefusedError(
            f"unknown machine(s) {', '.join(unknown) or '(none given)'}; "
            f"configured: {', '.join(config.machines)}, or all"
        )
    if mode == "test":
        if memory_gb is None or memory_gb <= 0:
            raise LeaseRefusedError(
                "test mode needs --memory-gb, the memory you will use"
            )
        small = [n for n in sorted(names) if config.machines[n].memory_gb < memory_gb]
        if small:
            raise LeaseRefusedError(
                f"{memory_gb:g} GB can never fit on {', '.join(small)}"
            )
    elif names != set(config.machines):
        critical = [n for n in sorted(names) if config.machines[n].critical]
        if critical:
            raise LeaseRefusedError(
                f"the whole cluster depends on {', '.join(critical)}: an exclusive "
                "lease on it must be for --machines all"
            )
    now = datetime.now(UTC)
    if reserved_until is not None and reserved_until <= now:
        raise LeaseRefusedError("the reservation would already be over")
    return LeaseJob(
        job_id=uuid.uuid4().hex[:12],
        holder=holder,
        host=host,
        purpose=purpose,
        mode=mode,
        machines=tuple(name for name in config.machines if name in names),
        memory_gb=memory_gb,
        requested_at=now,
        checked_in_at=now,
        reserved_until=reserved_until,
    )


def find_blockers(
    record: FleetRecord,
    job: LeaseJob,
    config: MachineLeases,
    *,
    now: datetime,
    suspected_dead: Callable[[LeaseJob], bool],
) -> tuple[Blocker, ...]:
    """Everything in ``record`` that keeps ``job`` from starting now."""

    found: list[Blocker] = []
    wanted = set(job.machines)
    for other in record.running:
        shared = [name for name in other.machines if name in wanted]
        if shared and "exclusive" in (job.mode, other.mode):
            found.append(
                Blocker(
                    f"{', '.join(shared)} held by {other.describe(now)}",
                    suspected_dead(other),
                )
            )
    if job.mode == "test":
        for name in job.machines:
            sharing = [
                other
                for other in record.running
                if other.mode == "test" and name in other.machines
            ]
            used = sum(other.memory_gb or 0.0 for other in sharing)
            total = config.machines[name].memory_gb
            if used + (job.memory_gb or 0.0) > total:
                holders = "; ".join(other.describe(now) for other in sharing)
                found.append(
                    Blocker(
                        f"{name} has {total - used:g} of {total:g} GB free and this "
                        f"job needs {job.memory_gb:g}; in use by {holders}",
                        any(suspected_dead(other) for other in sharing),
                    )
                )
    for earlier in record.waiting:
        if earlier.job_id == job.job_id:
            break
        shared = [name for name in earlier.machines if name in wanted]
        if shared:
            found.append(
                Blocker(
                    f"{', '.join(shared)} wanted earlier by {earlier.describe(now)}",
                    suspected_dead(earlier),
                )
            )
    return tuple(found)


def same_commit(first: str, second: str) -> bool:
    """Whether two commit ids, either possibly abbreviated, agree."""

    return first.startswith(second) or second.startswith(first)


def normalize_commit(commit: str) -> str:
    """Lowercase a commit id. Raises ``LeaseRefusedError`` if it is not one."""

    lowered = commit.strip().lower()
    if not 7 <= len(lowered) <= 40 or set(lowered) - set("0123456789abcdef"):
        raise LeaseRefusedError(f"{commit!r} is not a commit id (7 to 40 hex digits)")
    return lowered


class MachineLeaseStore:
    """Compare-and-swap access to the lease record.

    Each write uses a throwaway repository instead of a kept clone. Supervisors
    can be killed at any instant, and a kept clone would then hold stale lock
    files that stop every later job on that host.
    """

    def __init__(self, config: FleetLock, timings: LeaseTimings) -> None:
        if config.machine_leases is None:
            raise ValueError("fleet_lock.machine_leases is not configured")
        self._config = config
        self._leases = config.machine_leases
        self._timings = timings
        self._ref = f"refs/heads/{config.machine_leases.branch}"
        self._last_read: tuple[str, FleetRecord] | None = None
        self._sightings: dict[str, _Sighting] = {}
        self._observed_at = 0.0

    # --- git ------------------------------------------------------------------

    def _tip(self) -> str | None:
        """The remote's current commit, or ``None`` if the branch is absent.

        Absence is a successful answer without the branch in it; a remote that
        cannot be reached makes git fail instead.
        """

        listing = run_git("ls-remote", self._config.remote, self._ref).stdout
        for line in listing.splitlines():
            commit, _, name = line.partition("\t")
            if name == self._ref:
                return commit
        return None

    def _fetch(self, repository: Path) -> tuple[_Tip, FleetRecord]:
        """Fetch the tip with its parent, and parse the record it holds."""

        run_git(
            "fetch", "--quiet", "--depth", "2", self._config.remote, self._ref,
            cwd=repository,
        )  # fmt: skip
        commit, parent, subject = run_git(
            "log", "-1", "--format=%H%n%P%n%s", "FETCH_HEAD", cwd=repository
        ).stdout.splitlines()
        tip = _Tip(commit, parent or None, subject)
        files = run_git(
            "ls-tree", "-r", "--name-only", commit, cwd=repository
        ).stdout.splitlines()
        if files != [RECORD_FILE]:
            # Writing replaces the whole tree, so never adopt a foreign branch.
            raise CoordinationUnavailableError(
                f"branch {self._leases.branch!r} exists but is not a lease branch; "
                "choose another name for machine_leases.branch"
            )
        text = run_git("show", f"{commit}:{RECORD_FILE}", cwd=repository).stdout
        record = FleetRecord.model_validate_json(text)
        if record.schema_version > _SCHEMA_VERSION:
            raise CoordinationUnavailableError(
                "the lease record was written by a newer harness; update this one"
            )
        return tip, record

    def _publish(
        self, repository: Path, tip: _Tip | None, record: FleetRecord, subject: str
    ) -> bool:
        """Replace ``tip`` with ``record``. False means someone else was first."""

        replaced = tip.commit if tip else None
        parent = replaced
        # A check-in replaces the check-in before it, so history grows with what
        # happened and not with how long jobs ran.
        if (
            tip is not None
            and subject == _CHECK_IN_SUBJECT
            and tip.subject.startswith(f"fleet: {_CHECK_IN_SUBJECT}")
        ):
            parent = tip.parent
        text = record.model_dump_json(by_alias=True, indent=2) + "\n"
        blob = run_git(
            "hash-object", "-w", "--stdin", cwd=repository, input_text=text
        ).stdout.strip()
        tree = run_git(
            "mktree", cwd=repository, input_text=f"100644 blob {blob}\t{RECORD_FILE}\n"
        ).stdout.strip()
        commit = run_git(
            "-c", "user.name=skulk-harness",
            "-c", "user.email=harness@foxlight.local",
            "commit-tree", tree,
            *(() if parent is None else ("-p", parent)),
            "-m", f"fleet: {subject} [skip ci]",
            cwd=repository,
        ).stdout.strip()  # fmt: skip
        # The lease names the exact commit being replaced; the server compares
        # it while holding the branch, which makes this the compare-and-swap.
        push = run_git(
            "push", "--quiet", "--no-verify",
            f"--force-with-lease={self._ref}:{replaced or ''}",
            self._config.remote,
            f"{commit}:{self._ref}",
            cwd=repository,
            check=False,
        )  # fmt: skip
        if push.returncode == 0:
            self._last_read = (commit, record)
            return True
        current = self._tip()
        if current == commit:
            return True
        if current == replaced:
            raise CoordinationUnavailableError(
                f"the remote refused the lease update: {push.stderr.strip()}"
            )
        return False

    def _transact(
        self, change: Callable[[FleetRecord, datetime], _Change | None]
    ) -> tuple[FleetRecord, float]:
        """Apply ``change`` to the latest record until it lands unopposed.

        Returns the resulting record and the steady time from just before the
        timestamps in it were taken. ``change`` runs again after a lost race, so
        it must decide from the record it is given. Its own exceptions pass
        through; every git problem becomes ``CoordinationUnavailableError``.
        """

        try:
            for _ in range(_WRITE_ATTEMPTS):
                before = steady_seconds()
                current = self._tip()
                with tempfile.TemporaryDirectory(
                    prefix="skulk-fleet-", ignore_cleanup_errors=True
                ) as directory:
                    repository = Path(directory)
                    tip: _Tip | None = None
                    record = FleetRecord()
                    if self._last_read is not None and self._last_read[0] == current:
                        record = self._last_read[1]
                    elif current is not None:
                        run_git("init", "--quiet", "--bare", directory)
                        tip, record = self._fetch(repository)
                        self._last_read = (tip.commit, record)
                    self._observe(record, asked_at=before)
                    prepared_at = steady_seconds()
                    changed = change(record, datetime.now(UTC))
                    if changed is None:
                        return record, prepared_at
                    if tip is None:
                        run_git("init", "--quiet", "--bare", directory)
                        if current is not None:
                            tip = self._fetch(repository)[0]
                            if tip.commit != current:
                                continue
                    if self._publish(repository, tip, changed.record, changed.subject):
                        return changed.record, prepared_at
                time.sleep(random.uniform(0.0, 0.5))
        except subprocess.CalledProcessError as error:
            detail = str(error.stderr or "").strip() or str(error)
            raise CoordinationUnavailableError(f"git failed: {detail}") from error
        except subprocess.TimeoutExpired as error:
            raise CoordinationUnavailableError(
                "the git remote did not answer"
            ) from error
        except ValidationError as error:
            raise CoordinationUnavailableError(
                f"the lease record cannot be read: {error}"
            ) from error
        except OSError as error:
            raise CoordinationUnavailableError(f"git could not run: {error}") from error
        raise CoordinationUnavailableError("the lease record is too busy; try again")

    # --- who is alive ---------------------------------------------------------

    def _observe(self, record: FleetRecord, *, asked_at: float) -> None:
        """Remember how long each check-in counter has been standing still."""

        seen_at = steady_seconds()
        sightings: dict[str, _Sighting] = {}
        for job in (*record.running, *record.waiting):
            known = self._sightings.get(job.job_id)
            if known is not None and known.check_ins == job.check_ins:
                sightings[job.job_id] = known
            else:
                sightings[job.job_id] = _Sighting(
                    job.check_ins, since=seen_at, moved=known is not None
                )
        self._sightings = sightings
        self._observed_at = asked_at

    def _is_dead(self, job: LeaseJob, now: datetime) -> bool:
        """Whether this job's machines may be given away (invariant 4)."""

        if job.reserved_until is not None:
            return job.looks_dead(now, self._timings)
        still_s = self._observed_at - self._sightings[job.job_id].since
        return still_s >= self._timings.dead_after_s or (
            job.looks_dead(now, self._timings)
            and still_s >= self._timings.takeover_watch_s
        )

    def _suspected_dead(self, job: LeaseJob, now: datetime) -> bool:
        """Whether watching a little longer may show that this job is dead."""

        return (
            job.looks_dead(now, self._timings) and not self._sightings[job.job_id].moved
        )

    def _without_dead(
        self, record: FleetRecord, now: datetime, *, keep: str
    ) -> FleetRecord:
        return record.without(
            job.job_id
            for job in (*record.running, *record.waiting)
            if job.job_id != keep and self._is_dead(job, now)
        )

    # --- operations -----------------------------------------------------------

    def read(self) -> FleetRecord:
        """The current record, empty when nobody has used the branch yet."""

        return self._transact(lambda _record, _now: None)[0]

    def try_start(
        self,
        job: LeaseJob,
        *,
        join_line: bool,
        needs_commit: str | None,
        other_blockers: Callable[[], tuple[Blocker, ...]],
    ) -> StartAttempt:
        """Start ``job`` if nothing is in its way, else optionally keep its place.

        ``other_blockers`` reports leases kept elsewhere and is asked only when
        this record alone would allow the start. Repeating the call for a job
        that already started is a check-in, which settles a start whose answer
        was lost. Raises ``LeaseRefusedError`` when the installed commit is wrong.
        """

        blockers: tuple[Blocker, ...] = ()
        stop_requested = False

        def change(found: FleetRecord, now: datetime) -> _Change | None:
            nonlocal blockers, stop_requested
            blockers = ()
            record = self._without_dead(found, now, keep=job.job_id)
            own = record.find(job.job_id)
            stop_requested = own is not None and own.stop_requested
            if own is not None and own.started_at is not None:
                return _Change(record.replacing(_checked_in(own, now)), "start again")
            blockers = find_blockers(
                record,
                job,
                self._leases,
                now=now,
                suspected_dead=lambda other: self._suspected_dead(other, now),
            )
            if stop_requested:
                return None
            if not blockers:
                blockers = other_blockers()
            label = f"{job.holder} {job.job_id} ({', '.join(job.machines)})"
            if not blockers:
                _require_commit(record, job, needs_commit)
                started = _checked_in(own or job, now).model_copy(
                    update={"started_at": now}
                )
                record = record.without([job.job_id])
                return _Change(
                    record.model_copy(update={"running": (*record.running, started)}),
                    f"start {label}",
                )
            if join_line and own is None:
                waiting = (*record.waiting, _checked_in(job, now))
                return _Change(
                    record.model_copy(update={"waiting": waiting}), f"wait {label}"
                )
            # An elapsed time below zero means this host's clock was set back.
            elapsed_s = (now - own.checked_in_at).total_seconds() if own else 0.0
            if own is not None and not 0 <= elapsed_s < self._timings.check_in_s:
                return _Change(
                    record.replacing(_checked_in(own, now)), _CHECK_IN_SUBJECT
                )
            return None

        _, prepared_at = self._transact(change)
        return StartAttempt(
            started=not blockers and not stop_requested,
            blockers=blockers,
            stop_requested=stop_requested,
            confirmed_at=prepared_at,
        )

    def check_in(self, job_id: str) -> StartAttempt:
        """Prove that a running job is alive. Raises ``LeaseLostError`` if it is gone."""

        def change(found: FleetRecord, now: datetime) -> _Change:
            own = found.find(job_id)
            if own is None:
                raise LeaseLostError(f"job {job_id} is no longer in the lease record")
            record = self._without_dead(found, now, keep=job_id)
            return _Change(record.replacing(_checked_in(own, now)), _CHECK_IN_SUBJECT)

        record, prepared_at = self._transact(change)
        own = record.find(job_id)
        return StartAttempt(
            started=True,
            stop_requested=own is not None and own.stop_requested,
            confirmed_at=prepared_at,
        )

    def release(self, job_id: str, *, attempts: int = 3) -> bool:
        """Remove a job. Returns False if somebody had already removed it.

        Tries more than once, because the alternative is that others wait for
        the lease to run out. An entry that is missing after one of our own attempts
        failed was removed by that attempt.
        """

        attempted = False
        was_present = False

        def change(record: FleetRecord, _now: datetime) -> _Change | None:
            nonlocal attempted, was_present
            if record.find(job_id) is None:
                was_present = attempted
                return None
            attempted = was_present = True
            return _Change(record.without([job_id]), f"finish {job_id}")

        for attempts_left in reversed(range(attempts)):
            try:
                self._transact(change)
                break
            except CoordinationUnavailableError:
                if attempts_left == 0:
                    raise
                time.sleep(self._timings.poll_s)
        return was_present

    def request_stop(self, job_id: str, *, force: bool) -> str:
        """Ask a job to stop, or end a reservation. Returns what will happen."""

        outcome = ""

        def change(record: FleetRecord, _now: datetime) -> _Change:
            nonlocal outcome
            job = record.find(job_id)
            if job is None:
                raise LeaseRefusedError(f"there is no job {job_id}")
            if job.holder != self._config.holder and not force:
                raise LeaseRefusedError(
                    f"job {job_id} belongs to {job.holder}; use --force to stop it"
                )
            if job.reserved_until is not None:
                outcome = f"reservation {job_id} ended"
                return _Change(record.without([job_id]), f"end reservation {job_id}")
            outcome = (
                f"asked job {job_id} to stop; it sees this at its next check-in, "
                f"within about {self._timings.check_in_s:.0f} s"
            )
            stopping = job.model_copy(update={"stop_requested": True})
            return _Change(record.replacing(stopping), f"ask {job_id} to stop")

        self._transact(change)
        return outcome

    def record_installed(
        self, machine: str, commit: str, *, why: str, job_id: str
    ) -> None:
        """Note what is installed on a machine that ``job_id`` holds exclusively."""

        installed = normalize_commit(commit)
        if machine not in self._leases.machines:
            raise LeaseRefusedError(f"unknown machine {machine}")

        def change(record: FleetRecord, now: datetime) -> _Change:
            job = record.find(job_id)
            if (
                job is None
                or job.started_at is None
                or job.mode != "exclusive"
                or machine not in job.machines
            ):
                raise LeaseRefusedError(
                    f"job {job_id} has no exclusive lease on {machine}; record an "
                    "installation from inside `fleet run --mode exclusive`"
                )
            note = InstalledNote(
                commit=installed, holder=self._config.holder, at=now, why=why
            )
            return _Change(
                record.model_copy(
                    update={"installed": {**record.installed, machine: note}}
                ),
                f"installed {installed[:12]} on {machine}",
            )

        self._transact(change)

    def overlapping(
        self, machines: frozenset[str], *, ignore_job: str | None
    ) -> str | None:
        """Describe live leases on any of ``machines``, for the segment commands.

        Blocks for up to ``takeover_watch_s`` while every lease in the way only
        looks dead, because its timestamp alone does not prove that it is.
        """

        while True:
            record = self.read()
            now = datetime.now(UTC)
            found = [
                job
                for job in record.running
                if machines.intersection(job.machines)
                and job.job_id != ignore_job
                and not self._is_dead(job, now)
            ]
            if not all(self._suspected_dead(job, now) for job in found):
                return "; ".join(job.describe(now) for job in found)
            if not found:
                return None
            time.sleep(self._timings.poll_s)


def _checked_in(job: LeaseJob, now: datetime) -> LeaseJob:
    return job.model_copy(update={"checked_in_at": now, "check_ins": job.check_ins + 1})


def _require_commit(
    record: FleetRecord, job: LeaseJob, needs_commit: str | None
) -> None:
    if needs_commit is None:
        return
    wrong = [
        f"{name} has {note.commit[:12] if note else 'nothing recorded'}"
        for name in job.machines
        if (note := record.installed.get(name)) is None
        or not same_commit(note.commit, needs_commit)
    ]
    if wrong:
        raise LeaseRefusedError(
            f"needs commit {needs_commit[:12]}, but {'; '.join(wrong)}"
        )
