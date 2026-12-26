"""Tests for per-machine leases and ``fleet run``.

They use real git against local bare repositories, and real processes where a
process matters: supervisors are killed, frozen, interrupted and cut off from
the remote. Intervals are shortened from minutes to seconds. The slow scenarios
are independent of each other, so they all run at once and each test only waits
for its own.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from skulk_test_harness import cli, fleet_run, machine_leases
from skulk_test_harness.fleet_lock import FleetLockStore
from skulk_test_harness.fleet_run import EXIT_LEASE_LOST, EXIT_NOT_STARTED
from skulk_test_harness.git_command import run_git
from skulk_test_harness.machine_leases import (
    CoordinationUnavailableError,
    FleetRecord,
    JobMode,
    LeaseJob,
    LeaseLostError,
    LeaseRefusedError,
    LeaseTimings,
    MachineLeaseStore,
    StartAttempt,
    new_job,
)
from skulk_test_harness.models import FleetLock, FleetMachine, MachineLeases

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None, reason="git is required for lease tests"
)

FAST = LeaseTimings(
    check_in_s=0.8,
    dead_after_s=12.0,
    stop_margin_s=5.0,
    kill_grace_s=1.0,
    takeover_watch_s=2.0,
    poll_s=0.3,
)
MACHINES = MachineLeases(
    machines={
        "machine-a": FleetMachine(memory_gb=100, critical=True),
        "machine-b": FleetMachine(memory_gb=100),
        "machine-c": FleetMachine(memory_gb=50),
    },
    legacy_segments={"left": ("machine-a",), "right": ("machine-b", "machine-c")},
)
COMMIT = "0123456789abcdef0123456789abcdef01234567"

# The real command line with the short intervals put in place first.
_DRIVER = f"""
from skulk_test_harness import cli, fleet_run
from skulk_test_harness.machine_leases import LeaseTimings
fleet_run.TIMINGS = {FAST!r}
cli.app()
"""

# The same supervisor without the command line, which takes long to import.
_SUPERVISOR = f"""
import json, sys
from skulk_test_harness.fleet_run import JobSupervisor
from skulk_test_harness.machine_leases import LeaseTimings, new_job
from skulk_test_harness.models import FleetLock
lock = FleetLock.model_validate_json(sys.argv[1])
job = new_job(
    lock.machine_leases, holder=lock.holder, host="host", purpose="testing",
    mode="exclusive", machines=sys.argv[2],
)
supervisor = JobSupervisor(
    lock, job, timings={FAST!r}, wait_s=json.loads(sys.argv[3]),
    say=lambda text: print(text, file=sys.stderr, flush=True),
)
sys.exit(supervisor.run(sys.argv[4:]))
"""


class Fleet:
    """One coordination repository, and operators that use it."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.remote = directory / "remote.git"
        seed = directory / "seed"
        run_git("init", "--quiet", "--bare", str(self.remote))
        run_git("init", "--quiet", str(seed))
        (seed / "README").write_text("coordination\n")
        run_git("add", "-A", cwd=seed)
        run_git(
            "-c", "user.name=t", "-c", "user.email=t@example.com",
            "commit", "--quiet", "-m", "seed", cwd=seed,
        )  # fmt: skip
        run_git("push", "--quiet", str(self.remote), "HEAD:refs/heads/main", cwd=seed)

    def lock(self, holder: str, *, owner: bool = False) -> FleetLock:
        return FleetLock(
            remote=str(self.remote),
            holder=holder,
            cache_dir=self.directory / holder / "clone",
            machine_leases=MACHINES.model_copy(update={"owner": owner}),
        )

    def store(self, holder: str = "watcher") -> MachineLeaseStore:
        return MachineLeaseStore(self.lock(holder), FAST)

    def config(self, holder: str, *, owner: bool = False) -> Path:
        path = self.directory / f"{holder}.yaml"
        # JSON is YAML, and pydantic already knows how to write it.
        lock = self.lock(holder, owner=owner).model_dump_json()
        path.write_text(f'{{"fleet_lock": {lock}}}')
        return path

    def fleet(
        self, holder: str, *arguments: str, owner: bool = False
    ) -> subprocess.Popen[str]:
        """Start ``skulk-harness fleet`` as its own process."""

        verb, *rest = arguments
        config = str(self.config(holder, owner=owner))
        return _start(["-c", _DRIVER, "fleet", verb, "--config", config, *rest])

    def supervise(
        self,
        holder: str,
        *command: str,
        machine: str = "machine-b",
        wait_s: float | None = None,
    ) -> subprocess.Popen[str]:
        """Start an exclusive job, as ``fleet run`` does."""

        lock = self.lock(holder).model_dump_json()
        return _start(["-c", _SUPERVISOR, lock, machine, json.dumps(wait_s), *command])

    def run(self, holder: str, *arguments: str) -> subprocess.Popen[str]:
        """Start an exclusive ``fleet run`` on machine-b through the command line."""

        return self.fleet(
            holder, "run", "--machines", "machine-b", "--mode", "exclusive", *arguments
        )

    def wait_for(self, condition: Callable[[FleetRecord], bool]) -> FleetRecord:
        store = self.store()
        return _eventually(
            lambda: record if condition(record := store.read()) else None
        )

    def running(self) -> LeaseJob:
        return self.wait_for(lambda record: len(record.running) == 1).running[0]


def _start(arguments: list[str]) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, *arguments],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _eventually[T](probe: Callable[[], T | None], timeout_s: float = 25.0) -> T:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if (value := probe()) is not None:
            return value
        time.sleep(0.05)
    raise AssertionError("condition never became true")


def _finish(process: subprocess.Popen[str]) -> tuple[int, str, str]:
    output, errors = process.communicate(timeout=40)
    return process.returncode, output, errors


def _beating(file: Path) -> list[str]:
    """A command that appends to ``file`` for as long as it is alive."""

    return ["sh", "-c", f"while :; do echo x >> '{file}'; sleep 0.2; done"]


def _is_still(file: Path) -> bool:
    size = file.stat().st_size
    time.sleep(0.6)
    return file.stat().st_size == size


def _job(
    holder: str = "a",
    machines: str = "machine-b",
    mode: JobMode = "exclusive",
    memory_gb: float | None = None,
) -> LeaseJob:
    return new_job(
        MACHINES,
        holder=holder,
        host="host",
        purpose="testing",
        mode=mode,
        machines=machines,
        memory_gb=memory_gb,
    )


def _try(
    store: MachineLeaseStore, job: LeaseJob, *, wait: bool = False
) -> StartAttempt:
    return store.try_start(
        job, join_line=wait, needs_commit=None, other_blockers=lambda: ()
    )


@pytest.fixture
def fleet(tmp_path: Path) -> Fleet:
    return Fleet(tmp_path)


# --- scenarios with real processes -------------------------------------------


def two_processes_race_for_one_machine(fleet: Fleet) -> None:
    racers = [fleet.supervise(name, "sleep", "4") for name in ("a", "b", "c")]
    results = [_finish(racer) for racer in racers]
    assert sorted(code for code, _, _ in results) == [0, 75, 75], results
    refusal = next(errors for code, _, errors in results if code == 75)
    assert "machine-b held by" in refusal
    assert "for 'testing'" in refusal
    assert "since 20" in refusal


def waiters_take_turns_without_overlap(fleet: Fleet) -> None:
    # mkdir fails if another command is inside, so overlap gives a nonzero exit.
    critical = (
        f"mkdir '{fleet.directory}/in' && sleep 0.4 && rmdir '{fleet.directory}/in'"
    )
    jobs = [
        fleet.supervise(name, "sh", "-c", critical, wait_s=60)
        for name in ("a", "b", "c")
    ]
    assert [_finish(job)[0] for job in jobs] == [0, 0, 0]
    assert fleet.store().read().running == ()


def killed_supervisor_stops_its_command_and_expires(fleet: Fleet) -> None:
    beat = fleet.directory / "beat"
    victim = fleet.supervise("a", *_beating(beat))
    fleet.running()
    _eventually(lambda: beat.exists() or None)
    victim.kill()
    victim.wait()
    killed_at = time.monotonic()
    assert not _try(fleet.store(), _job("b")).started
    # The guard ends the command long before others may have the machine.
    assert _eventually(lambda: _is_still(beat) or None, timeout_s=5)
    assert time.monotonic() - killed_at < FAST.dead_after_s
    code, _, errors = _finish(fleet.supervise("b", "true", wait_s=60))
    assert code == 0, errors
    assert time.monotonic() - killed_at > FAST.dead_after_s - FAST.check_in_s - 1


def frozen_supervisor_loses_its_command(fleet: Fleet) -> None:
    beat = fleet.directory / "beat"
    frozen = fleet.supervise("a", *_beating(beat))
    fleet.running()
    _eventually(lambda: beat.exists() or None)
    frozen.send_signal(signal.SIGSTOP)
    frozen_at = time.monotonic()
    try:
        _eventually(lambda: _is_still(beat) or None, timeout_s=FAST.dead_after_s)
        assert time.monotonic() - frozen_at < FAST.dead_after_s
    finally:
        frozen.send_signal(signal.SIGCONT)
    assert _finish(frozen)[0] != 0


def losing_the_lease_stops_the_command(fleet: Fleet) -> None:
    beat = fleet.directory / "beat"
    loser = fleet.supervise("a", *_beating(beat))
    job = fleet.running()
    assert fleet.store().release(job.job_id)
    code, _, errors = _finish(loser)
    assert code == EXIT_LEASE_LOST
    assert "LEASE LOST" in errors
    assert _is_still(beat)


def signals_release_and_reach_the_command(fleet: Fleet) -> None:
    for number, machine in (
        (signal.SIGINT, "machine-b"),
        (signal.SIGTERM, "machine-c"),
    ):
        ready = fleet.directory / machine
        script = f"trap 'exit 7' INT TERM; touch '{ready}'; while :; do sleep 0.1; done"
        job = fleet.supervise("a", "sh", "-c", script, machine=machine)
        _eventually(lambda ready=ready: ready.exists() or None)
        job.send_signal(number)
        code, _, errors = _finish(job)
        assert code == 7, errors
        assert fleet.store().read().running == ()


def stubborn_command_is_killed(fleet: Fleet) -> None:
    ready = fleet.directory / "ready"
    script = f"trap '' TERM; touch '{ready}'; while :; do sleep 0.1; done"
    job = fleet.supervise("a", "sh", "-c", script)
    _eventually(lambda: ready.exists() or None)
    job.terminate()
    assert _finish(job)[0] == 128 + signal.SIGKILL
    assert fleet.store().read().running == ()


def output_and_failure_pass_through(fleet: Fleet) -> None:
    code, output, errors = _finish(
        fleet.run("a", "--", "sh", "-c", "echo out; echo err >&2; exit 42")
    )
    assert (code, output) == (42, "out\n")
    assert "err\n" in errors
    assert _finish(fleet.supervise("a", "no-such-program-here"))[0] == 127
    assert fleet.store().read().running == ()


def leftovers_of_a_finished_command_are_stopped(fleet: Fleet) -> None:
    beat = fleet.directory / "beat"
    loop = _beating(beat)[-1]
    job = fleet.supervise("a", "sh", "-c", f"({loop}) >/dev/null 2>&1 & sleep 0.5")
    assert _finish(job)[0] == 0
    assert _is_still(beat)


def detached_job_survives_shows_and_stops(fleet: Fleet) -> None:
    beat = fleet.directory / "beat"
    starter = fleet.run(
        "a", "--detach", "--purpose", "long soak", "--", *_beating(beat)
    )
    code, output, errors = _finish(starter)
    assert code == 0, errors
    job_id = output.strip()
    shown = fleet.running()
    assert (shown.job_id, shown.purpose) == (job_id, "long soak")
    with pytest.raises(LeaseRefusedError, match="belongs to a"):
        fleet.store("b").request_stop(job_id, force=False)
    assert not _is_still(beat)
    assert _finish(fleet.run("b", "--detach", "--", "true"))[0] == EXIT_NOT_STARTED
    code, _, errors = _finish(fleet.fleet("a", "stop", job_id))
    assert code == 0, errors
    fleet.wait_for(lambda record: not record.running)
    assert _is_still(beat)
    log = fleet_run.job_log_path(fleet.lock("a"), job_id)
    assert log.stat().st_mode & 0o077 == 0
    _eventually(lambda: "finished with exit code 143" in log.read_text() or None)


def short_outage_is_survived(fleet: Fleet) -> None:
    job = fleet.supervise("a", "sleep", "4")
    fleet.running()
    hidden = fleet.remote.rename(fleet.directory / "away.git")
    time.sleep(1.5)
    hidden.rename(fleet.remote)
    code, _, errors = _finish(job)
    assert code == 0, errors
    assert "trying again" in errors
    assert fleet.store().read().running == ()


def long_outage_stops_the_command_in_time(fleet: Fleet) -> None:
    beat = fleet.directory / "beat"
    job = fleet.supervise("a", *_beating(beat))
    fleet.running()
    _eventually(lambda: beat.exists() or None)
    away = fleet.remote.rename(fleet.directory / "away.git")
    cut_at = time.monotonic()
    code, _, errors = _finish(job)
    assert code == EXIT_LEASE_LOST
    assert "no check-in was confirmed" in errors
    assert _is_still(beat)
    assert time.monotonic() - cut_at < FAST.dead_after_s
    # Nobody could have been told, and the record still says so.
    away.rename(fleet.remote)
    assert len(fleet.store().read().running) == 1


def unreachable_remote_refuses_to_start(fleet: Fleet) -> None:
    fleet.remote.rename(fleet.directory / "away.git")
    marker = fleet.directory / "ran"
    code, _, errors = _finish(fleet.supervise("a", "touch", str(marker)))
    assert code == EXIT_NOT_STARTED
    assert "cannot reach the lease record" in errors
    assert not marker.exists()


def installing_from_inside_a_job(fleet: Fleet) -> None:
    note = [sys.executable, "-c", _DRIVER, "fleet", "installed", "machine-b"]
    note += [COMMIT, "--why", "trying a fix", "--config", str(fleet.config("a"))]
    assert _finish(fleet.run("a", "--", *note))[0] == 0
    store = fleet.store()
    installed = store.read().installed["machine-b"]
    assert (installed.commit, installed.holder, installed.why) == (
        COMMIT, "a", "trying a fix",
    )  # fmt: skip
    code, _, errors = _finish(fleet.run("b", "--needs-commit", "f" * 40, "--", "true"))
    assert code == EXIT_NOT_STARTED
    assert "machine-b has 0123456789ab" in errors
    job = _job("b", "machine-b,machine-c")
    with pytest.raises(LeaseRefusedError, match="machine-c has nothing recorded"):
        store.try_start(
            job, join_line=False, needs_commit=COMMIT, other_blockers=lambda: ()
        )
    assert store.try_start(
        _job("b"), join_line=False, needs_commit=COMMIT[:9], other_blockers=lambda: ()
    ).started


def waiting_gives_up_and_can_be_stopped(fleet: Fleet) -> None:
    store = fleet.store("z")
    until = datetime.now(UTC) + timedelta(hours=1)
    reserved = _job("z").model_copy(update={"reserved_until": until})
    assert _try(store, reserved).started
    impatient = fleet.run("a", "--wait", "0.02", "--", "true")
    code, _, errors = _finish(impatient)
    assert code == EXIT_NOT_STARTED
    assert "gave up waiting" in errors
    patient = fleet.run("a", "--wait", "--", "true")
    record = fleet.wait_for(lambda record: len(record.waiting) == 1)
    store.request_stop(record.waiting[0].job_id, force=True)
    assert _finish(patient)[0] == EXIT_NOT_STARTED
    assert store.read().waiting == ()


# --- who may start -----------------------------------------------------------


def jobs_share_while_memory_fits(fleet: Fleet) -> None:
    store = fleet.store()
    assert _try(store, _job("a", "machine-b,machine-c", "test", 30)).started
    assert _try(store, _job("b", "machine-b", "test", 70)).started
    refused = _try(store, _job("c", "machine-b", "test", 1))
    assert not refused.started
    assert "0 of 100 GB free" in refused.blockers[0].message
    # machine-c still has room for 20, but not for 21.
    assert not _try(store, _job("c", "machine-c", "test", 21)).started
    assert _try(store, _job("c", "machine-c", "test", 20)).started


def exclusive_and_shared_exclude_each_other(fleet: Fleet) -> None:
    store = fleet.store()
    shared = _job("a", "machine-b", "test", 1)
    assert _try(store, shared).started
    assert not _try(store, _job("b")).started
    assert _try(store, _job("b", "machine-c")).started
    assert store.release(shared.job_id)
    assert _try(store, _job("b")).started
    assert not _try(store, shared).started


def several_machines_are_taken_together_or_not_at_all(fleet: Fleet) -> None:
    store = fleet.store()
    assert _try(store, _job("a", "machine-c")).started
    assert not _try(store, _job("b", "all")).started
    assert [job.holder for job in store.read().running] == ["a"]


def line_order_and_overtaking(fleet: Fleet) -> None:
    store = fleet.store()
    holder = _job("a", "machine-b")
    first = _job("b", "machine-b,machine-c")
    second = _job("c", "machine-c")
    assert _try(store, holder).started
    assert not _try(store, first, wait=True).started
    # machine-c is free, but the first in line wants it.
    blocked = _try(store, second, wait=True)
    assert not blocked.started
    assert "wanted earlier by b" in blocked.blockers[0].message
    # A newcomer that does not queue may not slip past either.
    assert not _try(store, _job("d", "machine-c", "test", 1)).started
    # machine-a is wanted by nobody ahead, so using it delays no one.
    assert _try(store, _job("d", "machine-a", "test", 1), wait=True).started
    store.release(holder.job_id)
    assert not _try(store, second, wait=True).started
    assert _try(store, first, wait=True).started
    assert not _try(store, second, wait=True).started
    store.release(first.job_id)
    assert _try(store, second, wait=True).started
    assert store.read().waiting == ()


def dead_waiter_drops_out(fleet: Fleet) -> None:
    store = fleet.store()
    holder = _job("a")
    assert _try(store, holder).started
    assert not _try(store, _job("dead"), wait=True).started
    store.release(holder.job_id)
    newcomer = _job("b")
    assert not _try(store, newcomer).started

    def advance() -> bool | None:
        return _try(store, newcomer).started or None

    assert _eventually(advance)
    assert store.read().waiting == ()


@pytest.mark.parametrize(
    ("machines", "mode", "memory_gb", "message"),
    [
        ("machine-x", "exclusive", None, "unknown machine"),
        ("all,machine-b", "exclusive", None, "unknown machine"),
        ("", "exclusive", None, "unknown machine"),
        ("machine-b", "test", None, "needs --memory-gb"),
        ("machine-b,machine-c", "test", 60.0, "never fit on machine-c"),
        ("machine-a", "exclusive", None, "must be for --machines all"),
    ],
)
def test_impossible_requests_are_refused(
    machines: str, mode: JobMode, memory_gb: float | None, message: str
) -> None:
    with pytest.raises(LeaseRefusedError, match=message):
        _job("a", machines, mode, memory_gb)


def test_critical_machine_allows_all_and_shared_use() -> None:
    assert _job(machines="all").machines == ("machine-a", "machine-b", "machine-c")
    assert _job(machines="machine-a", mode="test", memory_gb=1).machines == (
        "machine-a",
    )


# --- clocks ------------------------------------------------------------------


def _pretend_clock(
    store: MachineLeaseStore, job: LeaseJob, *, offset: timedelta, check_ins: int
) -> None:
    """Write a check-in as a host whose clock is off by ``offset`` would."""

    stamped = job.model_copy(
        update={
            "started_at": job.requested_at,
            "checked_in_at": datetime.now(UTC) + offset,
            "check_ins": check_ins,
        }
    )

    def change(record: FleetRecord, _now: datetime) -> machine_leases._Change:  # pyright: ignore[reportPrivateUsage]
        return machine_leases._Change(  # pyright: ignore[reportPrivateUsage]
            record.model_copy(update={"running": (stamped,)}), "test"
        )

    store._transact(change)  # pyright: ignore[reportPrivateUsage]


def slow_clock_does_not_cost_a_live_job_its_lease(fleet: Fleet) -> None:
    owner, taker = fleet.store("a"), fleet.store("b")
    job = _job("a")
    until = time.monotonic() + FAST.takeover_watch_s * 2
    check_ins = 0
    while time.monotonic() < until:
        check_ins += 1
        _pretend_clock(owner, job, offset=timedelta(hours=-3), check_ins=check_ins)
        attempt = _try(taker, _job("b"))
        assert not attempt.started
        # A no-wait taker watches at first, and gives up once it sees life.
        assert attempt.blockers[0].suspected_dead == (check_ins == 1)
        time.sleep(0.2)


def fast_clock_does_not_hold_a_dead_job_for_ever(fleet: Fleet) -> None:
    owner, taker = fleet.store("a"), fleet.store("b")
    _pretend_clock(owner, _job("a"), offset=timedelta(days=365), check_ins=1)
    successor = _job("b")
    started_at = time.monotonic()
    _eventually(lambda: _try(taker, successor).started or None)
    assert time.monotonic() - started_at >= FAST.dead_after_s


def test_production_intervals_leave_room() -> None:
    timings = LeaseTimings()
    assert timings.dead_after_s == 600
    assert timings.check_in_s == 120
    assert timings.takeover_watch_s > timings.check_in_s
    # Stopped, killed, and two minutes left for clocks that disagree.
    assert timings.stop_after_s + timings.kill_grace_s <= timings.dead_after_s - 120


# --- git -----------------------------------------------------------------------


def history_grows_with_events_not_with_check_ins(fleet: Fleet) -> None:
    store = fleet.store()
    job = _job()
    assert _try(store, job).started
    for _ in range(6):
        store.check_in(job.job_id)
    assert store.read().running[0].check_ins == 7
    store.release(job.job_id)
    log = run_git("log", "--format=%s", "fleet-leases", cwd=fleet.remote).stdout
    subjects = [line.split()[1] for line in log.splitlines()]
    assert subjects == ["finish", "check", "start"]
    main = run_git("rev-list", "--count", "main", cwd=fleet.remote).stdout
    assert main.strip() == "1"


def test_push_whose_answer_is_lost_is_neither_won_nor_lost(
    fleet: Fleet, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = fleet.store()
    job = _job()
    silent = True

    def push_without_answer(
        *arguments: str,
        cwd: Path | None = None,
        check: bool = True,
        input_text: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        nonlocal silent
        result = run_git(*arguments, cwd=cwd, check=check, input_text=input_text)
        if arguments[0] == "push" and silent:
            silent = False
            raise subprocess.TimeoutExpired("git push", 30)
        return result

    monkeypatch.setattr(machine_leases, "run_git", push_without_answer)
    with pytest.raises(CoordinationUnavailableError):
        _try(store, job)
    assert _try(store, job).started
    assert len(store.read().running) == 1
    silent = True
    # The release landed unheard; finding the entry gone is not a lost lease.
    assert store.release(job.job_id)
    assert not store.release(job.job_id)
    with pytest.raises(LeaseLostError):
        store.check_in(job.job_id)


def outage_says_nothing_about_leases(fleet: Fleet) -> None:
    store = fleet.store()
    job = _job()
    assert _try(store, job).started
    away = fleet.remote.rename(fleet.directory / "away.git")
    for operation in (
        store.read,
        lambda: store.check_in(job.job_id),
        lambda: _try(store, _job("b")),
    ):
        with pytest.raises(CoordinationUnavailableError):
            operation()
    away.rename(fleet.remote)
    store.check_in(job.job_id)


def refused_push_is_reported_not_retried_as_a_race(fleet: Fleet) -> None:
    hook = fleet.remote / "hooks" / "pre-receive"
    hook.write_text("#!/bin/sh\necho branch is protected >&2\nexit 1\n")
    hook.chmod(0o755)
    with pytest.raises(CoordinationUnavailableError, match="branch is protected"):
        _try(fleet.store(), _job())


def foreign_or_unreadable_branch_is_left_alone(fleet: Fleet) -> None:
    run_git("branch", "fleet-leases", "main", cwd=fleet.remote)
    with pytest.raises(CoordinationUnavailableError, match="not a lease branch"):
        _try(fleet.store(), _job())
    tips = run_git("rev-parse", "main", "fleet-leases", cwd=fleet.remote).stdout.split()
    assert tips[0] == tips[1]


def test_fields_from_a_newer_harness_survive() -> None:
    text = _job().model_copy(update={"check_ins": 1}).model_dump_json()
    newer = json.dumps(
        {"schema": 1, "running": [{**json.loads(text), "colour": "red"}]}
    )
    record = FleetRecord.model_validate_json(newer)
    rewritten = record.replacing(record.running[0].model_copy(update={"check_ins": 2}))
    assert json.loads(rewritten.model_dump_json(by_alias=True))["running"][0][
        "colour"
    ] == ("red")


def test_lease_branch_must_not_be_the_segment_lease_branch() -> None:
    with pytest.raises(ValidationError, match="must differ"):
        FleetLock(
            remote="r",
            holder="a",
            branch="main",
            machine_leases=MACHINES.model_copy(update={"branch": "main"}),
        )
    with pytest.raises(ValidationError, match="unknown machines"):
        MachineLeases(machines=MACHINES.machines, legacy_segments={"x": ("nope",)})


# --- segment leases from `fleet acquire` ----------------------------------------


def _acquire(fleet: Fleet, holder: str, job: LeaseJob) -> int | None:
    return fleet_run.JobSupervisor(
        fleet.lock(holder), job, timings=FAST, say=lambda _message: None
    ).acquire()


def segment_lease_blocks_its_machines(fleet: Fleet) -> None:
    segment = FleetLockStore(fleet.lock("a"), segment="right")
    assert segment.acquire(branch="feature", host="h").ok
    assert _acquire(fleet, "b", _job("b")) == EXIT_NOT_STARTED
    # The same operator's own segment lease counts as well.
    assert _acquire(fleet, "a", _job("a")) == EXIT_NOT_STARTED
    elsewhere = _job("b", "machine-a", "test", 1)
    assert _acquire(fleet, "b", elsewhere) is None
    assert segment.release().ok
    assert _acquire(fleet, "b", _job("b")) is None


def unlisted_segment_counts_as_every_machine(fleet: Fleet) -> None:
    whole = FleetLockStore(fleet.lock("a"))
    assert whole.acquire(branch="feature", host="h").ok
    assert _acquire(fleet, "b", _job("b", "machine-c")) == EXIT_NOT_STARTED


def test_machine_lease_blocks_overlapping_segments(
    fleet: Fleet, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SKULK_FLEET_JOB", raising=False)
    store = fleet.store("a")
    job = _job("a")
    assert _try(store, job).started
    overlapping = FleetLockStore(fleet.lock("b"), segment="right")
    refused = overlapping.acquire(branch="feature", host="h")
    assert not refused.ok
    assert job.job_id in refused.message
    assert overlapping.read().state == "free"
    assert (
        FleetLockStore(fleet.lock("b"), segment="left")
        .acquire(branch="feature", host="h")
        .ok
    )
    # A command inside the job may take the segment lease of its own machines.
    monkeypatch.setenv("SKULK_FLEET_JOB", job.job_id)
    assert overlapping.acquire(branch="feature", host="h").ok


def segment_command_watches_a_job_that_only_looks_dead(fleet: Fleet) -> None:
    owner, job = fleet.store("a"), _job("a")
    segment = FleetLockStore(fleet.lock("b"), segment="right")
    segment._machine_store = fleet.store("b")  # pyright: ignore[reportPrivateUsage]
    slow = timedelta(hours=-3)
    _pretend_clock(owner, job, offset=slow, check_ins=1)
    with ThreadPoolExecutor(max_workers=1) as pool:
        claim = pool.submit(segment.acquire, branch="feature", host="h")
        time.sleep(FAST.check_in_s)
        _pretend_clock(owner, job, offset=slow, check_ins=2)
        assert not claim.result().ok
    # Nothing moves any more, so a new look finds the job dead and takes over.
    segment._machine_store = fleet.store("b")  # pyright: ignore[reportPrivateUsage]
    assert segment.acquire(branch="feature", host="h").ok


def expired_segment_lease_cannot_be_revived_over_a_job(fleet: Fleet) -> None:
    segment = FleetLockStore(fleet.lock("a"), segment="right")
    assert segment.acquire(branch="feature", host="h", ttl_s=-1).ok
    assert _try(fleet.store("b"), _job("b")).started
    assert not segment.extend(ttl_s=600).ok
    assert segment.read().state == "free"


def test_segment_claim_that_cannot_be_checked_is_given_back(
    fleet: Fleet, monkeypatch: pytest.MonkeyPatch
) -> None:
    segment = FleetLockStore(fleet.lock("a"), segment="right")
    answers: list[None] = [None]  # The first look succeeds, the second does not.

    def look() -> None:
        if not answers:
            raise CoordinationUnavailableError("no answer")
        return answers.pop()

    monkeypatch.setattr(segment, "_machine_lease_conflict", look)
    with pytest.raises(CoordinationUnavailableError):
        segment.acquire(branch="feature", host="h")
    assert segment.read().state == "free"


def test_simultaneous_segment_claim_is_noticed_after_starting(
    fleet: Fleet, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The segment lease lands between our check and our write."""

    looks = 0
    real = fleet_run.segment_blockers

    def look(*arguments: object) -> tuple[machine_leases.Blocker, ...]:
        nonlocal looks
        looks += 1
        if looks == 1:
            return ()
        return real(*arguments)  # pyright: ignore[reportArgumentType]

    segment = FleetLockStore(
        fleet.lock("a").model_copy(update={"machine_leases": None}), segment="right"
    )
    assert segment.acquire(branch="feature", host="h").ok
    monkeypatch.setattr(fleet_run, "segment_blockers", look)
    assert _acquire(fleet, "b", _job("b")) == EXIT_NOT_STARTED
    assert looks >= 2
    assert fleet.store().read().running == ()


# --- commands ------------------------------------------------------------------


def reservation_ends_at_its_time(fleet: Fleet) -> None:
    store = fleet.store()
    ending = _job("o").model_copy(
        update={"reserved_until": datetime.now(UTC) + timedelta(seconds=1)}
    )
    assert _try(store, ending).started
    assert not _try(store, _job("a")).started
    time.sleep(1.1)
    assert _try(store, _job("a")).started


def installed_needs_an_exclusive_lease_on_that_machine(fleet: Fleet) -> None:
    store = fleet.store("a")
    shared = _job("a", "machine-b", "test", 1)
    exclusive = _job("a", "machine-c")
    assert _try(store, shared).started
    assert _try(store, exclusive).started
    for machine, job_id in (
        ("machine-b", shared.job_id),
        ("machine-b", exclusive.job_id),
        ("machine-c", "nobody"),
    ):
        with pytest.raises(LeaseRefusedError):
            store.record_installed(machine, COMMIT, why="x", job_id=job_id)
    with pytest.raises(LeaseRefusedError, match="not a commit"):
        store.record_installed("machine-c", "main", why="x", job_id=exclusive.job_id)
    store.record_installed("machine-c", COMMIT, why="x", job_id=exclusive.job_id)


def test_commands_need_the_new_section(tmp_path: Path) -> None:
    config = tmp_path / "old.yaml"
    config.write_text("fleet_lock:\n  remote: unused\n  holder: a\n")
    result = CliRunner().invoke(
        cli.app, ["fleet", "stop", "someone", "--config", str(config)]
    )
    assert result.exit_code == 2


# The longest first, so that nothing is left waiting for it at the end.
SCENARIOS: tuple[Callable[[Fleet], None], ...] = (
    detached_job_survives_shows_and_stops,
    two_processes_race_for_one_machine,
    waiters_take_turns_without_overlap,
    killed_supervisor_stops_its_command_and_expires,
    frozen_supervisor_loses_its_command,
    losing_the_lease_stops_the_command,
    signals_release_and_reach_the_command,
    stubborn_command_is_killed,
    output_and_failure_pass_through,
    leftovers_of_a_finished_command_are_stopped,
    short_outage_is_survived,
    long_outage_stops_the_command_in_time,
    unreachable_remote_refuses_to_start,
    installing_from_inside_a_job,
    waiting_gives_up_and_can_be_stopped,
    expired_segment_lease_cannot_be_revived_over_a_job,
    segment_command_watches_a_job_that_only_looks_dead,
    refused_push_is_reported_not_retried_as_a_race,
    foreign_or_unreadable_branch_is_left_alone,
    several_machines_are_taken_together_or_not_at_all,
    unlisted_segment_counts_as_every_machine,
    jobs_share_while_memory_fits,
    exclusive_and_shared_exclude_each_other,
    line_order_and_overtaking,
    dead_waiter_drops_out,
    slow_clock_does_not_cost_a_live_job_its_lease,
    fast_clock_does_not_hold_a_dead_job_for_ever,
    history_grows_with_events_not_with_check_ins,
    segment_lease_blocks_its_machines,
    reservation_ends_at_its_time,
    outage_says_nothing_about_leases,
    installed_needs_an_exclusive_lease_on_that_machine,
)


def _play(scenario: Callable[[Fleet], None], directory: Path) -> None:
    scenario(Fleet(directory))


@pytest.fixture(scope="module")
def outcomes(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[dict[str, Future[None]]]:
    """Every scenario, started together a few at a time.

    Tests that patch modules must come earlier in this file than any test that
    uses this, because the scenarios use the same modules.
    """

    # Set when this suite itself runs inside `fleet run`.
    os.environ.pop(machine_leases.JOB_ENVIRONMENT_VARIABLE, None)
    with ThreadPoolExecutor(max_workers=max(4, (os.cpu_count() or 4) // 2)) as pool:
        yield {
            scenario.__name__: pool.submit(
                _play, scenario, tmp_path_factory.mktemp(scenario.__name__)
            )
            for scenario in SCENARIOS
        }


def _invoke(fleet: Fleet, holder: str, *arguments: str, owner: bool = False):
    config = str(fleet.config(holder, owner=owner))
    return CliRunner().invoke(cli.app, ["fleet", *arguments, "--config", config])


@pytest.mark.usefixtures("outcomes")
def test_reservation_is_for_the_owner_and_can_be_ended(fleet: Fleet) -> None:
    until = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    request = ("reserve", "--machines", "machine-b", "--until", until)
    assert _invoke(fleet, "a", *request, "--owner").exit_code == 2
    assert _invoke(fleet, "o", *request, owner=True).exit_code == 2
    made = _invoke(fleet, "o", *request, "--owner", owner=True)
    assert made.exit_code == 0, made.output
    store = fleet.store("a")
    assert not _try(store, _job("a")).started
    job_id = store.read().running[0].job_id
    assert _invoke(fleet, "o", "stop", job_id).exit_code == 0
    assert _try(store, _job("a")).started


@pytest.mark.usefixtures("outcomes")
def test_status_shows_machines_jobs_and_line(
    fleet: Fleet, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.console, "_width", 160)
    store = fleet.store("a")
    job = _job("a")
    assert _try(store, job).started
    store.record_installed("machine-b", COMMIT, why="release check", job_id=job.job_id)
    assert not _try(store, _job("b"), wait=True).started
    assert (
        FleetLockStore(fleet.lock("c"), segment="left")
        .acquire(branch="feature", host="h")
        .ok
    )
    shown = _invoke(fleet, "b", "status")
    assert shown.exit_code == 0, shown.output
    for text in (
        "machine-c",
        "free",
        COMMIT[:12],
        "release check",
        "a: testing (exclusive)",
        "segment lease left: c",
        "1. machine-b: b: testing",
    ):
        assert text in shown.output
    status = json.loads(_invoke(fleet, "b", "status", "--json").output)
    assert [entry["job_id"] for entry in status["running"]] == [job.job_id]
    assert status["running"][0]["looks_dead"] is False
    assert status["installed"]["machine-b"]["commit"] == COMMIT
    assert list(status["segment_leases"]) == ["left"]
    assert [entry["holder"] for entry in status["waiting"]] == ["b"]


@pytest.mark.parametrize("name", [scenario.__name__ for scenario in SCENARIOS])
def test_scenario(name: str, outcomes: dict[str, Future[None]]) -> None:
    outcomes[name].result()
