"""Hold a machine lease for exactly as long as one command runs.

The protocol and its invariants are described in ``machine_leases``. This
module is the holder's side of it: get the lease, run the command, keep
checking in, stop the command before the lease could run out, release.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType

from skulk_test_harness import process_group
from skulk_test_harness.fleet_lock import (
    FleetLease,
    FleetLockStore,
    default_cache_dir,
)
from skulk_test_harness.machine_leases import (
    JOB_ENVIRONMENT_VARIABLE,
    Blocker,
    CoordinationUnavailableError,
    LeaseJob,
    LeaseLostError,
    LeaseRefusedError,
    LeaseTimings,
    MachineLeaseStore,
    StartAttempt,
)
from skulk_test_harness.models import FleetLock
from skulk_test_harness.process_group import end_process_group, steady_seconds

EXIT_NOT_STARTED = 75
"""The command never ran: the machines were not available."""

EXIT_LEASE_LOST = 76
"""The command was stopped, or its result is suspect, because the lease ended."""

TIMINGS = LeaseTimings()

_TICK_S = 0.1
_CONTACT_ATTEMPTS = 3


def read_segments(config: FleetLock) -> dict[str, FleetLease]:
    """Every segment lease, live or not, from the older `fleet acquire`."""

    try:
        return FleetLockStore(config).read_every_segment()
    except (subprocess.SubprocessError, OSError, ValueError) as error:
        raise CoordinationUnavailableError(
            f"the segment leases cannot be read: {error}"
        ) from error


def job_log_path(config: FleetLock, job_id: str) -> Path:
    """Where a detached job writes its output, beside the harness's git cache."""

    cache = (config.cache_dir or default_cache_dir()).expanduser()
    return cache.parent / "fleet-jobs" / f"{job_id}.log"


def segment_blockers(config: FleetLock, machines: Sequence[str]) -> tuple[Blocker, ...]:
    """Live segment leases (``fleet acquire``) that cover any of ``machines``."""

    leases = config.machine_leases
    if leases is None:
        return ()
    now = datetime.now(UTC)
    found: list[Blocker] = []
    for segment, lease in read_segments(config).items():
        shared = leases.segment_machines(segment).intersection(machines)
        if shared and lease.is_held(now):
            found.append(
                Blocker(
                    f"{', '.join(sorted(shared))} held by {lease.holder} through "
                    f"segment lease {segment!r} (branch {lease.branch}, since "
                    f"{lease.acquired_at}, expires {lease.expires_at})"
                )
            )
    return tuple(found)


class JobSupervisor:
    """Takes a lease for one job and, for ``run``, supervises its command."""

    def __init__(
        self,
        config: FleetLock,
        job: LeaseJob,
        *,
        timings: LeaseTimings,
        say: Callable[[str], None],
        needs_commit: str | None = None,
        wait_s: float | None = None,
        on_settled: Callable[[], None] = lambda: None,
    ) -> None:
        """``wait_s`` of ``None`` refuses instead of joining the line.

        ``on_settled`` is called once the job holds its lease or a place in the
        line, so that a caller who detached it can stop watching.
        """

        self._config = config
        self._job = job
        self._timings = timings
        self._say = say
        self._needs_commit = needs_commit
        self._wait_s = wait_s
        self._on_settled = on_settled
        self._store = MachineLeaseStore(config, timings)
        self._signal: int | None = None
        self._confirmed_at = 0.0
        self._lost: str | None = None
        self._stop_requested = False
        self._finished = threading.Event()
        self._guard: subprocess.Popen[bytes] | None = None

    # --- getting the lease ----------------------------------------------------

    def _attempt(self) -> StartAttempt:
        """Try once, checking the segment leases before and after the claim."""

        def segments() -> tuple[Blocker, ...]:
            return segment_blockers(self._config, self._job.machines)

        attempt = self._store.try_start(
            self._job,
            join_line=self._wait_s is not None,
            needs_commit=self._needs_commit,
            other_blockers=segments,
        )
        if attempt.started and (late := segments()):
            self._store.release(self._job.job_id)
            return StartAttempt(started=False, blockers=late)
        return attempt

    def acquire(self) -> int | None:
        """Get the lease. Returns ``None`` on success, else an exit code."""

        code = self._acquire()
        if code is not None:
            try:
                self._store.release(self._job.job_id, attempts=1)
            except CoordinationUnavailableError as error:
                self._say(
                    f"could not withdraw the request ({error}); it lapses by itself"
                )
        return code

    def _acquire(self) -> int | None:
        deadline = steady_seconds() + (self._wait_s or 0.0)
        failures = 0
        reasons: tuple[str, ...] = ()
        explained: int | None = None
        while True:
            if self._signal is not None:
                return 128 + self._signal
            refusal: str | None = None
            try:
                attempt = self._attempt()
            except LeaseRefusedError as error:
                self._say(f"REFUSED: {error}")
                return EXIT_NOT_STARTED
            except CoordinationUnavailableError as error:
                failures += 1
                self._say(f"cannot reach the lease record: {error}")
                if self._wait_s is None and failures >= _CONTACT_ATTEMPTS:
                    refusal = "the lease record cannot be reached"
            else:
                failures = 0
                if attempt.started:
                    self._confirmed_at = attempt.confirmed_at
                    return None
                if attempt.stop_requested:
                    self._say("asked to stop while waiting")
                    return EXIT_NOT_STARTED
                reasons = tuple(blocker.message for blocker in attempt.blockers)
                watching = all(b.suspected_dead for b in attempt.blockers)
                if self._wait_s is None and not watching:
                    refusal = "\n  ".join(("the machines are not free:", *reasons))
                elif explained != len(reasons):
                    explained = len(reasons)
                    intro = (
                        "a job looks dead; watching it for "
                        f"{self._timings.takeover_watch_s:.0f} s to be sure:"
                        if watching
                        else f"job {self._job.job_id} is waiting in line:"
                    )
                    self._say("\n  ".join((intro, *reasons)))
                if self._wait_s is not None:
                    self._on_settled()
            if (
                refusal is None
                and self._wait_s is not None
                and steady_seconds() >= deadline
            ):
                refusal = "\n  ".join(("gave up waiting:", *reasons))
            if refusal is not None:
                self._say(f"REFUSED: {refusal}")
                return EXIT_NOT_STARTED
            self._sleep(self._timings.poll_s)

    def _sleep(self, seconds: float) -> None:
        """Sleep, waking early for a signal."""

        until = steady_seconds() + seconds
        while self._signal is None and steady_seconds() < until:
            time.sleep(_TICK_S)

    # --- holding it -----------------------------------------------------------

    def _confirm(self, confirmed_at: float) -> None:
        """Remember a check-in the remote accepted, and tell the guard."""

        self._confirmed_at = confirmed_at
        self._tell_guard(f"{confirmed_at}\n".encode())

    def _tell_guard(self, line: bytes) -> None:
        if self._guard is not None and self._guard.stdin is not None:
            # The guard is a second line of defence; if it is gone, this process
            # still enforces every deadline itself.
            with contextlib.suppress(BrokenPipeError):
                self._guard.stdin.write(line)
                self._guard.stdin.flush()

    def _keep_checking_in(self) -> None:
        """Check in until the job ends. Runs in its own thread, as git can block."""

        delay_s = self._timings.check_in_s
        while not self._finished.wait(delay_s):
            try:
                state = self._store.check_in(self._job.job_id)
            except LeaseLostError as error:
                if not self._finished.is_set():  # else our own release removed it
                    self._lost = str(error)
                return
            except Exception as error:  # noqa: BLE001 - the deadline decides
                if self._finished.is_set():
                    return
                self._say(f"check-in failed, trying again: {error}")
                delay_s = min(self._timings.poll_s, self._timings.check_in_s)
            else:
                self._confirm(state.confirmed_at)
                self._stop_requested = state.stop_requested
                delay_s = self._timings.check_in_s

    def _reason_to_stop(self) -> tuple[str, int] | None:
        """Why the command must end now, and the signal to end it with."""

        silent_s = steady_seconds() - self._confirmed_at
        if self._lost is None and silent_s >= self._timings.stop_after_s:
            self._lost = (
                f"no check-in was confirmed for {silent_s:.0f} s, so others may "
                "soon take the machines"
            )
        if self._lost is not None:
            return f"LEASE LOST: {self._lost}; stopping the command", signal.SIGTERM
        if self._signal is not None:
            name = signal.Signals(self._signal).name
            return f"received {name}; stopping the command", self._signal
        if self._stop_requested:
            return "asked to stop; stopping the command", signal.SIGTERM
        return None

    def _start_guard(self, group: int) -> None:
        """Start the separate process that ends ``group`` if this one cannot."""

        self._guard = subprocess.Popen(
            [
                sys.executable, "-I", process_group.__file__, str(group),
                str(self._timings.stop_after_s), str(self._timings.kill_grace_s),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )  # fmt: skip
        self._confirm(self._confirmed_at)

    def _supervise(self, command: Sequence[str]) -> int:
        """Run ``command`` until it ends or has to be stopped."""

        if (early := self._reason_to_stop()) is not None:
            self._say(early[0])
            return 128 + early[1]
        try:
            # A session of its own keeps the command out of reach of signals
            # meant for this process. It has no terminal, so one that asks for a
            # password fails at once instead of hanging with the machines held.
            child = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL if sys.stdin.isatty() else None,
                start_new_session=True,
                env={**os.environ, JOB_ENVIRONMENT_VARIABLE: self._job.job_id},
            )
        except OSError as error:
            self._say(f"cannot run {command[0]}: {error}")
            return 127 if isinstance(error, FileNotFoundError) else 126
        grace_s = self._timings.kill_grace_s
        first_signal: int = signal.SIGTERM
        try:
            self._start_guard(child.pid)
            threading.Thread(
                target=self._keep_checking_in, name="fleet-check-in", daemon=True
            ).start()
            while child.poll() is None:
                reason = self._reason_to_stop()
                if reason is not None:
                    self._say(reason[0])
                    first_signal = reason[1]
                    break
                time.sleep(_TICK_S)
        finally:
            # Also after a normal end: whatever the command left running in its
            # group would otherwise use machines that are about to be released.
            end_process_group(
                child.pid, first_signal=first_signal, grace_s=grace_s, reap=child.poll
            )
        if self._lost is None:
            child.wait()
        else:
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._say(f"process {child.pid} could not be stopped; stop it by hand")
        self._tell_guard(process_group.GUARD_FINISHED)
        code = child.returncode if child.returncode is not None else 1
        return code if code >= 0 else 128 - code

    def _release(self) -> None:
        try:
            present = self._store.release(self._job.job_id)
        except CoordinationUnavailableError as error:
            self._say(
                f"could not release the lease ({error}); others can take the "
                f"machines {self._timings.dead_after_s / 60:.0f} minutes after the "
                "last check-in"
            )
            return
        if not present and self._lost is None:
            self._lost = "the lease was gone when the command ended"
            self._say(f"LEASE LOST: {self._lost}; do not trust the result")

    def run(self, command: Sequence[str]) -> int:
        """Run ``command`` under the lease and return the exit code to use.

        That is the command's own code (128 plus the signal number if a signal
        ended it), ``EXIT_NOT_STARTED`` or ``EXIT_LEASE_LOST``.
        """

        def remember(number: int, _frame: FrameType | None) -> None:
            self._signal = number

        def ignore(_number: int, _frame: FrameType | None) -> None:
            # Ctrl-Z would freeze the check-ins while the command, in its own
            # session, ran on. A handler rather than SIG_IGN, because the
            # command would inherit the latter.
            os.write(2, b"cannot be suspended while holding machines; use Ctrl-C\n")

        handlers = {
            signal.SIGINT: remember,
            signal.SIGTERM: remember,
            signal.SIGHUP: remember,
            signal.SIGTSTP: ignore,
        }
        previous = {number: signal.signal(number, h) for number, h in handlers.items()}
        try:
            refused = self.acquire()
            if refused is not None:
                return refused
            try:
                self._say(
                    f"job {self._job.job_id} holds {', '.join(self._job.machines)} "
                    f"({self._job.mode})"
                )
                self._on_settled()
                code = self._supervise(command)
            finally:
                self._finished.set()
                self._release()
            if self._lost is not None:
                return EXIT_LEASE_LOST
            self._say(f"job {self._job.job_id} finished with exit code {code}")
            return code
        finally:
            for number, handler in previous.items():
                signal.signal(number, handler)


def detach(
    log_path: Path, supervise: Callable[[Callable[[], None]], int]
) -> int | None:
    """Run ``supervise`` in a background process that outlives this one.

    ``supervise`` receives a callback to call once its job is running or in
    line. Returns ``None`` when that happened, or the exit code if the
    background process ended first. Its output goes to ``log_path``.
    """

    log_path.parent.mkdir(parents=True, exist_ok=True)
    # Private: a job's output can contain anything.
    log = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    settled_reader, settled_writer = os.pipe()
    sys.stdout.flush()
    sys.stderr.flush()
    process = os.fork()
    if process == 0:
        code = 70
        try:
            os.setsid()
            nothing = os.open(os.devnull, os.O_RDONLY)
            for source, target in ((nothing, 0), (log, 1), (log, 2)):
                os.dup2(source, target)
            os.close(settled_reader)
            pending = [settled_writer]

            def settled() -> None:
                if pending:
                    # A broken pipe: the starting command was killed. Carry on.
                    with contextlib.suppress(BrokenPipeError):
                        os.write(pending[0], b"+")
                    os.close(pending.pop())

            code = supervise(settled)
        except BaseException:  # noqa: BLE001 - nothing above us can report it
            traceback.print_exc()
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(code)
    os.close(log)
    os.close(settled_writer)
    with os.fdopen(settled_reader, "rb") as reader:
        if reader.read(1):
            return None
    return os.waitstatus_to_exitcode(os.waitpid(process, 0)[1])
