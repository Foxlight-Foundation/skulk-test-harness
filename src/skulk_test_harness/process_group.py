"""Stop a command and everything it started, even if its supervisor is gone.

``fleet run`` starts its command in a process group of its own. This module
ends such a group, and is also run as a small separate process (the guard)
that does the same when the supervisor can no longer do it: a supervisor that
is killed outright, or frozen, must not leave a command running on machines
that other jobs are about to be given.

Standard library only: the guard starts this file directly.
"""

from __future__ import annotations

import os
import select
import signal
import sys
import time
from collections.abc import Callable

GUARD_FINISHED = b"finished\n"
"""Line telling the guard that the command is over and needs no stopping."""

_TICK_S = 0.05


def steady_seconds() -> float:
    """Seconds on a clock that never jumps and keeps counting during sleep.

    ``time.monotonic`` stops while a laptop sleeps, which would let a lease
    expire for everyone else while its owner believes no time has passed. The
    value is shared by all processes on one host and means nothing on another.
    """

    clock: int = getattr(time, "CLOCK_BOOTTIME", time.CLOCK_MONOTONIC)
    return time.clock_gettime(clock)


def _signal_group(group: int, number: int) -> bool:
    """Signal a group (0 only probes it). Return False when nothing is left."""

    try:
        os.killpg(group, number)
    except (ProcessLookupError, PermissionError):
        # macOS reports a group that holds only finished processes as
        # "not permitted" rather than "no such process".
        return False
    return True


def end_process_group(
    group: int,
    *,
    first_signal: int,
    grace_s: float,
    reap: Callable[[], object] = lambda: None,
) -> None:
    """Signal a group, give it ``grace_s`` seconds to finish, then kill it.

    ``reap`` collects the exit status of the group's leader when the caller is
    its parent; an uncollected leader would look alive for ever.
    """

    deadline = steady_seconds() + grace_s
    alive = _signal_group(group, first_signal)
    while alive and steady_seconds() < deadline:
        time.sleep(_TICK_S)
        reap()
        alive = _signal_group(group, 0)
    if alive:
        _signal_group(group, signal.SIGKILL)


def guard(group: int, *, stop_after_s: float, grace_s: float) -> None:
    """Watch the supervisor through standard input and end ``group`` if it fails.

    The supervisor writes the ``steady_seconds`` time of every confirmed
    check-in. The group is ended when the input closes without
    ``GUARD_FINISHED`` (the supervisor died), and killed when the last
    confirmed check-in is older than the point by which the supervisor should
    already have finished stopping the command (the supervisor is frozen).
    """

    confirmed_at = steady_seconds()
    pending = b""
    while True:
        if steady_seconds() - confirmed_at > stop_after_s + grace_s:
            _signal_group(group, signal.SIGKILL)
            return
        if not select.select([0], [], [], 0.5)[0]:
            continue
        chunk = os.read(0, 4096)
        if not chunk:
            end_process_group(group, first_signal=signal.SIGTERM, grace_s=grace_s)
            return
        *lines, pending = (pending + chunk).split(b"\n")
        for line in lines:
            if line + b"\n" == GUARD_FINISHED:
                return
            confirmed_at = float(line)


if __name__ == "__main__":
    guard(int(sys.argv[1]), stop_after_s=float(sys.argv[2]), grace_s=float(sys.argv[3]))
