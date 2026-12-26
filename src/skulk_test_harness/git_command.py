"""One bounded git invocation, shared by both fleet lease stores."""

from __future__ import annotations

import subprocess
from pathlib import Path

GIT_OPERATION_TIMEOUT_S = 30.0
"""Longest a single git command may take before it counts as a network failure."""


def run_git(
    *arguments: str,
    cwd: Path | None = None,
    check: bool = True,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run one git command with captured text output and a hard deadline.

    Raises ``subprocess.CalledProcessError`` on failure when ``check`` is set,
    and ``subprocess.TimeoutExpired`` when the remote never answers.
    """

    return subprocess.run(
        ["git", *arguments],
        cwd=cwd,
        check=check,
        capture_output=True,
        text=True,
        input=input_text,
        timeout=GIT_OPERATION_TIMEOUT_S,
    )
