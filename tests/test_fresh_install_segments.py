"""A physical fleet that starts as several live clusters (development segments).

The fresh install still joins every member into one cluster, but the original
services are checked before the run, and restored after it, per segment.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest

from skulk_test_harness.fresh_install import (
    _assert_original_segment_topologies,  # pyright: ignore[reportPrivateUsage]
    _assign_original_segments,  # pyright: ignore[reportPrivateUsage]
    _original_segment_leaders,  # pyright: ignore[reportPrivateUsage]
    _original_segment_size,  # pyright: ignore[reportPrivateUsage]
    _PhysicalFleetMemberRuntime,  # pyright: ignore[reportPrivateUsage]
)
from skulk_test_harness.models import FreshInstallPhysicalFleet, FreshInstallTarget
from skulk_test_harness.target_control import SshTargetController

_NAMES = ["mac-a", "mac-b", "mac-c", "amd-a", "amd-b", "nvidia-a"]


def _fleet(segments: list[list[str]] | None) -> FreshInstallPhysicalFleet:
    return FreshInstallPhysicalFleet(
        hardware_class="mixed",
        eligible=True,
        member_targets=_NAMES,
        entrypoint_target="mac-b",
        qualification_targets=["mac-b", "amd-b", "nvidia-a"],
        e2e_battery_script=Path("scripts/run_e2e_battery.sh"),
        original_segments=segments,
    )


def _members() -> list[_PhysicalFleetMemberRuntime]:
    return [
        _PhysicalFleetMemberRuntime(
            ordinal=index,
            target_name=name,
            target=cast(FreshInstallTarget, None),
            controller=cast(SshTargetController, None),
        )
        for index, name in enumerate(_NAMES, start=1)
    ]


_SEGMENT_A = ["mac-a", "amd-a", "mac-c"]
_SEGMENT_B = ["mac-b", "amd-b", "nvidia-a"]


def _views(
    members: list[_PhysicalFleetMemberRuntime], groups: list[list[str]]
) -> tuple[dict[int, str], dict[int, frozenset[str]]]:
    """Each member's own node id and the cluster it observes, by group."""

    local = {member.ordinal: f"node-{member.target_name}" for member in members}
    observed: dict[int, frozenset[str]] = {}
    for group in groups:
        ids = frozenset(f"node-{name}" for name in group)
        for member in members:
            if member.target_name in group:
                observed[member.ordinal] = ids
    return local, observed


def test_segments_must_list_every_member_exactly_once() -> None:
    _fleet([_SEGMENT_A, _SEGMENT_B])
    with pytest.raises(ValueError, match="exactly once"):
        _fleet([_SEGMENT_A, ["mac-b", "amd-b"]])
    with pytest.raises(ValueError, match="exactly once"):
        _fleet([_SEGMENT_A, [*_SEGMENT_B, "mac-a"]])
    with pytest.raises(ValueError, match="cannot be empty"):
        _fleet([_SEGMENT_A, _SEGMENT_B, []])


def test_running_models_need_an_explicit_opt_in() -> None:
    assert _fleet(None).allow_running_models is False


def test_two_segments_are_checked_on_their_own() -> None:
    members = _members()
    _assign_original_segments(_fleet([_SEGMENT_A, _SEGMENT_B]), members)

    assert [_original_segment_size(member, members) for member in members] == [3] * 6
    assert [leader.target_name for leader in _original_segment_leaders(members)] == [
        "mac-a",
        "mac-b",
    ]
    local, observed = _views(members, [_SEGMENT_A, _SEGMENT_B])
    _assert_original_segment_topologies(
        members, local_node_ids=local, member_observed_node_ids=observed
    )


def test_a_member_that_sees_another_segment_fails() -> None:
    members = _members()
    _assign_original_segments(_fleet([_SEGMENT_A, _SEGMENT_B]), members)
    local, observed = _views(members, [_SEGMENT_A, _SEGMENT_B])
    observed[1] = frozenset(local.values())

    with pytest.raises(RuntimeError, match="does not match one complete live topology"):
        _assert_original_segment_topologies(
            members, local_node_ids=local, member_observed_node_ids=observed
        )


def test_without_segments_the_whole_fleet_is_one_cluster() -> None:
    members = _members()
    _assign_original_segments(_fleet(None), members)

    assert [_original_segment_size(member, members) for member in members] == [6] * 6
    assert len(_original_segment_leaders(members)) == 1
    local, split = _views(members, [_SEGMENT_A, _SEGMENT_B])
    with pytest.raises(RuntimeError, match="does not match one complete live topology"):
        _assert_original_segment_topologies(
            members, local_node_ids=local, member_observed_node_ids=split
        )
    _local, whole = _views(members, [_NAMES])
    _assert_original_segment_topologies(
        members, local_node_ids=local, member_observed_node_ids=whole
    )
