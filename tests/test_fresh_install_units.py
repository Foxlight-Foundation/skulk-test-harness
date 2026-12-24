"""Unit coverage for the release-blocking fresh-install lifecycle."""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import io
import json
import os
import re
import signal
import subprocess
import sys
import tarfile
import threading
import time
from collections.abc import Callable
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import BinaryIO, Literal, cast

import httpx
import pytest
from PIL import Image
from playwright.sync_api import Browser, BrowserContext, Page
from pydantic import ValidationError

import skulk_test_harness.dashboard_qualification as dashboard_qualification_module
import skulk_test_harness.fresh_install as fresh_install_module
import skulk_test_harness.qualification_checks as qualification_checks_module
import skulk_test_harness.target_control as target_control_module
from skulk_test_harness import runpod as runpod_module
from skulk_test_harness.client import SkulkClient
from skulk_test_harness.dashboard_qualification import (
    DashboardQualifier,
    _capture_and_close_browser,  # pyright: ignore[reportPrivateUsage]
    _captured_image_digest,  # pyright: ignore[reportPrivateUsage]
    _fake_microphone_recording_ms,  # pyright: ignore[reportPrivateUsage]
    _JourneyProgress,  # pyright: ignore[reportPrivateUsage]
    _pcm_wav_duration_and_rms,  # pyright: ignore[reportPrivateUsage]
    _transcript_matches,  # pyright: ignore[reportPrivateUsage]
)
from skulk_test_harness.echo_phrase import echo_matched, echo_phrase, echo_prompt
from skulk_test_harness.fleet_lock import FleetLease, LeaseOutcome
from skulk_test_harness.fresh_install import (
    QualificationInterruptedError,
    QualificationSignalGuard,
    _assert_declared_member_topologies,  # pyright: ignore[reportPrivateUsage]
    _blocking_issues,  # pyright: ignore[reportPrivateUsage]
    _browser_vision_expectation,  # pyright: ignore[reportPrivateUsage]
    _clean_environment_command,  # pyright: ignore[reportPrivateUsage]
    _failed_lifecycle_stages,  # pyright: ignore[reportPrivateUsage]
    _installer_command,  # pyright: ignore[reportPrivateUsage]
    _llama_server_process_contract,  # pyright: ignore[reportPrivateUsage]
    _PhysicalFleetMemberRuntime,  # pyright: ignore[reportPrivateUsage]
    _prepare_dashboard_resumption_source,  # pyright: ignore[reportPrivateUsage]
    _prepare_e2e_resumption_source,  # pyright: ignore[reportPrivateUsage]
    _provision_model_over_api,  # pyright: ignore[reportPrivateUsage]
    _qualify_served_engine,  # pyright: ignore[reportPrivateUsage]
    _run_member_operations,  # pyright: ignore[reportPrivateUsage]
    _run_remote_logged_command,  # pyright: ignore[reportPrivateUsage]
    _runpod_ephemeral_target,  # pyright: ignore[reportPrivateUsage]
    _runtime_start_command,  # pyright: ignore[reportPrivateUsage]
    _seal_and_replay_e2e_resumption,  # pyright: ignore[reportPrivateUsage]
    _seal_dashboard_cell_resumption,  # pyright: ignore[reportPrivateUsage]
    _self_safe_process_pattern,  # pyright: ignore[reportPrivateUsage]
    _served_engine_envelope,  # pyright: ignore[reportPrivateUsage]
    _summarize_fresh_e2e_battery,  # pyright: ignore[reportPrivateUsage]
    _wait_for_api_identity,  # pyright: ignore[reportPrivateUsage]
    _wait_for_runtime_contract,  # pyright: ignore[reportPrivateUsage]
)
from skulk_test_harness.lease_heartbeat import (
    AuthoritativeLeaseHeartbeat,
    LeaseHeartbeatError,
)
from skulk_test_harness.models import (
    ChatPageLoadEvidence,
    ClusterFingerprint,
    ClusterNodeFingerprint,
    DashboardAudioContract,
    DashboardAudioEvidence,
    DashboardContract,
    DashboardExperienceEvidence,
    DashboardJourneyOutcome,
    FleetLock,
    FreshInstallConfig,
    FreshInstallE2EBatteryEvidence,
    FreshInstallLifecycleStage,
    FreshInstallMemberEvidence,
    FreshInstallPhysicalFleet,
    FreshInstallQualificationReport,
    FreshInstallTarget,
    GenerationMetrics,
    HarnessConfig,
    InstallProvenance,
    Issue,
    PlacementResult,
    RepoRef,
    ReportFingerprint,
    RunPodFreshInstallConfig,
    RunReport,
    RunSpec,
    RuntimeFingerprint,
    ServedEngineContract,
    ServedEngineEvidence,
    SourceContext,
    VisionFixtureEvidence,
)
from skulk_test_harness.models import (
    TestResult as _TestResult,
)
from skulk_test_harness.qualification_checks import (
    UnexpectedFreshInstallPeerError,
    assert_fresh_cluster,
    assert_fresh_runtime_contract,
    assert_fresh_single_node,
    qualify_direct_text,
    qualify_direct_vision,
)
from skulk_test_harness.reporting import (
    ReportWriter,
    _fresh_install_markdown,  # pyright: ignore[reportPrivateUsage]
)
from skulk_test_harness.runpod import RunPodClient, RunPodSshEndpoint
from skulk_test_harness.specs import load_config
from skulk_test_harness.target_control import (
    OriginalTargetState,
    RecoverySnapshot,
    SshTargetController,
    _restore_config_files_command,  # pyright: ignore[reportPrivateUsage]
    _snapshot_command,  # pyright: ignore[reportPrivateUsage]
)
from skulk_test_harness.vision_fixture import (
    VisionFixture,
    data_url_sha256,
    generate_vision_fixture,
)


def _physical_target(*, eligible: bool = True) -> FreshInstallTarget:
    return FreshInstallTarget(
        kind="physical",
        platform="apple",
        hardware_class="apple-silicon-32gb",
        eligible=eligible,
        ssh_host="private-alias",
        service_stop_command="stop selected service",
        service_start_command="start selected service",
        isolation_enter_command="isolate selected target",
        isolation_exit_command="restore selected target network",
        expected_backends=["mlx"],
        vision_contract="positive",
        text_models=["mlx-community/Qwen3.5-2B-4bit"],
        vision_models=["mlx-community/Qwen3.5-2B-4bit"],
    )


def _whole_fleet_target(
    platform: Literal["apple", "amd"],
    *,
    eligible: bool = True,
) -> FreshInstallTarget:
    common: dict[str, object] = {
        "kind": "physical",
        "platform": platform,
        "hardware_class": f"{platform}-hardware",
        "eligible": eligible,
        "ssh_host": f"{platform}-alias",
        "service_stop_command": "stop",
        "service_start_command": "start",
        "whole_fleet_member": True,
        "expected_data_transport": "zenoh",
    }
    if platform == "apple":
        common.update(
            {
                "expected_backends": ["mlx"],
                "vision_contract": "positive",
                "text_models": ["mlx-community/Qwen3.5-2B-4bit"],
                "vision_models": ["mlx-community/Qwen3.5-2B-4bit"],
            }
        )
    else:
        common.update(
            {
                "expected_backends": ["llama_server"],
                "vision_contract": "unavailable",
                "text_models": ["unsloth/Llama-3.2-1B-Instruct-GGUF"],
            }
        )
    return FreshInstallTarget.model_validate(common)


def test_target_selection_uses_only_explicit_eligibility() -> None:
    config = FreshInstallConfig(
        targets={
            "eligible": _physical_target(),
            "excluded": _physical_target(eligible=False),
        }
    )

    assert [name for name, _target in config.eligible_targets()] == ["eligible"]
    with pytest.raises(ValueError, match="not eligible"):
        config.eligible_targets(["excluded"])
    with pytest.raises(ValueError, match="unknown"):
        config.eligible_targets(["incidental-fabric-node"])


@pytest.mark.parametrize("service_manager", ["launchd", "systemd"])
def test_eligible_supervised_target_requires_archived_service_environment(
    service_manager: Literal["launchd", "systemd"],
) -> None:
    target_payload = _whole_fleet_target("apple").model_dump()
    target_payload.update(
        {
            "service_manager": service_manager,
            "original_config_paths": ["/private/skulk.yaml"],
        }
    )

    with pytest.raises(
        ValueError,
        match="must include skulk.env in original_config_paths",
    ):
        FreshInstallTarget.model_validate(target_payload)

    target_payload["original_config_paths"] = [
        "/private/skulk.yaml",
        "/private/skulk.env",
    ]
    validated = FreshInstallTarget.model_validate(target_payload)

    assert validated.original_config_paths[-1] == "/private/skulk.env"


def test_complete_release_matrix_requires_every_blocking_platform() -> None:
    config = FreshInstallConfig(targets={"apple": _physical_target()})
    selected = config.eligible_targets()

    with pytest.raises(ValueError, match="amd.*nvidia"):
        config.assert_complete_release_matrix(selected)


def test_complete_e2e_summary_requires_every_report_to_prove_fresh_commit(
    tmp_path: Path,
) -> None:
    expected_commit = "a" * 40
    abbreviated_commit = expected_commit[:7]
    script_path = tmp_path / "battery.sh"
    script_path.write_text("#!/usr/bin/env bash\n")
    battery_log = tmp_path / "battery.log"
    battery_log.write_text(
        "==== CELL model-set=a test-set=b START ====\n"
        "==== CELL model-set=a test-set=b END (rc=0) ====\n"
        "BATTERY COMPLETE (rc=0)\n"
    )
    report_root = tmp_path / "runs" / "one"
    report_root.mkdir(parents=True)
    run_report = RunReport.start(
        "one",
        RunSpec(model_set="a", test_set="b", mode="execute"),
        [],
    )
    run_report.results.append(
        _TestResult(
            model_id="model",
            test_name="test",
            repetition=1,
            passed=True,
            output_text="ok",
            metrics=GenerationMetrics(elapsed_s=1),
        )
    )
    run_report.fingerprint = ReportFingerprint(
        runtime=RuntimeFingerprint(skulk_commit=abbreviated_commit),
        cluster=ClusterFingerprint(
            node_count=1,
            nodes=[ClusterNodeFingerprint(node_id="node-a")],
        ),
        install=InstallProvenance(
            mode="fresh_install",
            environment="fresh_install",
            profile="candidate",
            platform="mixed",
            expected_commit=expected_commit,
            resolved_commit=abbreviated_commit,
        ),
    )
    (report_root / "report.json").write_text(run_report.finish().model_dump_json())

    evidence = _summarize_fresh_e2e_battery(
        script_path=script_path,
        battery_log=battery_log,
        report_root=tmp_path / "runs",
        expected_commit=expected_commit,
        expected_node_ids=frozenset({"node-a"}),
        process_returncode=0,
    )

    assert evidence.passed
    assert evidence.cell_count == 1
    assert evidence.fresh_provenance_report_count == 1
    assert evidence.live_commit_report_count == 1

    assert run_report.fingerprint is not None
    run_report.fingerprint = run_report.fingerprint.model_copy(
        update={
            "runtime": run_report.fingerprint.runtime.model_copy(
                update={"skulk_commit": "b" * 40}
            )
        }
    )
    (report_root / "report.json").write_text(run_report.finish().model_dump_json())
    stale_runtime = _summarize_fresh_e2e_battery(
        script_path=script_path,
        battery_log=battery_log,
        report_root=tmp_path / "runs",
        expected_commit=expected_commit,
        expected_node_ids=frozenset({"node-a"}),
        process_returncode=0,
    )

    assert not stale_runtime.passed
    assert stale_runtime.expected_commit_report_count == 1
    assert stale_runtime.live_commit_report_count == 0

    assert run_report.fingerprint is not None
    run_report.fingerprint = run_report.fingerprint.model_copy(
        update={
            "runtime": run_report.fingerprint.runtime.model_copy(
                update={"skulk_commit": abbreviated_commit}
            ),
            "install": run_report.fingerprint.install.model_copy(
                update={"resolved_commit": "b" * 7}
            ),
        }
    )
    (report_root / "report.json").write_text(run_report.finish().model_dump_json())
    stale_install = _summarize_fresh_e2e_battery(
        script_path=script_path,
        battery_log=battery_log,
        report_root=tmp_path / "runs",
        expected_commit=expected_commit,
        expected_node_ids=frozenset({"node-a"}),
        process_returncode=0,
    )

    assert not stale_install.passed
    assert stale_install.expected_commit_report_count == 0
    assert stale_install.live_commit_report_count == 1

    assert run_report.fingerprint is not None
    run_report.fingerprint = run_report.fingerprint.model_copy(
        update={
            "runtime": run_report.fingerprint.runtime.model_copy(
                update={"skulk_commit": abbreviated_commit}
            ),
            "install": run_report.fingerprint.install.model_copy(
                update={"resolved_commit": abbreviated_commit}
            ),
            "cluster": ClusterFingerprint(
                node_count=1,
                nodes=[ClusterNodeFingerprint(node_id="different-node")],
            ),
        }
    )
    (report_root / "report.json").write_text(run_report.finish().model_dump_json())
    wrong_topology = _summarize_fresh_e2e_battery(
        script_path=script_path,
        battery_log=battery_log,
        report_root=tmp_path / "runs",
        expected_commit=expected_commit,
        expected_node_ids=frozenset({"node-a"}),
        process_returncode=0,
    )

    assert not wrong_topology.passed
    assert wrong_topology.live_commit_report_count == 1
    assert wrong_topology.exact_topology_report_count == 0

    run_report.fingerprint = ReportFingerprint()
    (report_root / "report.json").write_text(run_report.finish().model_dump_json())
    attached = _summarize_fresh_e2e_battery(
        script_path=script_path,
        battery_log=battery_log,
        report_root=tmp_path / "runs",
        expected_commit=expected_commit,
        expected_node_ids=frozenset({"node-a"}),
        process_returncode=0,
    )

    assert not attached.passed
    assert attached.fresh_provenance_report_count == 0


def _write_resumable_e2e_predecessor(
    tmp_path: Path,
) -> tuple[Path, Path, FreshInstallPhysicalFleet, Path, Path, str]:
    """Write one complete green battery whose final harness gate failed."""

    expected_commit = "a" * 40
    repository_root = tmp_path / "harness"
    script_path = repository_root / "scripts" / "run_e2e_battery.sh"
    script_path.parent.mkdir(parents=True)
    script_path.write_text("cell model-set test-set\n")
    model_sets_path = repository_root / "model-sets.yaml"
    model_sets_path.write_text("model_sets: {}\n")
    test_sets_path = repository_root / "test-sets.yaml"
    test_sets_path.write_text("test_sets: {}\n")
    for command in (
        ["git", "init", "--quiet"],
        ["git", "config", "user.email", "tests@example.invalid"],
        ["git", "config", "user.name", "Harness Tests"],
        ["git", "add", "."],
        ["git", "commit", "--quiet", "-m", "test source"],
    ):
        subprocess.run(command, cwd=repository_root, check=True)
    harness_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    predecessor_root = tmp_path / "fresh-candidate-mixed-predecessor"
    e2e_root = predecessor_root / "complete-e2e"
    report_root = e2e_root / "runs" / "20260804-000000-cell"
    report_root.mkdir(parents=True)
    (e2e_root / "battery.log").write_text(
        "==== CELL model-set=model-set test-set=test-set START ====\n"
        "==== CELL model-set=model-set test-set=test-set END (rc=0) ====\n"
        "BATTERY COMPLETE (rc=0)\n"
    )
    (e2e_root / "model-sets.yaml").write_bytes(model_sets_path.read_bytes())
    (e2e_root / "test-sets.yaml").write_bytes(test_sets_path.read_bytes())
    base_config = HarnessConfig(
        model_sets_path=model_sets_path,
        test_sets_path=test_sets_path,
    )
    generated_config = base_config.model_copy(
        update={
            "api_base_url": "http://127.0.0.1:42000",
            "output_dir": e2e_root / "runs",
            "fresh_install_report_path": predecessor_root
            / "fresh-install-report.json",
            "model_sets_path": e2e_root / "model-sets.yaml",
            "test_sets_path": e2e_root / "test-sets.yaml",
        }
    )
    (e2e_root / "qualification-config.yaml").write_text(
        generated_config.model_dump_json()
    )
    run_report = RunReport.start(
        "green-cell",
        RunSpec(model_set="model-set", test_set="test-set", mode="execute"),
        [],
    )
    run_report.results.append(
        _TestResult(
            model_id="model",
            test_name="test",
            repetition=1,
            passed=True,
            output_text="ok",
            metrics=GenerationMetrics(elapsed_s=1),
        )
    )
    run_report.fingerprint = ReportFingerprint(
        source_context=SourceContext(
            repositories=[
                RepoRef(
                    name="Foxlight-Foundation/skulk-test-harness",
                    path=str(repository_root),
                    commit=harness_commit,
                    dirty=False,
                )
            ]
        ),
        runtime=RuntimeFingerprint(skulk_commit=expected_commit[:7]),
        cluster=ClusterFingerprint(
            node_count=2,
            nodes=[
                ClusterNodeFingerprint(node_id="node-a"),
                ClusterNodeFingerprint(node_id="node-b"),
            ],
        ),
        install=InstallProvenance(
            mode="fresh_install",
            environment="fresh_install",
            profile="candidate",
            platform="mixed",
            expected_commit=expected_commit,
            resolved_commit=expected_commit[:7],
        ),
    )
    (report_root / "report.json").write_text(run_report.finish().model_dump_json())
    predecessor = FreshInstallQualificationReport(
        qualification_id="fresh-candidate-mixed-predecessor",
        profile="candidate",
        platform="mixed",
        hardware_class="mixed",
        started_at=datetime.now(UTC),
        install=InstallProvenance(
            mode="fresh_install",
            environment="fresh_install",
            profile="candidate",
            platform="mixed",
            expected_commit=expected_commit,
            resolved_commit=expected_commit[:7],
        ),
        lifecycle=[
            FreshInstallLifecycleStage(
                name="run complete E2E battery on fresh physical fleet",
                status="failed",
                message="complete E2E result or provenance gate failed",
            )
        ],
        members=[
            FreshInstallMemberEvidence(
                ordinal=1,
                platform="apple",
                hardware_class="apple-hardware",
                expected_backends=["mlx"],
                data_transport="zenoh",
            ),
            FreshInstallMemberEvidence(
                ordinal=2,
                platform="amd",
                hardware_class="amd-hardware",
                expected_backends=["llama_server"],
                data_transport="zenoh",
            ),
        ],
        restoration_succeeded=True,
        teardown_succeeded=True,
    )
    predecessor_path = predecessor_root / "fresh-install-report.json"
    predecessor_path.write_text(predecessor.model_dump_json())
    fleet = FreshInstallPhysicalFleet(
        hardware_class="mixed",
        eligible=True,
        member_targets=["apple", "amd"],
        entrypoint_target="apple",
        qualification_targets=["apple", "amd"],
        e2e_battery_script=Path("scripts/run_e2e_battery.sh"),
    )
    return (
        predecessor_path,
        repository_root,
        fleet,
        model_sets_path,
        test_sets_path,
        expected_commit,
    )


def test_e2e_resumption_is_fail_closed_and_seals_green_evidence(
    tmp_path: Path,
) -> None:
    """Resumption must revalidate and seal the exact predecessor evidence."""

    (
        predecessor_path,
        repository_root,
        fleet,
        model_sets_path,
        test_sets_path,
        expected_commit,
    ) = _write_resumable_e2e_predecessor(tmp_path)
    source = _prepare_e2e_resumption_source(
        resume_from=predecessor_path,
        repository_root=repository_root,
        fleet=fleet,
        current_config=HarnessConfig(
            model_sets_path=model_sets_path,
            test_sets_path=test_sets_path,
        ),
        configured_members=(
            _whole_fleet_target("apple"),
            _whole_fleet_target("amd"),
        ),
        model_sets_path=model_sets_path,
        test_sets_path=test_sets_path,
        profile="candidate",
        expected_commit=expected_commit,
    )
    artifact_directory = tmp_path / "resumed"
    artifact_directory.mkdir()

    battery, evidence = _seal_and_replay_e2e_resumption(
        source=source,
        repository_root=repository_root,
        fleet=fleet,
        expected_commit=expected_commit,
        artifact_directory=artifact_directory,
    )

    assert battery.passed
    assert evidence.passed
    assert evidence.completed_cell_count == 1
    assert evidence.passed_result_count == 1
    assert evidence.predecessor_harness_commit == source.predecessor_harness_commit
    assert evidence.predecessor_harness_tree == source.predecessor_harness_tree
    assert evidence.current_harness_commit == source.current_harness_commit
    assert evidence.current_harness_tree == source.current_harness_tree
    assert evidence.fleet_contract_sha256 == source.fleet_contract_sha256
    assert evidence.battery_config_sha256 == source.battery_config_sha256
    manifest_path = (
        artifact_directory
        / "complete-e2e-resumption"
        / "resumption-manifest.json"
    )
    assert manifest_path.stat().st_mode & 0o777 == 0o600
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == (
        evidence.completed_cell_manifest_sha256
    )

    with pytest.raises(ValueError, match="hardware contract"):
        _prepare_e2e_resumption_source(
            resume_from=predecessor_path,
            repository_root=repository_root,
            fleet=fleet,
            current_config=HarnessConfig(
                model_sets_path=model_sets_path,
                test_sets_path=test_sets_path,
            ),
            configured_members=(
                _whole_fleet_target("apple"),
                _whole_fleet_target("apple"),
            ),
            model_sets_path=model_sets_path,
            test_sets_path=test_sets_path,
            profile="candidate",
            expected_commit=expected_commit,
        )

    with pytest.raises(ValueError, match="battery configuration differs"):
        _prepare_e2e_resumption_source(
            resume_from=predecessor_path,
            repository_root=repository_root,
            fleet=fleet,
            current_config=HarnessConfig(
                generation_timeout_s=1,
                model_sets_path=model_sets_path,
                test_sets_path=test_sets_path,
            ),
            configured_members=(
                _whole_fleet_target("apple"),
                _whole_fleet_target("amd"),
            ),
            model_sets_path=model_sets_path,
            test_sets_path=test_sets_path,
            profile="candidate",
            expected_commit=expected_commit,
        )

    model_sets_path.write_text("model_sets: {changed: true}\n")
    with pytest.raises(ValueError, match="does not match the current matrix"):
        _prepare_e2e_resumption_source(
            resume_from=predecessor_path,
            repository_root=repository_root,
            fleet=fleet,
            current_config=HarnessConfig(
                model_sets_path=model_sets_path,
                test_sets_path=test_sets_path,
            ),
            configured_members=(
                _whole_fleet_target("apple"),
                _whole_fleet_target("amd"),
            ),
            model_sets_path=model_sets_path,
            test_sets_path=test_sets_path,
            profile="candidate",
            expected_commit=expected_commit,
        )


def test_e2e_resumption_rejects_any_additional_failed_stage(tmp_path: Path) -> None:
    """A product or recovery failure may never be hidden by resumption."""

    (
        predecessor_path,
        repository_root,
        fleet,
        model_sets_path,
        test_sets_path,
        expected_commit,
    ) = _write_resumable_e2e_predecessor(tmp_path)
    predecessor = FreshInstallQualificationReport.model_validate_json(
        predecessor_path.read_text()
    )
    predecessor.lifecycle.append(
        FreshInstallLifecycleStage(
            name="qualify dashboard",
            status="failed",
            message="product behavior failed",
        )
    )
    predecessor_path.write_text(predecessor.model_dump_json())

    with pytest.raises(ValueError, match="only after the complete E2E provenance"):
        _prepare_e2e_resumption_source(
            resume_from=predecessor_path,
            repository_root=repository_root,
            fleet=fleet,
            current_config=HarnessConfig(
                model_sets_path=model_sets_path,
                test_sets_path=test_sets_path,
            ),
            configured_members=(
                _whole_fleet_target("apple"),
                _whole_fleet_target("amd"),
            ),
            model_sets_path=model_sets_path,
            test_sets_path=test_sets_path,
            profile="candidate",
            expected_commit=expected_commit,
        )


def test_e2e_resumption_rejects_dirty_harness_provenance(tmp_path: Path) -> None:
    """Dirty source may never produce a commit-attributed release verdict."""

    (
        predecessor_path,
        repository_root,
        fleet,
        model_sets_path,
        test_sets_path,
        expected_commit,
    ) = _write_resumable_e2e_predecessor(tmp_path)
    report_path = next(
        (predecessor_path.parent / "complete-e2e" / "runs").glob("*/report.json")
    )
    run_report = RunReport.model_validate_json(report_path.read_text())
    assert run_report.fingerprint is not None
    references = run_report.fingerprint.source_context.repositories
    references[0] = references[0].model_copy(update={"dirty": True})
    report_path.write_text(run_report.model_dump_json())

    with pytest.raises(ValueError, match="dirty harness checkout"):
        _prepare_e2e_resumption_source(
            resume_from=predecessor_path,
            repository_root=repository_root,
            fleet=fleet,
            current_config=HarnessConfig(
                model_sets_path=model_sets_path,
                test_sets_path=test_sets_path,
            ),
            configured_members=(
                _whole_fleet_target("apple"),
                _whole_fleet_target("amd"),
            ),
            model_sets_path=model_sets_path,
            test_sets_path=test_sets_path,
            profile="candidate",
            expected_commit=expected_commit,
        )


def test_e2e_resumption_resolves_clean_predecessor_after_checkout_advances(
    tmp_path: Path,
) -> None:
    """A clean recorded commit remains valid after the checkout gains the fix."""

    (
        predecessor_path,
        repository_root,
        fleet,
        model_sets_path,
        test_sets_path,
        expected_commit,
    ) = _write_resumable_e2e_predecessor(tmp_path)
    correction = repository_root / "correction.py"
    correction.write_text("CORRECTED = True\n")
    subprocess.run(["git", "add", "correction.py"], cwd=repository_root, check=True)
    subprocess.run(
        ["git", "commit", "--quiet", "-m", "correct harness"],
        cwd=repository_root,
        check=True,
    )

    source = _prepare_e2e_resumption_source(
        resume_from=predecessor_path,
        repository_root=repository_root,
        fleet=fleet,
        current_config=HarnessConfig(
            model_sets_path=model_sets_path,
            test_sets_path=test_sets_path,
        ),
        configured_members=(
            _whole_fleet_target("apple"),
            _whole_fleet_target("amd"),
        ),
        model_sets_path=model_sets_path,
        test_sets_path=test_sets_path,
        profile="candidate",
        expected_commit=expected_commit,
    )

    assert source.predecessor_harness_commit != source.current_harness_commit
    assert source.predecessor_harness_tree != source.current_harness_tree


def test_e2e_resumption_rejects_changed_battery_commands(tmp_path: Path) -> None:
    """Identical cell names cannot hide changed battery commands or flags."""

    (
        predecessor_path,
        repository_root,
        fleet,
        model_sets_path,
        test_sets_path,
        expected_commit,
    ) = _write_resumable_e2e_predecessor(tmp_path)
    script_path = repository_root / "scripts" / "run_e2e_battery.sh"
    script_path.write_text("cell model-set test-set --min-nodes 1\n")
    subprocess.run(
        ["git", "add", "scripts/run_e2e_battery.sh"],
        cwd=repository_root,
        check=True,
    )
    subprocess.run(
        ["git", "commit", "--quiet", "-m", "change battery flags"],
        cwd=repository_root,
        check=True,
    )

    with pytest.raises(ValueError, match="battery script differs"):
        _prepare_e2e_resumption_source(
            resume_from=predecessor_path,
            repository_root=repository_root,
            fleet=fleet,
            current_config=HarnessConfig(
                model_sets_path=model_sets_path,
                test_sets_path=test_sets_path,
            ),
            configured_members=(
                _whole_fleet_target("apple"),
                _whole_fleet_target("amd"),
            ),
            model_sets_path=model_sets_path,
            test_sets_path=test_sets_path,
            profile="candidate",
            expected_commit=expected_commit,
        )


def _write_dashboard_topology_predecessor(
    tmp_path: Path,
) -> tuple[Path, FreshInstallQualificationReport, FreshInstallPhysicalFleet]:
    """Write a restored run whose only failure is the dashboard node count."""

    old_commit = "a" * 40
    root = tmp_path / "fresh-dashboard-predecessor"
    playwright_root = root / "playwright"
    playwright_root.mkdir(parents=True)
    amd_model = "unsloth/Llama-3.2-1B-Instruct-GGUF"
    (playwright_root / "unsloth-Llama-3-2-1B-Instruct-GGUF.trace.zip").write_bytes(
        b"trace"
    )
    vision = VisionFixtureEvidence(
        channel="api",
        fixture_sha256="1" * 64,
        code_sha256="2" * 64,
        expected_shape="circle",
        expected_color="blue",
        response_matched_code=True,
        response_matched_attribute=True,
        passed=True,
    )
    models = ["mlx-community/Qwen3.5-2B-4bit", amd_model]
    lifecycle = [
        FreshInstallLifecycleStage(name=f"dashboard fleet journey: {model}", status="passed")
        for model in models
    ]
    lifecycle.extend(
        FreshInstallLifecycleStage(
            name=f"direct fleet API parity: {model}", status="passed"
        )
        for model in models
    )
    lifecycle.extend(
        [
            FreshInstallLifecycleStage(
                name="dashboard release experience",
                status="failed",
                message="dashboard release experience failed",
            ),
            FreshInstallLifecycleStage(
                name="stop and remove every temporary installation", status="passed"
            ),
            FreshInstallLifecycleStage(
                name="restore original service on every member", status="passed"
            ),
        ]
    )
    report = FreshInstallQualificationReport(
        qualification_id="fresh-candidate-mixed-dashboard-predecessor",
        profile="candidate",
        platform="mixed",
        hardware_class="mixed",
        started_at=datetime.now(UTC),
        install=InstallProvenance(
            mode="fresh_install",
            environment="fresh_install",
            profile="candidate",
            platform="mixed",
            expected_commit=old_commit,
            resolved_commit=old_commit[:7],
            environment_override_names=[],
        ),
        lifecycle=lifecycle,
        browser=[
            DashboardJourneyOutcome(model_id=model, passed=True) for model in models
        ],
        api_vision=[vision],
        dashboard_experience=DashboardExperienceEvidence(
            model_id=models[0],
            settings_opened=True,
            settings_saved=True,
            topology_expected_nodes=2,
            topology_visible_nodes=1,
            request_failure_visible=True,
            request_retry_passed=True,
            webkit_loaded=True,
            webkit_text_chat_passed=True,
            chat_page_load=ChatPageLoadEvidence(
                model_id=models[0],
                duration_s=34.0,
                blocked_share=0.0,
                longest_block_ms=0.0,
                passed=True,
            ),
            passed=False,
        ),
        members=[
            FreshInstallMemberEvidence(
                ordinal=1,
                platform="apple",
                hardware_class="apple-hardware",
                expected_backends=["mlx"],
                data_transport="zenoh",
            ),
            FreshInstallMemberEvidence(
                ordinal=2,
                platform="amd",
                hardware_class="amd-hardware",
                expected_backends=["llama_server"],
                data_transport="zenoh",
            ),
        ],
        restoration_succeeded=True,
        teardown_succeeded=True,
    )
    report_path = root / "fresh-install-report.json"
    report_path.write_text(report.model_dump_json())
    fleet = FreshInstallPhysicalFleet(
        hardware_class="mixed",
        eligible=True,
        member_targets=["apple", "amd"],
        entrypoint_target="apple",
        qualification_targets=["apple", "amd"],
        e2e_battery_script=Path("scripts/run_e2e_battery.sh"),
    )
    return report_path, report, fleet


def test_dashboard_topology_resumption_seals_only_non_primary_model_cells(
    tmp_path: Path,
) -> None:
    """A product-fix run must rerun topology, primary setup, and failed cell."""

    report_path, predecessor, fleet = _write_dashboard_topology_predecessor(tmp_path)
    new_commit = "b" * 40
    source = _prepare_dashboard_resumption_source(
        report_path=report_path,
        predecessor=predecessor,
        fleet=fleet,
        configured_members=(
            _whole_fleet_target("apple"),
            _whole_fleet_target("amd"),
        ),
        profile="candidate",
        expected_commit=new_commit,
    )

    assert source.reused_model_ids == ("unsloth/Llama-3.2-1B-Instruct-GGUF",)
    assert source.primary_model_id == "mlx-community/Qwen3.5-2B-4bit"
    artifact_directory = tmp_path / "replacement"
    artifact_directory.mkdir()
    evidence = _seal_dashboard_cell_resumption(
        source=source,
        expected_commit=new_commit,
        artifact_directory=artifact_directory,
    )

    assert evidence.predecessor_expected_commit == "a" * 40
    assert evidence.current_expected_commit == new_commit
    assert evidence.reused_model_ids == ["unsloth/Llama-3.2-1B-Instruct-GGUF"]
    assert evidence.rerun_model_ids == ["mlx-community/Qwen3.5-2B-4bit"]
    assert evidence.passed
    manifest = json.loads(
        (
            artifact_directory
            / "dashboard-cell-resumption"
            / "resumption-manifest.json"
        ).read_text()
    )
    assert manifest["resumed_stage"] == "dashboard_release_experience"
    assert manifest["current_expected_commit"] == new_commit


@pytest.mark.parametrize(
    "other_failure", [{"settings_saved": False}, {"chat_page_load": None}]
)
def test_dashboard_resumption_rejects_a_non_topology_dashboard_failure(
    tmp_path: Path, other_failure: dict[str, object]
) -> None:
    """Resumption must not adapt around another dashboard product failure."""

    report_path, predecessor, fleet = _write_dashboard_topology_predecessor(tmp_path)
    assert predecessor.dashboard_experience is not None
    predecessor = predecessor.model_copy(
        update={
            "dashboard_experience": predecessor.dashboard_experience.model_copy(
                update=other_failure
            )
        }
    )
    with pytest.raises(ValueError, match="isolated topology-count failure"):
        _prepare_dashboard_resumption_source(
            report_path=report_path,
            predecessor=predecessor,
            fleet=fleet,
            configured_members=(
                _whole_fleet_target("apple"),
                _whole_fleet_target("amd"),
            ),
            profile="candidate",
            expected_commit="b" * 40,
        )


def test_dashboard_resumption_reruns_primary_and_failed_cell_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The replacement fresh fleet must not rerun sealed non-primary cells."""

    report_path, predecessor, fleet = _write_dashboard_topology_predecessor(tmp_path)
    apple = _whole_fleet_target("apple")
    amd = _whole_fleet_target("amd")
    new_commit = "b" * 40
    source = _prepare_dashboard_resumption_source(
        report_path=report_path,
        predecessor=predecessor,
        fleet=fleet,
        configured_members=(apple, amd),
        profile="candidate",
        expected_commit=new_commit,
    )
    artifact_directory = tmp_path / "replacement"
    artifact_directory.mkdir()
    report = FreshInstallQualificationReport(
        qualification_id="replacement",
        profile="candidate",
        platform="mixed",
        hardware_class="mixed",
        started_at=datetime.now(UTC),
        install=InstallProvenance(
            mode="fresh_install",
            environment="fresh_install",
            expected_commit=new_commit,
        ),
    )

    class Journal:
        def __init__(self) -> None:
            self.stages: list[str] = []

        def stage(self, name: str) -> nullcontext[None]:
            self.stages.append(name)
            return nullcontext()

        def persist(self) -> None:
            pass

    journal = Journal()

    class Client:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def __enter__(self) -> "Client":
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def resolved_thinking_toggle_by_model(self) -> dict[str, bool]:
            return {}

        def resolved_image_input_by_model(self) -> dict[str, bool]:
            return {"mlx-community/Qwen3.5-2B-4bit": True}

        def find_placements_for_model(self, _model_id: str) -> list[PlacementResult]:
            return []

    class RuntimeMonitor:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def __enter__(self) -> "RuntimeMonitor":
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def raise_if_failed(self) -> None:
            pass

    primary_calls: list[str] = []

    class Dashboard:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def qualify(
            self, *, model_id: str, vision_contract: str, fixture: object
        ) -> DashboardJourneyOutcome:
            del vision_contract, fixture
            primary_calls.append(model_id)
            return DashboardJourneyOutcome(model_id=model_id, passed=True)

        def qualify_experience(
            self, *, model_id: str, expected_node_count: int
        ) -> DashboardExperienceEvidence:
            return DashboardExperienceEvidence(
                model_id=model_id,
                settings_opened=True,
                settings_saved=True,
                topology_expected_nodes=expected_node_count,
                topology_visible_nodes=expected_node_count,
                request_failure_visible=True,
                request_retry_passed=True,
                webkit_loaded=True,
                webkit_text_chat_passed=True,
                passed=True,
            )

    class Heartbeat:
        def raise_if_failed(self) -> None:
            pass

    current_vision = VisionFixtureEvidence(
        channel="api",
        fixture_sha256="3" * 64,
        code_sha256="4" * 64,
        expected_shape="square",
        expected_color="green",
        response_matched_code=True,
        response_matched_attribute=True,
        passed=True,
    )
    monkeypatch.setattr(fresh_install_module, "SkulkClient", Client)
    monkeypatch.setattr(fresh_install_module, "_FreshRuntimeMonitor", RuntimeMonitor)
    monkeypatch.setattr(fresh_install_module, "DashboardQualifier", Dashboard)
    monkeypatch.setattr(
        fresh_install_module,
        "assert_fresh_cluster",
        lambda *_args, **_kwargs: frozenset({"node-a", "node-b"}),
    )
    monkeypatch.setattr(
        fresh_install_module,
        "qualify_direct_text",
        lambda *_args, **_kwargs: SimpleNamespace(passed=True, response="ok"),
    )
    monkeypatch.setattr(
        fresh_install_module,
        "qualify_direct_vision",
        lambda *_args, **_kwargs: current_vision,
    )
    monkeypatch.setattr(
        fresh_install_module, "_wait_for_no_placement", lambda *_args, **_kwargs: None
    )

    qualifier = fresh_install_module.FreshInstallQualifier(
        HarnessConfig(fresh_install=FreshInstallConfig())
    )
    members = cast(
        list[fresh_install_module._PhysicalFleetMemberRuntime],  # pyright: ignore[reportPrivateUsage]
        [SimpleNamespace(target=apple), SimpleNamespace(target=amd)],
    )
    qualifier._qualify_fleet_models(  # pyright: ignore[reportPrivateUsage]
        api_base_url="http://127.0.0.1:42000",
        members=members,
        contract_members=members,
        expected_node_ids=frozenset({"node-a", "node-b"}),
        report=report,
        journal=cast(fresh_install_module._LifecycleJournal, journal),  # pyright: ignore[reportPrivateUsage]
        artifact_directory=artifact_directory,
        heartbeat=cast(AuthoritativeLeaseHeartbeat, Heartbeat()),
        dashboard_resumption_source=source,
    )

    assert primary_calls == ["mlx-community/Qwen3.5-2B-4bit"]
    assert {outcome.model_id for outcome in report.browser} == {
        "mlx-community/Qwen3.5-2B-4bit",
        "unsloth/Llama-3.2-1B-Instruct-GGUF",
    }
    assert report.dashboard_experience is not None
    assert report.dashboard_experience.passed
    assert report.cell_resumption is not None
    assert report.cell_resumption.passed
    assert "reuse completed model qualification: unsloth/Llama-3.2-1B-Instruct-GGUF" in journal.stages


def test_complete_e2e_uses_private_fresh_config_and_strips_product_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_commit = "a" * 40
    script_path = tmp_path / "battery.sh"
    script_path.write_text("#!/usr/bin/env bash\n")
    model_sets_path = tmp_path / "model-sets-source.yaml"
    model_sets_path.write_text("model_sets: {}\n")
    test_sets_path = tmp_path / "test-sets-source.yaml"
    test_sets_path.write_text("test_sets: {}\n")
    artifact_directory = tmp_path / "artifacts"
    artifact_directory.mkdir()
    report = FreshInstallQualificationReport(
        qualification_id="fresh-candidate-mixed-test",
        profile="candidate",
        platform="mixed",
        hardware_class="mixed",
        started_at=datetime.now(UTC),
        install=InstallProvenance(
            mode="fresh_install",
            environment="fresh_install",
            expected_commit=expected_commit,
        ),
        artifact_directory=artifact_directory,
    )

    class Journal:
        def persist(self) -> None:
            (artifact_directory / "fresh-install-report.json").write_text(
                report.model_dump_json()
            )

    class Heartbeat:
        def raise_if_failed(self) -> None:
            pass

    observed: dict[str, object] = {}

    class FakeProcess:
        pid = 12345
        returncode = 7

        def poll(self) -> int:
            return self.returncode

    def fake_popen(*_args: object, **kwargs: object) -> FakeProcess:
        environment = cast(dict[str, str], kwargs["env"])
        generated = load_config(Path(environment["SKULK_HARNESS_CONFIG"]))
        observed.update(
            {
                "environment": environment,
                "generated": generated,
            }
        )
        return FakeProcess()

    monkeypatch.setenv("SKULK_PRODUCT_OVERRIDE", "must-not-leak")
    monkeypatch.setattr(fresh_install_module.subprocess, "Popen", fake_popen)

    class StableRuntimeMonitor:
        def __enter__(self) -> "StableRuntimeMonitor":
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def raise_if_failed(self) -> None:
            pass

    monkeypatch.setattr(
        fresh_install_module,
        "_FreshRuntimeMonitor",
        lambda **_kwargs: StableRuntimeMonitor(),
    )
    config = HarnessConfig(
        output_dir=tmp_path / "runs",
        model_sets_path=model_sets_path,
        test_sets_path=test_sets_path,
        fresh_install=FreshInstallConfig(),
    )
    qualifier = fresh_install_module.FreshInstallQualifier(config)
    fleet = FreshInstallPhysicalFleet(
        hardware_class="mixed",
        eligible=True,
        member_targets=["apple", "amd"],
        entrypoint_target="apple",
        qualification_targets=["apple"],
        e2e_battery_script=script_path,
    )

    with pytest.raises(RuntimeError, match="result or provenance gate"):
        qualifier._run_complete_e2e_battery(  # pyright: ignore[reportPrivateUsage]
            api_base_url="http://127.0.0.1:42000",
            fleet=fleet,
            expected_node_ids=frozenset({"node-a", "node-b"}),
            expected_commit=expected_commit,
            report=report,
            journal=cast(fresh_install_module._LifecycleJournal, Journal()),  # pyright: ignore[reportPrivateUsage]
            artifact_directory=artifact_directory,
            heartbeat=cast(AuthoritativeLeaseHeartbeat, Heartbeat()),
        )

    environment = cast(dict[str, str], observed["environment"])
    assert "SKULK_PRODUCT_OVERRIDE" not in environment
    assert environment["SKULK_E2E_DELETE_STAGED_MODELS"] == "1"
    assert environment["SKULK_E2E_FAIL_FAST"] == "0"
    assert environment["SKULK_PUBLISH_RESULTS"] == "0"
    generated = cast(HarnessConfig, observed["generated"])
    assert generated.api_base_url == "http://127.0.0.1:42000"
    assert generated.fresh_install_report_path == (
        artifact_directory / "fresh-install-report.json"
    )
    assert generated.output_dir == artifact_directory / "complete-e2e" / "runs"
    model_sets_snapshot = artifact_directory / "complete-e2e" / "model-sets.yaml"
    test_sets_snapshot = artifact_directory / "complete-e2e" / "test-sets.yaml"
    assert generated.model_sets_path == model_sets_snapshot
    assert generated.test_sets_path == test_sets_snapshot
    assert model_sets_snapshot.read_bytes() == model_sets_path.read_bytes()
    assert test_sets_snapshot.read_bytes() == test_sets_path.read_bytes()
    assert model_sets_snapshot.stat().st_mode & 0o777 == 0o600
    assert test_sets_snapshot.stat().st_mode & 0o777 == 0o600

    class RunningProcess:
        pid = 12345
        returncode: int | None = None

        def poll(self) -> None:
            return None

    class FailedHeartbeat:
        def __init__(self) -> None:
            self.calls = 0

        def raise_if_failed(self) -> None:
            self.calls += 1
            if self.calls >= 2:
                raise LeaseHeartbeatError("authoritative renewal failed")

    running = RunningProcess()
    terminated: list[object] = []
    monkeypatch.setattr(
        fresh_install_module.subprocess,
        "Popen",
        lambda *_args, **_kwargs: running,
    )
    monkeypatch.setattr(
        fresh_install_module,
        "_terminate_process_group",
        terminated.append,
    )

    with pytest.raises(LeaseHeartbeatError, match="renewal failed"):
        qualifier._run_complete_e2e_battery(  # pyright: ignore[reportPrivateUsage]
            api_base_url="http://127.0.0.1:42000",
            fleet=fleet,
            expected_node_ids=frozenset({"node-a", "node-b"}),
            expected_commit=expected_commit,
            report=report,
            journal=cast(fresh_install_module._LifecycleJournal, Journal()),  # pyright: ignore[reportPrivateUsage]
            artifact_directory=artifact_directory,
            heartbeat=cast(AuthoritativeLeaseHeartbeat, FailedHeartbeat()),
        )

    assert terminated == [running]

    terminated.clear()

    class FailedRuntimeMonitor(StableRuntimeMonitor):
        def raise_if_failed(self) -> None:
            raise RuntimeError("exact fresh topology changed")

    monkeypatch.setattr(
        fresh_install_module,
        "_FreshRuntimeMonitor",
        lambda **_kwargs: FailedRuntimeMonitor(),
    )

    with pytest.raises(RuntimeError, match="topology changed"):
        qualifier._run_complete_e2e_battery(  # pyright: ignore[reportPrivateUsage]
            api_base_url="http://127.0.0.1:42000",
            fleet=fleet,
            expected_node_ids=frozenset({"node-a", "node-b"}),
            expected_commit=expected_commit,
            report=report,
            journal=cast(fresh_install_module._LifecycleJournal, Journal()),  # pyright: ignore[reportPrivateUsage]
            artifact_directory=artifact_directory,
            heartbeat=cast(AuthoritativeLeaseHeartbeat, Heartbeat()),
        )

    assert terminated == [running]


def test_release_matrix_holds_one_lease_across_physical_e2e_and_runpod(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_commit = "a" * 40
    events: list[str] = []
    apple = _whole_fleet_target("apple")
    amd = _whole_fleet_target("amd")
    nvidia = FreshInstallTarget(
        kind="runpod",
        platform="nvidia",
        hardware_class="nvidia-cuda",
        eligible=True,
        expected_backends=["llama_server-cuda"],
        vision_contract="unavailable",
        text_models=["text/model"],
    )
    config = HarnessConfig(
        api_base_url="http://restored.invalid",
        output_dir=tmp_path / "runs",
        fleet_lock=FleetLock(
            remote="git@example.invalid:coordination.git",
            holder="operator",
        ),
        fresh_install=FreshInstallConfig(
            targets={"apple": apple, "amd": amd, "nvidia": nvidia},
            physical_fleets={
                "release": FreshInstallPhysicalFleet(
                    hardware_class="mixed",
                    eligible=True,
                    member_targets=["apple", "amd"],
                    entrypoint_target="apple",
                    qualification_targets=["apple", "amd"],
                )
            },
            runpod=RunPodFreshInstallConfig(
                ssh_public_key_file=tmp_path / "key.pub",
                ssh_private_key_file=tmp_path / "key",
                image_name="nvidia/cuda:12.8.1-devel-ubuntu24.04",
                gpu_type_ids=["NVIDIA L4"],
            ),
        ),
    )

    class FakeStore:
        def __init__(self, _config: FleetLock) -> None:
            pass

        def acquire(self, **_kwargs: object) -> LeaseOutcome:
            events.append("acquire")
            return LeaseOutcome(True, FleetLease(state="held"), "acquired")

        def release(self) -> LeaseOutcome:
            events.append("release")
            return LeaseOutcome(True, FleetLease(), "released")

    class FakeHeartbeat:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def start(self) -> None:
            events.append("heartbeat-start")

        def stop(self) -> None:
            events.append("heartbeat-stop")

        def raise_if_failed(self) -> None:
            pass

        def emergency_extend(self, *, ttl_s: float) -> FleetLease:
            del ttl_s
            events.append("emergency-extend")
            return FleetLease(state="held")

    monkeypatch.setattr(fresh_install_module, "FleetLockStore", FakeStore)
    monkeypatch.setattr(
        fresh_install_module,
        "AuthoritativeLeaseHeartbeat",
        FakeHeartbeat,
    )
    monkeypatch.setattr(
        fresh_install_module,
        "_assert_restored_fleet_clean_through_target",
        lambda *_args, **_kwargs: events.append("audit"),
    )
    qualifier = fresh_install_module.FreshInstallQualifier(config)

    physical_report = FreshInstallQualificationReport(
        qualification_id="fresh-candidate-mixed-test",
        profile="candidate",
        platform="mixed",
        hardware_class="mixed",
        started_at=datetime.now(UTC),
        install=InstallProvenance(
            mode="fresh_install",
            environment="fresh_install",
            expected_commit=expected_commit,
        ),
        members=[
            FreshInstallMemberEvidence(
                ordinal=1,
                platform="apple",
                hardware_class="apple",
            ),
            FreshInstallMemberEvidence(
                ordinal=2,
                platform="amd",
                hardware_class="amd",
            ),
        ],
        e2e_battery=FreshInstallE2EBatteryEvidence(
            script_sha256="digest",
            cell_count=33,
            completed_cell_count=33,
            report_count=33,
            result_count=193,
            passed_result_count=193,
            failed_result_count=0,
            issue_count=0,
            fresh_provenance_report_count=33,
            expected_commit_report_count=33,
            live_commit_report_count=33,
            exact_topology_report_count=33,
            passed=True,
        ),
    ).finish(passed=True)
    runpod_report = FreshInstallQualificationReport(
        qualification_id="fresh-candidate-nvidia-test",
        profile="candidate",
        platform="nvidia",
        hardware_class="nvidia-cuda",
        started_at=datetime.now(UTC),
        install=InstallProvenance(
            mode="fresh_install",
            environment="fresh_install",
            expected_commit=expected_commit,
        ),
    ).finish(passed=True)

    def qualify_physical_fleet(**kwargs: object) -> FreshInstallQualificationReport:
        assert kwargs["expected_commit"] == expected_commit
        assert kwargs["shared_heartbeat"] is not None
        events.append("physical")
        return physical_report

    def qualify_target(**kwargs: object) -> FreshInstallQualificationReport:
        assert kwargs["expected_commit"] == expected_commit
        assert kwargs["heartbeat"] is not None
        events.append("runpod")
        return runpod_report

    monkeypatch.setattr(qualifier, "qualify_physical_fleet", qualify_physical_fleet)
    monkeypatch.setattr(qualifier, "qualify_target", qualify_target)

    report = qualifier.qualify_release_matrix(
        profile="candidate",
        expected_commit=expected_commit,
    )

    assert report.passed
    assert report.lease_released
    assert events == [
        "acquire",
        "heartbeat-start",
        "physical",
        "runpod",
        "audit",
        "heartbeat-stop",
        "release",
    ]

    events.clear()

    def interrupt_after_acquisition(
        **_kwargs: object,
    ) -> FreshInstallQualificationReport:
        events.append("physical")
        os.kill(os.getpid(), signal.SIGINT)
        raise AssertionError("signal guard did not stop product work")

    monkeypatch.setattr(
        qualifier,
        "qualify_physical_fleet",
        interrupt_after_acquisition,
    )
    interrupted = qualifier.qualify_release_matrix(
        profile="candidate",
        expected_commit=expected_commit,
    )

    assert not interrupted.passed
    assert interrupted.lease_released
    assert events == [
        "acquire",
        "heartbeat-start",
        "physical",
        "heartbeat-stop",
        "release",
    ]
    assert any("interrupted" in issue.message for issue in interrupted.issues)

    events.clear()
    monkeypatch.setattr(qualifier, "qualify_physical_fleet", qualify_physical_fleet)

    def fail_restoration_audit(*_args: object, **_kwargs: object) -> None:
        events.append("audit")
        raise RuntimeError("restored topology incomplete")

    monkeypatch.setattr(
        fresh_install_module,
        "_assert_restored_fleet_clean_through_target",
        fail_restoration_audit,
    )
    failed_audit = qualifier.qualify_release_matrix(
        profile="candidate",
        expected_commit=expected_commit,
    )

    assert not failed_audit.passed
    assert not failed_audit.lease_released
    assert failed_audit.critical_recovery_required
    assert events == [
        "acquire",
        "heartbeat-start",
        "physical",
        "runpod",
        "audit",
        "heartbeat-stop",
        "emergency-extend",
    ]
    assert any(
        "composite audit failed" in issue.message for issue in failed_audit.issues
    )


def test_release_matrix_rejects_missing_matrix_input_before_lease_acquisition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stale matrix path must fail before any fleet lifecycle mutation."""

    store_constructed = False

    class ForbiddenStore:
        def __init__(self, _config: FleetLock) -> None:
            nonlocal store_constructed
            store_constructed = True

    monkeypatch.setattr(fresh_install_module, "FleetLockStore", ForbiddenStore)
    config = HarnessConfig(
        output_dir=tmp_path / "runs",
        model_sets_path=tmp_path / "deleted-worktree" / "model-sets.yaml",
        test_sets_path=Path("configs/test_sets.yaml"),
        fleet_lock=FleetLock(remote="private", holder="operator"),
        fresh_install=FreshInstallConfig(
            targets={
                "apple": _whole_fleet_target("apple"),
                "amd": _whole_fleet_target("amd"),
                "nvidia": FreshInstallTarget(
                    kind="runpod",
                    platform="nvidia",
                    hardware_class="nvidia-cuda",
                    eligible=True,
                    expected_backends=["llama_server-cuda"],
                    vision_contract="unavailable",
                    text_models=["text/model"],
                ),
            },
            physical_fleets={
                "release": FreshInstallPhysicalFleet(
                    hardware_class="mixed",
                    eligible=True,
                    member_targets=["apple", "amd"],
                    entrypoint_target="apple",
                    qualification_targets=["apple", "amd"],
                )
            },
            runpod=RunPodFreshInstallConfig(
                ssh_public_key_file=tmp_path / "key.pub",
                ssh_private_key_file=tmp_path / "key",
                image_name="nvidia/cuda:12.8.1-devel-ubuntu24.04",
                gpu_type_ids=["NVIDIA L4"],
            ),
        ),
    )

    with pytest.raises(FileNotFoundError, match="model-set matrix is missing"):
        fresh_install_module.FreshInstallQualifier(config).qualify_release_matrix(
            profile="candidate",
            expected_commit="a" * 40,
        )

    assert not store_constructed


def test_release_matrix_refuses_multiple_partial_physical_fleets(
    tmp_path: Path,
) -> None:
    apple_one = _whole_fleet_target("apple")
    apple_two = _whole_fleet_target("apple")
    amd_one = _whole_fleet_target("amd")
    amd_two = _whole_fleet_target("amd")
    nvidia = FreshInstallTarget(
        kind="runpod",
        platform="nvidia",
        hardware_class="nvidia-cuda",
        eligible=True,
        expected_backends=["llama_server-cuda"],
        vision_contract="unavailable",
        text_models=["text/model"],
    )
    config = HarnessConfig(
        output_dir=tmp_path / "runs",
        fleet_lock=FleetLock(remote="private", holder="operator"),
        fresh_install=FreshInstallConfig(
            targets={
                "apple-one": apple_one,
                "apple-two": apple_two,
                "amd-one": amd_one,
                "amd-two": amd_two,
                "nvidia": nvidia,
            },
            physical_fleets={
                "apple-only": FreshInstallPhysicalFleet(
                    hardware_class="apple",
                    eligible=True,
                    member_targets=["apple-one", "apple-two"],
                    entrypoint_target="apple-one",
                    qualification_targets=["apple-one"],
                ),
                "amd-only": FreshInstallPhysicalFleet(
                    hardware_class="amd",
                    eligible=True,
                    member_targets=["amd-one", "amd-two"],
                    entrypoint_target="amd-one",
                    qualification_targets=["amd-one"],
                ),
            },
            runpod=RunPodFreshInstallConfig(
                ssh_public_key_file=tmp_path / "key.pub",
                ssh_private_key_file=tmp_path / "key",
                image_name="nvidia/cuda:12.8.1-devel-ubuntu24.04",
                gpu_type_ids=["NVIDIA L4"],
            ),
        ),
    )

    with pytest.raises(ValueError, match="exactly one eligible whole physical fleet"):
        fresh_install_module.FreshInstallQualifier(config).qualify_release_matrix(
            profile="candidate",
            expected_commit="a" * 40,
        )


def test_physical_fleet_accepts_normal_networking_and_composes_platforms() -> None:
    config = FreshInstallConfig(
        required_platforms=["apple", "amd"],
        targets={
            "apple-1": _whole_fleet_target("apple"),
            "apple-2": _whole_fleet_target("apple"),
            "amd-1": _whole_fleet_target("amd"),
        },
        physical_fleets={
            "release-fleet": FreshInstallPhysicalFleet(
                hardware_class="mixed-three-node",
                eligible=True,
                member_targets=["apple-1", "apple-2", "amd-1"],
                entrypoint_target="apple-1",
                qualification_targets=["apple-1", "amd-1"],
            )
        },
    )

    selected_fleets = config.eligible_physical_fleets()
    assert [name for name, _fleet in selected_fleets] == ["release-fleet"]
    assert [
        name for name, _target in config.physical_fleet_targets(selected_fleets[0][1])
    ] == ["apple-1", "apple-2", "amd-1"]
    config.assert_complete_release_matrix([], selected_fleets)


def test_physical_fleet_can_route_complete_e2e_through_another_fresh_member(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fleet = FreshInstallPhysicalFleet(
        hardware_class="mixed-two-node",
        eligible=True,
        member_targets=["apple-1", "amd-1"],
        entrypoint_target="apple-1",
        e2e_entrypoint_target="amd-1",
        qualification_targets=["apple-1", "amd-1"],
    )
    config = HarnessConfig(
        output_dir=tmp_path / "runs",
        fresh_install=FreshInstallConfig(
            required_platforms=["apple", "amd"],
            targets={
                "apple-1": _whole_fleet_target("apple"),
                "amd-1": _whole_fleet_target("amd"),
            },
            physical_fleets={"release": fleet},
        ),
    )
    qualifier = fresh_install_module.FreshInstallQualifier(config)

    def capture_entrypoints(**kwargs: object) -> FreshInstallQualificationReport:
        entrypoint = cast(_PhysicalFleetMemberRuntime, kwargs["entrypoint"])
        e2e_entrypoint = cast(
            _PhysicalFleetMemberRuntime,
            kwargs["e2e_entrypoint"],
        )
        assert entrypoint.target_name == "apple-1"
        assert e2e_entrypoint.target_name == "amd-1"
        return cast(FreshInstallQualificationReport, kwargs["report"])

    monkeypatch.setattr(qualifier, "_qualify_physical_fleet", capture_entrypoints)

    qualifier.qualify_physical_fleet(
        fleet_name="release",
        fleet=fleet,
        profile="candidate",
        expected_commit="a" * 40,
    )


def test_physical_fleet_release_coverage_uses_only_qualification_targets() -> None:
    config = FreshInstallConfig(
        required_platforms=["apple", "amd"],
        targets={
            "apple-contract": _whole_fleet_target("apple"),
            "amd-capacity-only": _whole_fleet_target("amd"),
        },
        physical_fleets={
            "release-fleet": FreshInstallPhysicalFleet(
                hardware_class="mixed-two-node",
                eligible=True,
                member_targets=["apple-contract", "amd-capacity-only"],
                entrypoint_target="apple-contract",
                qualification_targets=["apple-contract"],
            )
        },
    )

    with pytest.raises(ValueError, match="amd"):
        config.assert_complete_release_matrix([], config.eligible_physical_fleets())


def test_physical_fleet_rejects_nonmember_contract_and_isolated_member() -> None:
    with pytest.raises(ValidationError, match="qualification_targets must be members"):
        FreshInstallPhysicalFleet(
            hardware_class="mixed",
            eligible=True,
            member_targets=["apple-1", "amd-1"],
            entrypoint_target="apple-1",
            qualification_targets=["not-a-member"],
        )

    with pytest.raises(ValidationError, match="e2e_entrypoint_target must be a member"):
        FreshInstallPhysicalFleet(
            hardware_class="mixed",
            eligible=True,
            member_targets=["apple-1", "amd-1"],
            entrypoint_target="apple-1",
            e2e_entrypoint_target="not-a-member",
            qualification_targets=["apple-1", "amd-1"],
        )

    isolated = _physical_target()
    with pytest.raises(ValidationError, match="whole_fleet_member=true"):
        FreshInstallConfig(
            targets={
                "apple-1": isolated,
                "amd-1": _whole_fleet_target("amd"),
            },
            physical_fleets={
                "release-fleet": FreshInstallPhysicalFleet(
                    hardware_class="mixed",
                    eligible=True,
                    member_targets=["apple-1", "amd-1"],
                    entrypoint_target="apple-1",
                    qualification_targets=["apple-1", "amd-1"],
                )
            },
        )


def test_member_operations_do_not_swallow_recovery_interrupt() -> None:
    target = _whole_fleet_target("apple")
    member = _PhysicalFleetMemberRuntime(
        ordinal=1,
        target_name="apple-1",
        target=target,
        controller=SshTargetController(target),
    )

    def interrupted(_member: _PhysicalFleetMemberRuntime) -> None:
        raise QualificationInterruptedError("stop now")

    with pytest.raises(QualificationInterruptedError, match="stop now"):
        _run_member_operations([member], interrupted)


def test_member_operations_propagate_lease_failure_immediately() -> None:
    target = _whole_fleet_target("apple")
    members = [
        _PhysicalFleetMemberRuntime(
            ordinal=ordinal,
            target_name=f"apple-{ordinal}",
            target=target,
            controller=SshTargetController(target),
        )
        for ordinal in (1, 2)
    ]
    attempted: list[int] = []

    def heartbeat_failed(member: _PhysicalFleetMemberRuntime) -> None:
        attempted.append(member.ordinal)
        raise LeaseHeartbeatError("lease ownership lost")

    with pytest.raises(LeaseHeartbeatError, match="lease ownership lost"):
        _run_member_operations(members, heartbeat_failed)
    assert attempted == [1]


def test_declared_topology_rejects_substituted_member_view() -> None:
    declared = frozenset({"node-a", "node-b", "node-c"})

    assert (
        _assert_declared_member_topologies(
            expected_node_count=3,
            local_node_ids=declared,
            member_observed_node_ids=(declared, declared, declared),
        )
        == declared
    )
    with pytest.raises(RuntimeError, match=r"mismatched member views \[2\]"):
        _assert_declared_member_topologies(
            expected_node_count=3,
            local_node_ids=declared,
            member_observed_node_ids=(
                declared,
                frozenset({"node-a", "node-b", "incidental-node"}),
                declared,
            ),
        )


def test_temporary_home_uses_the_target_home_filesystem() -> None:
    commands: list[str] = []

    class FakeController:
        def run(
            self,
            command: str,
            *,
            timeout_s: float | None = None,
        ) -> subprocess.CompletedProcess[str]:
            assert timeout_s == 30
            commands.append(command)
            return subprocess.CompletedProcess(
                [],
                0,
                "/home/operator/.skulk-fresh.a1B2c3",
                "",
            )

    temporary_root = fresh_install_module.FreshInstallQualifier._create_temporary_home(  # pyright: ignore[reportPrivateUsage]
        cast(SshTargetController, FakeController())
    )

    assert temporary_root == "/home/operator/.skulk-fresh.a1B2c3"
    assert 'mktemp -d "$HOME/.skulk-fresh.XXXXXX"' in commands[0]
    assert "/tmp/skulk-fresh" not in commands[0]


@pytest.mark.parametrize(
    "unsafe_root",
    [
        "/tmp/skulk-fresh.a1B2c3",
        "/home/operator/not-skulk.a1B2c3",
        "relative/.skulk-fresh.a1B2c3",
        "/home/operator/.skulk-fresh.a1B2c3\n/untrusted",
    ],
)
def test_temporary_home_rejects_an_unsafe_remote_root(unsafe_root: str) -> None:
    class FakeController:
        def run(
            self,
            _command: str,
            *,
            timeout_s: float | None = None,
        ) -> subprocess.CompletedProcess[str]:
            assert timeout_s == 30
            return subprocess.CompletedProcess([], 0, unsafe_root, "")

    with pytest.raises(RuntimeError, match="unsafe temporary root"):
        fresh_install_module.FreshInstallQualifier._create_temporary_home(  # pyright: ignore[reportPrivateUsage]
            cast(SshTargetController, FakeController())
        )


def test_temporary_install_cleanup_retries_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Slow remote process teardown should not become a false recovery failure."""

    verification_attempts = 0

    class FakeController:
        def run(
            self,
            command: str,
            *,
            timeout_s: float | None = None,
            check: bool = True,
        ) -> subprocess.CompletedProcess[str]:
            nonlocal verification_attempts
            del timeout_s, check
            if command.startswith("test ! -e "):
                verification_attempts += 1
                if verification_attempts == 1:
                    raise subprocess.CalledProcessError(1, command)
            return subprocess.CompletedProcess([], 0, "", "")

    monkeypatch.setattr(fresh_install_module.time, "sleep", lambda _seconds: None)
    qualifier = fresh_install_module.FreshInstallQualifier(
        HarnessConfig(
            output_dir=tmp_path / "runs",
            fresh_install=FreshInstallConfig(
                targets={"amd": _whole_fleet_target("amd")}
            ),
        )
    )
    member = _PhysicalFleetMemberRuntime(
        ordinal=1,
        target_name="amd",
        target=_whole_fleet_target("amd"),
        controller=cast(SshTargetController, FakeController()),
        temporary_root="/home/operator/.skulk-fresh.cleanup-test",
    )

    qualifier._cleanup_physical_fleet_member(member)  # pyright: ignore[reportPrivateUsage]

    assert verification_attempts == 2
    assert member.temporary_root is None


def test_restoration_rejects_asymmetric_member_topology(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = OriginalTargetState(
        git_commit="commit-a",
        git_status="clean",
        config_sha256={},
        process_arguments=["uv run skulk"],
        service_status="running",
        api_node_id="old-node",
        cluster_node_count=2,
    )

    class FakeController:
        def run(self, *_args: object, **_kwargs: object) -> None:
            pass

        def restore_original_config_files(
            self,
            _snapshot: RecoverySnapshot,
        ) -> None:
            pass

        def verify_restored_state(
            self,
            _original: OriginalTargetState,
            *,
            api_node_id: str | None,
            cluster_node_count: int | None,
        ) -> list[str]:
            assert api_node_id is not None
            assert cluster_node_count == 2
            return []

    members = [
        _PhysicalFleetMemberRuntime(
            ordinal=ordinal,
            target_name=f"apple-{ordinal}",
            target=_whole_fleet_target("apple"),
            controller=cast(SshTargetController, FakeController()),
            local_port=52000 + ordinal,
            snapshot=RecoverySnapshot(
                remote_path="/private/recovery.tar.gz",
                remote_sha256="remote-digest",
                controller_path=tmp_path / f"recovery-{ordinal}.tar.gz",
                controller_sha256="controller-digest",
                original=original,
            ),
            service_stopped=True,
        )
        for ordinal in (1, 2)
    ]
    monkeypatch.setattr(
        fresh_install_module,
        "_wait_for_restored_declared_topology",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError("mismatched member views [2]")
        ),
    )

    class Heartbeat:
        def raise_if_failed(self) -> None:
            pass

    class FakeJournal:
        def stage(self, _name: str) -> object:
            return nullcontext()

        def persist(self) -> None:
            pass

    report = _report_with([]).model_copy(
        update={
            "members": [
                FreshInstallMemberEvidence(
                    ordinal=ordinal,
                    platform="apple",
                    hardware_class="apple-hardware",
                )
                for ordinal in (1, 2)
            ]
        }
    )
    qualifier = fresh_install_module.FreshInstallQualifier(
        HarnessConfig(fresh_install=FreshInstallConfig())
    )

    with pytest.raises(RuntimeError, match=r"mismatched member views \[2\]"):
        qualifier._restore_physical_fleet(  # pyright: ignore[reportPrivateUsage]
            members=members,
            report=report,
            journal=cast(fresh_install_module._LifecycleJournal, FakeJournal()),  # pyright: ignore[reportPrivateUsage]
            heartbeat=cast(AuthoritativeLeaseHeartbeat, Heartbeat()),
        )
    assert [member.restored for member in report.members] == [None, None]


def test_restored_topology_wait_retries_until_every_member_view_agrees(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    members = [
        _PhysicalFleetMemberRuntime(
            ordinal=ordinal,
            target_name=f"apple-{ordinal}",
            target=_whole_fleet_target("apple"),
            controller=SshTargetController(_whole_fleet_target("apple")),
            local_port=54000 + ordinal,
        )
        for ordinal in (1, 2)
    ]
    state_calls = 0

    class FakeSkulkClient:
        def __init__(self, api_base_url: str) -> None:
            self.api_base_url = api_base_url

        def __enter__(self) -> "FakeSkulkClient":
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def get_node_id(self) -> str:
            return "node-a" if self.api_base_url.endswith("54001") else "node-b"

        def get_state(self) -> dict[str, object]:
            nonlocal state_calls
            state_calls += 1
            if state_calls == 1:
                observed = {"node-a", "retiring-node"}
            else:
                observed = {"node-a", "node-b"}
            return {"nodeResources": dict.fromkeys(observed, {})}

    class Heartbeat:
        def __init__(self) -> None:
            self.calls = 0

        def raise_if_failed(self) -> None:
            self.calls += 1
            if self.calls >= 2:
                raise LeaseHeartbeatError("renewal failed during recovery")

    heartbeat = Heartbeat()
    monkeypatch.setattr(fresh_install_module, "SkulkClient", FakeSkulkClient)
    monkeypatch.setattr(fresh_install_module.time, "sleep", lambda _seconds: None)

    observations = fresh_install_module._wait_for_restored_declared_topology(  # pyright: ignore[reportPrivateUsage]
        members,
        timeout_s=10,
        poll_interval_s=0.01,
        heartbeat=cast(AuthoritativeLeaseHeartbeat, heartbeat),
    )

    assert state_calls == 4
    assert [node_id for _, node_id, _, _ in observations] == ["node-a", "node-b"]
    assert all(
        observed == frozenset({"node-a", "node-b"})
        for _, _, _, observed in observations
    )
    assert heartbeat.calls >= 6


def test_restored_topology_wait_times_out_on_persistent_member_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    members = [
        _PhysicalFleetMemberRuntime(
            ordinal=ordinal,
            target_name=f"apple-{ordinal}",
            target=_whole_fleet_target("apple"),
            controller=SshTargetController(_whole_fleet_target("apple")),
            local_port=55000 + ordinal,
        )
        for ordinal in (1, 2)
    ]

    class FakeSkulkClient:
        def __init__(self, api_base_url: str) -> None:
            self.api_base_url = api_base_url

        def __enter__(self) -> "FakeSkulkClient":
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def get_node_id(self) -> str:
            return "node-a" if self.api_base_url.endswith("55001") else "node-b"

        def get_state(self) -> dict[str, object]:
            observed = (
                {"node-a", "node-b"}
                if self.api_base_url.endswith("55001")
                else {"node-a", "incidental-node"}
            )
            return {"nodeResources": dict.fromkeys(observed, {})}

    class Heartbeat:
        def raise_if_failed(self) -> None:
            pass

    monotonic_values = iter((0.0, 0.0, 1.0))
    monkeypatch.setattr(fresh_install_module, "SkulkClient", FakeSkulkClient)
    monkeypatch.setattr(
        fresh_install_module.time,
        "monotonic",
        lambda: next(monotonic_values),
    )
    monkeypatch.setattr(fresh_install_module.time, "sleep", lambda _seconds: None)

    with pytest.raises(TimeoutError, match="did not converge"):
        fresh_install_module._wait_for_restored_declared_topology(  # pyright: ignore[reportPrivateUsage]
            members,
            timeout_s=0.5,
            poll_interval_s=0.01,
            heartbeat=cast(AuthoritativeLeaseHeartbeat, Heartbeat()),
        )


def test_fresh_runtime_evidence_rejects_asymmetric_member_topology(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    members = [
        _PhysicalFleetMemberRuntime(
            ordinal=ordinal,
            target_name=f"apple-{ordinal}",
            target=_whole_fleet_target("apple"),
            controller=SshTargetController(_whole_fleet_target("apple")),
            local_port=53000 + ordinal,
        )
        for ordinal in (1, 2)
    ]
    local_ids = {
        "http://127.0.0.1:53001": ("node-a", 2),
        "http://127.0.0.1:53002": ("node-b", 2),
    }
    member_views = {
        "http://127.0.0.1:53001": frozenset({"node-a", "node-b"}),
        "http://127.0.0.1:53002": frozenset({"node-a", "incidental-node"}),
    }
    monkeypatch.setattr(
        fresh_install_module,
        "_wait_for_api_identity",
        lambda api_base_url, **_kwargs: local_ids[api_base_url],
    )
    monkeypatch.setattr(
        fresh_install_module,
        "_wait_for_exact_cluster",
        lambda api_base_url, **_kwargs: member_views[api_base_url],
    )

    class FakeSkulkClient:
        def __init__(self, api_base_url: str) -> None:
            self.api_base_url = api_base_url

        def __enter__(self) -> "FakeSkulkClient":
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def get_state(self) -> dict[str, object]:
            node_id = local_ids[self.api_base_url][0]
            return {
                "nodeResources": {
                    node_id: {
                        "backends": ["mlx"],
                        "dataTransport": "zenoh",
                    }
                }
            }

    monkeypatch.setattr(fresh_install_module, "SkulkClient", FakeSkulkClient)
    monkeypatch.setattr(
        fresh_install_module.httpx,
        "get",
        lambda *_args, **_kwargs: httpx.Response(
            200,
            text='<html><div id="root"></div></html>',
        ),
    )
    report = _report_with([]).model_copy(
        update={
            "members": [
                FreshInstallMemberEvidence(
                    ordinal=ordinal,
                    platform="apple",
                    hardware_class="apple-hardware",
                )
                for ordinal in (1, 2)
            ]
        }
    )
    qualifier = fresh_install_module.FreshInstallQualifier(
        HarnessConfig(fresh_install=FreshInstallConfig())
    )

    with pytest.raises(RuntimeError, match=r"mismatched member views \[2\]"):
        qualifier._record_member_runtime_evidence(  # pyright: ignore[reportPrivateUsage]
            members=members,
            expected_node_count=2,
            report=report,
        )


def test_target_contract_rejects_adaptive_vision_skip() -> None:
    with pytest.raises(ValidationError, match="positive vision"):
        FreshInstallTarget(
            kind="physical",
            platform="apple",
            hardware_class="apple-silicon",
            eligible=True,
            ssh_host="alias",
            service_stop_command="stop",
            service_start_command="start",
            isolation_enter_command="isolate",
            isolation_exit_command="restore network",
            expected_backends=["mlx"],
            vision_contract="positive",
        )
    with pytest.raises(ValidationError, match="cannot list vision_models"):
        FreshInstallTarget(
            kind="runpod",
            platform="nvidia",
            hardware_class="cuda",
            eligible=True,
            expected_backends=["llama_server", "llama_server-cuda"],
            vision_contract="unavailable",
            vision_models=["not-allowed"],
        )
    with pytest.raises(ValidationError, match="reversible Skulk-network isolation"):
        FreshInstallTarget(
            kind="physical",
            platform="amd",
            hardware_class="amd-linux",
            eligible=True,
            ssh_host="alias",
            service_stop_command="stop",
            service_start_command="start",
            expected_backends=["llama_server"],
            vision_contract="unavailable",
            text_models=["unsloth/Llama-3.2-1B-Instruct-GGUF"],
        )


def test_dashboard_audio_requires_a_real_dashboard_and_mlx_audio() -> None:
    contract = DashboardAudioContract(
        speech_synthesis_model="org/tts",
        transcription_model="org/stt",
    )
    with pytest.raises(ValidationError, match="requires mlx_audio"):
        FreshInstallTarget(
            kind="runpod",
            platform="nvidia",
            hardware_class="cuda",
            eligible=True,
            expected_backends=["llama_server", "llama_server-cuda"],
            vision_contract="unavailable",
            text_models=["org/chat"],
            dashboard_audio=contract,
        )
    with pytest.raises(
        ValidationError,
        match="eligible release qualification targets must require the dashboard",
    ):
        FreshInstallTarget(
            kind="physical",
            platform="apple",
            hardware_class="apple",
            eligible=True,
            ssh_host="alias",
            service_stop_command="stop",
            service_start_command="start",
            isolation_enter_command="isolate",
            isolation_exit_command="restore",
            expected_backends=["mlx", "mlx_audio"],
            vision_contract="unavailable",
            text_models=["org/chat"],
            dashboard_contract="absent",
            dashboard_audio=contract,
        )

    target = FreshInstallTarget(
        kind="physical",
        platform="apple",
        hardware_class="apple",
        eligible=True,
        ssh_host="alias",
        service_stop_command="stop",
        service_start_command="start",
        isolation_enter_command="isolate",
        isolation_exit_command="restore",
        expected_backends=["mlx", "mlx_audio"],
        vision_contract="unavailable",
        text_models=["org/chat"],
        dashboard_audio=contract,
    )
    assert target.dashboard_audio == contract


def test_served_engine_contract_must_name_an_expected_backend() -> None:
    with pytest.raises(
        ValidationError,
        match="served_engine_contract backend must be listed",
    ):
        FreshInstallTarget(
            kind="runpod",
            platform="nvidia",
            hardware_class="cuda",
            eligible=True,
            expected_backends=["llama_server", "llama_server-cuda"],
            served_engine_contract=ServedEngineContract(backend="llama_server-vulkan"),
            vision_contract="unavailable",
            text_models=["unsloth/Llama-3.2-1B-Instruct-GGUF"],
        )


def test_llama_server_process_contract_reads_effective_flags() -> None:
    listing = (
        "  4321 /tmp/skulk-fresh.abc/home/.cache/skulk/llama-server "
        "--model /tmp/skulk-fresh.abc/home/model.gguf "
        "--parallel 16 --kv-unified\n"
    )

    assert _llama_server_process_contract(
        listing,
        installation_root="/tmp/skulk-fresh.abc",
    ) == (4321, 16, True)


def test_llama_server_process_contract_rejects_ambiguous_children() -> None:
    listing = "\n".join(
        [
            "4321 /tmp/skulk-fresh.abc/home/bin/llama-server --parallel 16",
            "4322 /tmp/skulk-fresh.abc/home/bin/llama-server --parallel 16",
        ]
    )

    with pytest.raises(RuntimeError, match="exactly one"):
        _llama_server_process_contract(
            listing,
            installation_root="/tmp/skulk-fresh.abc",
        )


def test_served_engine_probe_detects_runner_replacement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    listings = [
        ("4321 /tmp/skulk-fresh.abc/home/bin/llama-server --parallel 16 --kv-unified"),
        ("9876 /tmp/skulk-fresh.abc/home/bin/llama-server --parallel 16 --kv-unified"),
    ]

    class FakeController:
        def run(
            self,
            _command: str,
            *,
            timeout_s: float | None = None,
        ) -> subprocess.CompletedProcess[str]:
            del timeout_s
            return subprocess.CompletedProcess([], 0, listings.pop(0), "")

    monkeypatch.setattr(
        fresh_install_module,
        "_run_served_engine_overlap_probe",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        fresh_install_module,
        "_served_engine_envelope",
        lambda **_kwargs: (4, True),
    )

    evidence = _qualify_served_engine(
        controller=cast(SshTargetController, FakeController()),
        installation_root="/tmp/skulk-fresh.abc",
        api_base_url="http://example.invalid",
        model_id="model",
        contract=ServedEngineContract(
            backend="llama_server-vulkan",
            parallel=16,
            kv_unified=True,
            probe_concurrency=4,
        ),
        request_timeout_s=1,
        stream_read_timeout_s=1,
    )

    assert evidence.runner_survived is False
    assert evidence.passed is False


def test_served_engine_envelope_requires_matching_backend_and_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = httpx.Response(
        200,
        json={
            "envelopes": [
                {
                    "modelId": "model",
                    "backend": "llama_server-vulkan",
                    "batches": True,
                    "buckets": [
                        {"concurrency": 1},
                        {"concurrency": 4},
                    ],
                },
                {
                    "modelId": "different",
                    "backend": "llama_server-vulkan",
                    "batches": True,
                    "buckets": [{"concurrency": 99}],
                },
            ]
        },
        request=httpx.Request("GET", "http://example.invalid"),
    )
    monkeypatch.setattr(
        fresh_install_module.httpx, "get", lambda *_args, **_kw: response
    )

    assert _served_engine_envelope(
        api_base_url="http://example.invalid",
        model_id="model",
        backend="llama_server-vulkan",
        request_timeout_s=1,
    ) == (4, True)


def test_fresh_summary_includes_publishable_served_engine_evidence() -> None:
    report = _report_with([])
    report.served_engines.append(
        ServedEngineEvidence(
            model_id="model",
            backend="llama_server-vulkan",
            expected_parallel=16,
            observed_parallel=16,
            kv_unified_required=True,
            kv_unified_observed=True,
            probe_concurrency=4,
            maximum_observed_active=4,
            batching_reported=True,
            runner_survived=True,
            passed=True,
        )
    )

    summary = _fresh_install_markdown(report)

    assert "parallel `16` (expected `16`)" in summary
    assert "maximum active `4`" in summary
    assert "survived `True`" in summary


def test_fresh_summary_includes_dashboard_release_and_audio_evidence() -> None:
    report = _report_with([]).model_copy(
        update={
            "dashboard_experience": DashboardExperienceEvidence(
                model_id="org/chat",
                settings_opened=True,
                settings_saved=True,
                topology_expected_nodes=5,
                topology_visible_nodes=5,
                request_failure_visible=True,
                request_retry_passed=True,
                webkit_loaded=True,
                webkit_text_chat_passed=True,
                passed=True,
            ),
            "dashboard_audio": DashboardAudioEvidence(
                speech_synthesis_model="org/tts",
                transcription_model="org/stt",
                synthesis_audio_bytes=4096,
                replay_request_count=2,
                replay_voice_pinned=True,
                replay_language_matched=True,
                replay_inputs_matched=True,
                transcription_request_observed=True,
                transcript_matched=True,
                passed=True,
            ),
        }
    )

    summary = _fresh_install_markdown(report)

    assert "Settings opened/saved `True/True`" in summary
    assert "topology `5/5`" in summary
    assert "WebKit load/chat `True/True`" in summary
    assert "Audio `org/tts` -> `org/stt`" in summary
    assert "TTS bytes `4096`" in summary
    assert "replay requests `2`" in summary
    assert "replay voice/language/inputs `True/True/True`" in summary


def test_heartbeat_must_not_exceed_one_third_of_ttl() -> None:
    with pytest.raises(ValidationError, match="one third"):
        FreshInstallConfig(lease_ttl_s=90, lease_heartbeat_s=31)
    assert FreshInstallConfig(lease_ttl_s=90).resolved_lease_heartbeat_s == 30


def test_fresh_runtime_contract_requires_a_stable_one_node_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A peer arriving just after startup must fail before model work begins."""

    class PeerJoiningClient(_StubContractClient):
        state_reads = 0

        def __enter__(self) -> "PeerJoiningClient":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def get_state(self) -> dict[str, object]:
            state = super().get_state()
            self.state_reads += 1
            if self.state_reads > 1:
                resources = cast(dict[str, object], state["nodeResources"])
                identities = cast(dict[str, object], state["nodeIdentities"])
                resources["node-b"] = {
                    "backends": ["llama_server"],
                    "dataTransport": "zenoh",
                }
                identities["node-b"] = {}
            return state

    client = PeerJoiningClient()
    monkeypatch.setattr(fresh_install_module, "SkulkClient", lambda *_args: client)
    monkeypatch.setattr(
        qualification_checks_module.httpx,
        "get",
        lambda *_args, **_kwargs: httpx.Response(
            200,
            text='<html><body><div id="root"></div></body></html>',
        ),
    )

    with pytest.raises(UnexpectedFreshInstallPeerError, match="observed 2"):
        _wait_for_runtime_contract(
            "http://127.0.0.1:52415",
            target=FreshInstallTarget(
                kind="runpod",
                platform="nvidia",
                hardware_class="nvidia-cuda",
                eligible=True,
                expected_backends=["llama_server"],
                vision_contract="unavailable",
            ),
            expected_commit=None,
            timeout_s=1,
            poll_interval_s=0.001,
            stability_s=0.1,
            heartbeat=None,
        )


def test_recovery_tunnel_isolated_from_terminal_interrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The SSH recovery tunnel must survive a signal to the caller's session."""

    captured: dict[str, object] = {}

    class FakeTunnel:
        stderr = None

        def poll(self) -> None:
            return None

    def fake_popen(*args: object, **kwargs: object) -> FakeTunnel:
        captured["args"] = args
        captured["kwargs"] = kwargs
        return FakeTunnel()

    monkeypatch.setattr(target_control_module.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(target_control_module.time, "sleep", lambda _seconds: None)

    controller = SshTargetController(_physical_target())
    _local_port, process = controller.open_tunnel(remote_port=52415)

    assert isinstance(process, FakeTunnel)
    assert cast(dict[str, object], captured["kwargs"])["start_new_session"] is True


def test_runtime_isolation_wraps_the_literal_clean_command() -> None:
    payload = _physical_target().model_dump()
    payload["runtime_isolation_prefix"] = "sandbox-exec -f isolation.sb"
    target = FreshInstallTarget.model_validate(payload)

    command = _runtime_start_command(
        temporary_root="/tmp/fresh",
        target=target,
    )

    assert command.startswith("sandbox-exec -f isolation.sb env -i ")
    assert 'cd "$HOME/skulk" && exec uv run skulk' in command
    assert "SKULK_" not in command


def test_runtime_isolation_rejects_product_overrides() -> None:
    payload = _physical_target().model_dump()
    payload["runtime_isolation_prefix"] = "env SKULK_DATA_TRANSPORT=zenoh"

    with pytest.raises(ValidationError, match="cannot add Skulk"):
        FreshInstallTarget.model_validate(payload)


def test_random_vision_fixture_has_exact_judge_free_contract(tmp_path: Path) -> None:
    first = generate_vision_fixture()
    second = generate_vision_fixture()

    assert first.sha256 != second.sha256
    assert first.code != second.code
    assert first.code not in first.prompt
    assert "first, transcribe the exact large six-character code" in first.prompt
    assert "among red, blue, green, or orange" in first.prompt
    assert "circle, diamond, or triangle" in first.prompt
    assert "COLOR SHAPE | CODE" not in first.prompt
    assert data_url_sha256(first.data_url) == first.sha256
    assert first.response_matches(f"{first.code}\n{first.color} {first.shape}") == (
        True,
        True,
    )
    assert first.response_matches(
        f"{first.color.upper()} {first.shape.upper()} | {first.code}"
    ) == (True, True)
    assert first.response_match_details(
        f"{first.code}\n{first.color} {first.shape}"
    ) == (True, True, True)
    wrong_color = next(
        color for color in ("red", "blue", "green", "orange") if color != first.color
    )
    assert first.response_match_details(
        f"{first.code}\n{wrong_color} {first.shape}"
    ) == (True, False, True)
    grouped_code = f"{first.code[:4]} {first.code[4:]}"
    assert first.response_matches(f"{first.color} {first.shape} | {grouped_code}") == (
        True,
        True,
    )
    hyphenated_code = "-".join(first.code)
    assert first.response_matches(
        f"{first.color} {first.shape} | {hyphenated_code}"
    ) == (True, True)
    assert first.response_matches(f"{first.color} {first.shape} | {first.code}A") == (
        False,
        True,
    )
    assert first.response_matches(
        f"{first.color} {first.shape} | {first.code[:-1]}"
    ) == (False, True)
    assert first.response_matches(
        f"{first.color} {first.shape} | {first.code}{first.code[-1]}"
    ) == (False, True)
    assert first.response_matches("a plausible blue bedroom") == (False, False)
    exact_response = f"{first.color} {first.shape} | {first.code}"
    assert first.response_format_matches(exact_response)
    assert first.response_format_matches(f"**{exact_response}.**")
    assert first.response_format_matches(
        f"{first.color} {first.shape} | {grouped_code}"
    )
    assert first.response_format_matches(
        f"{first.color} | {first.shape} | {grouped_code}"
    )
    assert first.response_format_matches(
        f"{grouped_code}; {first.color}; {first.shape}."
    )
    assert first.response_format_matches(
        f"1. {grouped_code}; 2. {first.color}; 3. {first.shape}"
    )
    assert first.response_format_matches(
        f"1) {grouped_code}, 2) {first.color}, 3) {first.shape}."
    )
    assert not first.response_format_matches(
        f"1. {grouped_code}; 2. {first.color}"
    )
    assert not first.response_format_matches(f"{grouped_code}; {first.color}")
    assert not first.response_format_matches(f"{grouped_code}; {first.shape}")
    assert first.response_format_matches(f"COLOR SHAPE | CODE {exact_response}")
    assert first.response_format_matches(
        "I checked the visible attributes.\n\n" + exact_response
    )
    assert first.response_format_matches(
        f"I considered {exact_response} while checking the card.\n"
        "The visible attributes are consistent.\n" + exact_response
    )
    assert not first.response_format_matches(f"I see {exact_response}")
    assert not first.response_format_matches(f"COLOR SHAPE | CODE {first.code}")
    assert not first.response_format_matches(f"{exact_response}\n{exact_response}")
    one_fact_per_line = f"{first.code}\n{first.color}\n{first.shape}"
    assert first.response_format_matches(one_fact_per_line)
    assert first.response_format_matches(
        f"Here is what I see.\n1. {grouped_code}\n2. {first.color}\n3. {first.shape}."
    )
    assert not first.response_format_matches(
        f"{one_fact_per_line}\n{one_fact_per_line}"
    )
    # A repeat in the other layout is still a repeat, with or without a preamble.
    one_line = f"{first.code} {first.color} {first.shape}"
    assert first.response_format_matches(one_line)
    for repeated in (
        f"{one_line}\n{one_fact_per_line}",
        f"{one_fact_per_line}\n{one_line}",
    ):
        assert not first.response_format_matches(repeated)
        assert not first.response_format_matches(f"Preamble\n{repeated}")
    assert not first.response_format_matches(f"{first.code}\n{first.color}")
    assert not first.response_format_matches(
        f"{first.color}\n{first.shape}\n{first.code}"
    )
    assert not first.response_format_matches(
        f"{exact_response} " + "repeated output " * 100
    )
    path = tmp_path / "fixture.png"
    first.write(path)
    assert path.stat().st_mode & 0o777 == 0o600


def test_circle_fixture_is_geometrically_circular(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model must not be penalized for calling a stretched circle an oval."""

    def choose_fixture_value(options: str | tuple[str, ...]) -> str:
        if isinstance(options, tuple) and "circle" in options:
            return "circle"
        if isinstance(options, tuple) and "orange" in options:
            return "orange"
        return options[0]

    monkeypatch.setattr(
        "skulk_test_harness.vision_fixture.secrets.choice",
        choose_fixture_value,
    )
    fixture = generate_vision_fixture()
    image = Image.open(io.BytesIO(fixture.png)).convert("RGB")
    orange_pixels = Image.new("1", image.size)
    orange_pixels.putdata(
        [pixel == (255, 128, 0) for pixel in image.get_flattened_data()]
    )
    bounds = orange_pixels.getbbox()

    assert fixture.shape == "circle"
    assert bounds is not None
    assert bounds[2] - bounds[0] == bounds[3] - bounds[1]


def test_captured_dashboard_request_must_contain_exact_fixture() -> None:
    fixture = generate_vision_fixture()
    digest = _captured_image_digest(
        [
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": fixture.prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": fixture.data_url},
                            },
                        ],
                    }
                ]
            }
        ]
    )
    assert digest == fixture.sha256


def test_direct_text_check_matches_dashboard_thinking_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    class FakeClient:
        def stream_chat(self, **kwargs: object) -> SimpleNamespace:
            calls.append(kwargs)
            return SimpleNamespace(text="amber harbor 4821")

    monkeypatch.setattr(
        qualification_checks_module,
        "echo_phrase",
        lambda: "amber harbor 4821",
    )

    outcome = qualify_direct_text(
        cast(SkulkClient, FakeClient()),
        model_id="org/toggle-model",
        enable_thinking=False,
    )
    assert outcome.passed is True
    assert outcome.response == "amber harbor 4821"
    assert calls == [
        {
            "model_id": "org/toggle-model",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Write one short, friendly welcome sentence for a hotel "
                        "guest. The hotel is named Amber Harbor, and the guest's "
                        "room number is 4821. Mention both Amber Harbor and room "
                        "4821 in your sentence."
                    ),
                }
            ],
            "max_tokens": 64,
            "temperature": 0.0,
            "top_p": 1.0,
            "enable_thinking": False,
        }
    ]


def test_direct_vision_requires_concise_response_and_redacts_code() -> None:
    """A concise VLM answer passes without leaking the hidden code."""

    calls: list[dict[str, object]] = []
    fixture = generate_vision_fixture()

    class FakeClient:
        def stream_chat(self, **kwargs: object) -> SimpleNamespace:
            calls.append(kwargs)
            return SimpleNamespace(
                text=f"{fixture.code}; {fixture.color}; {fixture.shape}."
            )

    evidence = qualify_direct_vision(
        cast(SkulkClient, FakeClient()),
        model_id="org/vision-model",
        fixture=fixture,
        enable_thinking=False,
    )

    assert evidence.passed is True
    assert evidence.response_matched_format is True
    assert calls[0]["max_tokens"] == 512
    sent_messages = cast(list[dict[str, object]], calls[0]["messages"])
    sent_content = cast(list[dict[str, object]], sent_messages[0]["content"])
    sent_prompt = cast(str, sent_content[0]["text"])
    assert sent_prompt.startswith("Inspect the image")
    assert "first, transcribe the exact large six-character code" in sent_prompt
    assert evidence.response_excerpt is not None
    assert "<hidden-code>" in evidence.response_excerpt
    assert fixture.code not in evidence.response_excerpt


def test_direct_vision_accepts_compact_pipe_separated_attributes() -> None:
    """A concise alternate delimiter does not hide correct image understanding."""

    fixture = generate_vision_fixture()

    class FakeClient:
        def stream_chat(self, **kwargs: object) -> SimpleNamespace:
            del kwargs
            return SimpleNamespace(
                text=f"{fixture.color} | {fixture.shape} | {fixture.code}"
            )

    evidence = qualify_direct_vision(
        cast(SkulkClient, FakeClient()),
        model_id="org/vision-model",
        fixture=fixture,
        enable_thinking=False,
    )

    assert evidence.passed is True
    assert evidence.response_matched_code is True
    assert evidence.response_matched_color is True
    assert evidence.response_matched_shape is True
    assert evidence.response_matched_format is True


class _LeaseStore:
    def __init__(self) -> None:
        self.current = _held_lease(seconds=60)

    def read(self) -> FleetLease:
        return self.current

    def extend(self, *, ttl_s: float | None = None) -> LeaseOutcome:
        self.current = _held_lease(seconds=ttl_s or 60)
        return LeaseOutcome(True, self.current, "extended")


class _StaleAuthoritativeLeaseStore(_LeaseStore):
    def extend(self, *, ttl_s: float | None = None) -> LeaseOutcome:
        written = _held_lease(seconds=ttl_s or 60)
        self.current = _held_lease(seconds=5)
        return LeaseOutcome(True, written, "locally extended")


def _held_lease(*, seconds: float) -> FleetLease:
    now = datetime.now(UTC)
    return FleetLease(
        state="held",
        holder="codex",
        acquired_at=now.isoformat(),
        heartbeat_at=now.isoformat(),
        expires_at=(now + timedelta(seconds=seconds)).isoformat(),
    )


def test_lease_renewal_rereads_authoritative_expiry() -> None:
    store = _LeaseStore()
    observed: list[datetime] = []
    heartbeat = AuthoritativeLeaseHeartbeat(
        store,
        holder="codex",
        ttl_s=120,
        interval_s=40,
        on_verified_expiry=observed.append,
    )

    renewed = heartbeat.renew_once()

    assert renewed == store.current
    assert observed[-1] == store.current.expiry()


def test_lease_renewal_rejects_stale_authoritative_record() -> None:
    heartbeat = AuthoritativeLeaseHeartbeat(
        _StaleAuthoritativeLeaseStore(),
        holder="codex",
        ttl_s=120,
        interval_s=40,
    )

    with pytest.raises(LeaseHeartbeatError, match="did not reflect"):
        heartbeat.renew_once()


def test_background_heartbeat_surfaces_unexpected_store_failure() -> None:
    """A transport exception must abort work instead of killing only the thread."""

    class UnexpectedFailureStore(_LeaseStore):
        def extend(self, *, ttl_s: float | None = None) -> LeaseOutcome:
            del ttl_s
            raise RuntimeError("network unavailable")

    heartbeat = AuthoritativeLeaseHeartbeat(
        UnexpectedFailureStore(),
        holder="codex",
        ttl_s=120,
        interval_s=0.001,
    )
    heartbeat.start()
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        try:
            heartbeat.raise_if_failed()
        except LeaseHeartbeatError as exception:
            assert "RuntimeError: network unavailable" in str(exception)
            break
        time.sleep(0.001)
    else:
        pytest.fail("unexpected heartbeat failure was not surfaced")
    heartbeat.stop()


def test_background_heartbeat_rides_out_one_stalled_push() -> None:
    """One stalled push with most of the TTL left must not end the run."""

    class StallOnceStore(_LeaseStore):
        def __init__(self) -> None:
            super().__init__()
            self.current = _held_lease(seconds=3600)
            self.extend_calls = 0

        def extend(self, *, ttl_s: float | None = None) -> LeaseOutcome:
            self.extend_calls += 1
            if self.extend_calls == 1:
                raise subprocess.TimeoutExpired("git push", 30)
            return super().extend(ttl_s=3600)

    store = StallOnceStore()
    heartbeat = AuthoritativeLeaseHeartbeat(
        store,
        holder="codex",
        ttl_s=3600,
        interval_s=0.001,
    )
    heartbeat.start()
    deadline = time.monotonic() + 1
    while store.extend_calls < 3 and time.monotonic() < deadline:
        time.sleep(0.001)
    heartbeat.stop()

    assert store.extend_calls >= 3
    heartbeat.raise_if_failed()


def test_background_heartbeat_fails_a_stall_too_close_to_expiry() -> None:
    """A stall is fatal once a retry could not land with margin to spare."""

    class AlwaysStallStore(_LeaseStore):
        def __init__(self) -> None:
            super().__init__()
            self.current = _held_lease(seconds=3600)

        def extend(self, *, ttl_s: float | None = None) -> LeaseOutcome:
            del ttl_s
            raise subprocess.TimeoutExpired("git push", 30)

    heartbeat = AuthoritativeLeaseHeartbeat(
        AlwaysStallStore(),
        holder="codex",
        ttl_s=3600,
        interval_s=0.001,
        expiry_margin_s=3600,
    )
    heartbeat.start()
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        try:
            heartbeat.raise_if_failed()
        except LeaseHeartbeatError as exception:
            assert "TimeoutExpired" in str(exception)
            break
        time.sleep(0.001)
    else:
        pytest.fail("a stall near expiry was not surfaced")
    heartbeat.stop()


def test_lease_expiry_stops_work_while_a_renewal_is_still_blocked() -> None:
    """A renewal stuck on the network must not hide that the lease ran out."""

    renewing = threading.Event()
    unblock = threading.Event()

    class BlockedStore(_LeaseStore):
        def __init__(self) -> None:
            super().__init__()
            self.current = _held_lease(seconds=1)

        def extend(self, *, ttl_s: float | None = None) -> LeaseOutcome:
            del ttl_s
            renewing.set()
            unblock.wait(10)
            raise subprocess.TimeoutExpired("git push", 30)

    heartbeat = AuthoritativeLeaseHeartbeat(
        BlockedStore(), holder="codex", ttl_s=1, interval_s=0.001
    )
    heartbeat.start()
    try:
        assert renewing.wait(1)
        heartbeat.raise_if_failed()
        time.sleep(1.1)
        with pytest.raises(LeaseHeartbeatError, match="expired before a renewal"):
            heartbeat.raise_if_failed()
    finally:
        unblock.set()
        heartbeat.stop()


def test_emergency_extension_converts_unexpected_store_failure() -> None:
    """Recovery finalizers must receive their typed heartbeat failure."""

    class UnexpectedFailureStore(_LeaseStore):
        def extend(self, *, ttl_s: float | None = None) -> LeaseOutcome:
            del ttl_s
            raise subprocess.TimeoutExpired("git fetch", 30)

    heartbeat = AuthoritativeLeaseHeartbeat(
        UnexpectedFailureStore(),
        holder="codex",
        ttl_s=120,
        interval_s=40,
    )

    with pytest.raises(
        LeaseHeartbeatError,
        match="emergency fleet lease extension failed unexpectedly: TimeoutExpired",
    ):
        heartbeat.emergency_extend(ttl_s=600)


def test_install_commands_pin_candidate_and_preserve_literal_shipping() -> None:
    sha = "a" * 40
    shipping = _installer_command(
        installer_url=(
            "https://raw.githubusercontent.com/"
            "Foxlight-Foundation/Skulk/main/install.sh"
        ),
        profile="shipping",
        expected_commit=sha,
    )
    candidate = _installer_command(
        installer_url=f"https://example.invalid/{sha}/install.sh",
        profile="candidate",
        expected_commit=sha,
    )
    clean = _clean_environment_command("/tmp/skulk-fresh.abc123", candidate)

    assert shipping == (
        "curl -fsSL https://raw.githubusercontent.com/"
        "Foxlight-Foundation/Skulk/main/install.sh | bash"
    )
    assert candidate.endswith(f"| bash -s -- --ref {sha}")
    assert "env -i" in clean
    assert "SKULK_" not in clean


def test_cleanup_process_pattern_cannot_match_its_own_command_text() -> None:
    temporary_checkout = "/tmp/skulk-fresh.abc123/home/skulk"
    pattern = _self_safe_process_pattern(temporary_checkout)

    assert re.fullmatch(pattern, temporary_checkout)
    assert temporary_checkout not in pattern


def test_remote_installer_aborts_immediately_after_heartbeat_failure(
    tmp_path: Path,
) -> None:
    processes: list[subprocess.Popen[bytes]] = []

    class FailingHeartbeat:
        def raise_if_failed(self) -> None:
            raise LeaseHeartbeatError("authoritative renewal failed")

    class FakeController:
        def start(
            self,
            _command: str,
            *,
            log_path: Path,
        ) -> tuple[subprocess.Popen[bytes], BinaryIO]:
            log_handle = log_path.open("wb")
            log_path.chmod(0o600)
            process = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                stdout=log_handle,
                stderr=subprocess.STDOUT,
            )
            processes.append(process)
            return process, log_handle

    log_path = tmp_path / "installer.log"
    with pytest.raises(LeaseHeartbeatError, match="renewal failed"):
        _run_remote_logged_command(
            controller=cast(SshTargetController, FakeController()),
            command="install",
            log_path=log_path,
            timeout_s=30,
            poll_interval_s=0.001,
            heartbeat=cast(
                AuthoritativeLeaseHeartbeat,
                FailingHeartbeat(),
            ),
        )

    assert processes[0].poll() is not None
    assert log_path.stat().st_mode & 0o777 == 0o600


def test_install_provenance_has_no_private_inventory_fields() -> None:
    payload = InstallProvenance(
        mode="fresh_install",
        environment="fresh_install",
        profile="candidate",
        platform="apple",
        hardware_class="apple-silicon-32gb",
        environment_override_names=[],
    ).model_dump()

    serialized = json.dumps(payload)
    assert "ssh" not in serialized.lower()
    assert "node_name" not in serialized
    assert "private_path" not in serialized


def test_signal_guard_turns_sigterm_into_recoverable_exception() -> None:
    guard = QualificationSignalGuard()
    with pytest.raises(QualificationInterruptedError, match=str(signal.SIGTERM)):
        guard._handle(signal.SIGTERM, None)  # pyright: ignore[reportPrivateUsage]


def test_interruption_survives_the_broad_handlers_that_report_outcomes() -> None:
    """An operator's stop request must outrank every report-the-failure boundary.

    The qualification wraps browser work, subprocess work, and probes in
    ``except Exception`` so a failure becomes a reported outcome rather than a
    traceback. An interruption caught by one of those would let a billable,
    destructive run continue past the stop request.
    """

    assert not issubclass(QualificationInterruptedError, Exception)

    caught_by_boundary = False
    guard = QualificationSignalGuard()
    try:
        try:
            guard._handle(signal.SIGINT, None)  # pyright: ignore[reportPrivateUsage]
        except Exception:  # noqa: BLE001 - the boundary shape under test
            caught_by_boundary = True
    except QualificationInterruptedError:
        pass
    assert not caught_by_boundary


def test_interruption_still_lets_finally_restore_state() -> None:
    """BaseException does not skip cleanup, so orderly restoration is unaffected."""

    restored = False
    guard = QualificationSignalGuard()
    try:
        try:
            guard._handle(signal.SIGTERM, None)  # pyright: ignore[reportPrivateUsage]
        finally:
            restored = True
    except QualificationInterruptedError:
        pass
    assert restored


def test_dashboard_cleanup_does_not_mask_an_operator_interruption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A closed Playwright page cannot replace the signal that closed it."""

    cleanup_events: list[str] = []

    class FakePage:
        def on(self, _event: str, _handler: object) -> None:
            return None

        def screenshot(self, **_kwargs: object) -> None:
            cleanup_events.append("screenshot")
            raise RuntimeError("page has been closed")

    class FakeTracing:
        def start(self, **_kwargs: object) -> None:
            return None

        def stop(self, **_kwargs: object) -> None:
            cleanup_events.append("trace")

    class FakeContext:
        tracing = FakeTracing()

        def new_page(self) -> FakePage:
            return FakePage()

    class FakeBrowser:
        def new_context(self, **_kwargs: object) -> FakeContext:
            return FakeContext()

        def close(self) -> None:
            cleanup_events.append("browser")

    class FakeChromium:
        def launch(self, **_kwargs: object) -> FakeBrowser:
            return FakeBrowser()

    class FakePlaywrightContext:
        def __enter__(self) -> SimpleNamespace:
            return SimpleNamespace(chromium=FakeChromium())

        def __exit__(self, *_args: object) -> None:
            return None

    monkeypatch.setattr(
        dashboard_qualification_module,
        "sync_playwright",
        lambda: FakePlaywrightContext(),
    )
    qualifier = DashboardQualifier(
        api_base_url="http://127.0.0.1:52415",
        artifact_directory=tmp_path,
        poll_interval_s=0.01,
        model_ready_timeout_s=1,
    )

    def interrupt(*_args: object, **_kwargs: object) -> object:
        raise QualificationInterruptedError("signal 2")

    monkeypatch.setattr(qualifier, "_run_journey", interrupt)

    with pytest.raises(QualificationInterruptedError, match="signal 2"):
        qualifier.qualify(
            model_id="model",
            vision_contract="unavailable",
            fixture=None,
        )

    assert cleanup_events == ["screenshot", "trace", "browser"]


def test_signal_guard_defers_interruptions_during_mandatory_recovery() -> None:
    """A second stop request must not interrupt service or provider cleanup."""

    guard = QualificationSignalGuard()
    guard.begin_recovery()
    report = _report_with([])

    guard._handle(signal.SIGINT, None)  # pyright: ignore[reportPrivateUsage]
    fresh_install_module._record_deferred_interruption(  # pyright: ignore[reportPrivateUsage]
        report,
        guard,
    )

    assert guard.interrupted_signum == signal.SIGINT
    assert report.issues == [
        Issue(
            severity="error",
            message=(
                "fresh-install qualification interrupted by signal "
                f"{signal.SIGINT}; mandatory recovery completed before stopping"
            ),
        )
    ]


def test_temporary_install_cleanup_enters_signal_safe_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An interrupt during remote cleanup cannot skip removal of the temp HOME."""

    guard = QualificationSignalGuard()
    commands: list[str] = []

    class CleanupController:
        def run(
            self,
            command: str,
            *,
            timeout_s: float | None = None,
            check: bool = True,
        ) -> subprocess.CompletedProcess[str]:
            del timeout_s, check
            commands.append(command)
            if command.startswith("umask 077"):
                return subprocess.CompletedProcess(
                    [],
                    0,
                    "/Users/operator/.skulk-fresh.cleanup-test",
                    "",
                )
            if command.startswith("pkill "):
                guard._handle(  # pyright: ignore[reportPrivateUsage]
                    signal.SIGINT,
                    None,
                )
            return subprocess.CompletedProcess([], 0, "", "")

    monkeypatch.setattr(
        fresh_install_module,
        "_installer_provenance",
        lambda *_args, **_kwargs: ("https://example.invalid/install.sh", "digest"),
    )
    monkeypatch.setattr(
        fresh_install_module,
        "_run_remote_logged_command",
        lambda **_kwargs: 1,
    )
    target = _physical_target()
    config = HarnessConfig(
        output_dir=tmp_path / "runs",
        fresh_install=FreshInstallConfig(targets={"apple": target}),
    )
    qualifier = fresh_install_module.FreshInstallQualifier(config)
    report = _report_with([])
    journal = fresh_install_module._LifecycleJournal(  # pyright: ignore[reportPrivateUsage]
        report,
        ReportWriter(tmp_path / "runs"),
    )
    artifact_directory = tmp_path / "artifacts"
    artifact_directory.mkdir()

    with pytest.raises(RuntimeError, match="official installer exited 1"):
        qualifier._execute_clean_install(  # pyright: ignore[reportPrivateUsage]
            controller=cast(SshTargetController, CleanupController()),
            api_base_url="http://127.0.0.1:52415",
            target=target,
            profile="candidate",
            expected_commit="a" * 40,
            report=report,
            journal=journal,
            artifact_directory=artifact_directory,
            heartbeat=None,
            signal_guard=guard,
        )

    assert guard.interrupted_signum == signal.SIGINT
    assert any(command.startswith("pkill ") for command in commands)
    assert commands[-1] == "rm -rf -- /Users/operator/.skulk-fresh.cleanup-test"


def test_recovery_snapshot_is_mode_600_and_contains_manifest_and_config(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "skulk.yaml"
    config_path.write_text("model_store: {}\n")
    manifest = base64.b64encode(b'{"git_commit":"abc"}').decode()
    command = _snapshot_command(
        qualification_id="qualification",
        config_paths=json.dumps([str(config_path)]),
        retention_days=30,
    )

    result = subprocess.run(
        command,
        shell=True,
        check=True,
        capture_output=True,
        text=True,
        input=manifest,
        env={**os.environ, "HOME": str(tmp_path)},
    )
    archive_path = Path(json.loads(result.stdout)["path"])

    assert archive_path.stat().st_mode & 0o777 == 0o600
    with tarfile.open(archive_path) as archive:
        assert sorted(archive.getnames()) == [
            "recovery",
            "recovery/config-0",
            "recovery/manifest.json",
        ]


def test_recovery_snapshot_accepts_a_manifest_past_the_argument_limit(
    tmp_path: Path,
) -> None:
    """A busy node's diagnostics outgrew one command-line argument (128 KB)."""

    config_path = tmp_path / "skulk.yaml"
    config_path.write_text("model_store: {}\n")
    payload = json.dumps({"api_diagnostics": {"runners": "x" * 300_000}}).encode()
    manifest = base64.b64encode(payload).decode()
    assert len(manifest) > 131_072
    command = _snapshot_command(
        qualification_id="busy",
        config_paths=json.dumps([str(config_path)]),
        retention_days=30,
    )

    result = subprocess.run(
        command,
        shell=True,
        check=True,
        capture_output=True,
        text=True,
        input=manifest,
        env={**os.environ, "HOME": str(tmp_path)},
    )
    archive_path = Path(json.loads(result.stdout)["path"])
    with tarfile.open(archive_path) as archive:
        stored = archive.extractfile("recovery/manifest.json")
        assert stored is not None
        assert stored.read() == payload


def test_archived_config_bytes_are_atomically_restored_after_restart(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "skulk.yaml"
    config_path.write_text("staging_keep_recent_gb: 40\n")
    config_path.chmod(0o640)
    recovery_root = tmp_path / "archive-root"
    recovery = recovery_root / "recovery"
    recovery.mkdir(parents=True)
    (recovery / "config-0").write_bytes(config_path.read_bytes())
    archive_path = tmp_path / "recovery.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        archive.add(recovery, arcname="recovery")

    config_path.write_text("staging_keep_recent_gb: 40.0\n")
    result = subprocess.run(
        _restore_config_files_command(
            archive_path=str(archive_path),
            config_paths=[str(config_path)],
        ),
        shell=True,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert config_path.read_bytes() == b"staging_keep_recent_gb: 40\n"
    assert config_path.stat().st_mode & 0o777 == 0o640


def test_recovery_start_suppresses_auto_update_atomically(tmp_path: Path) -> None:
    """A service restart must not advance the checkout before verification."""

    environment_path = tmp_path / "skulk.env"
    environment_path.write_text(
        "SKULK_AUTO_UPDATE=1\nSKULK_LOG_LEVEL=INFO\n",
    )
    environment_path.chmod(0o640)

    result = subprocess.run(
        fresh_install_module._suppress_auto_update_command(  # pyright: ignore[reportPrivateUsage]
            str(environment_path)
        ),
        shell=True,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert environment_path.read_text() == (
        "SKULK_AUTO_UPDATE=0\nSKULK_LOG_LEVEL=INFO\n"
    )
    assert environment_path.stat().st_mode & 0o777 == 0o640


def test_failed_recovery_readiness_still_reapplies_archived_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed service start must not strand the transient override on disk."""

    target = _physical_target().model_copy(
        update={"original_config_paths": ["/private/skulk.env"]}
    )
    original = OriginalTargetState(
        git_commit="commit-a",
        git_status="clean",
        config_sha256={"/private/skulk.env": "digest"},
        process_arguments=["uv run skulk"],
        service_status="exit=0\nrunning",
        api_node_id="node-a",
        cluster_node_count=1,
    )
    snapshot = RecoverySnapshot(
        remote_path="/private/recovery.tar.gz",
        remote_sha256="remote-digest",
        controller_path=tmp_path / "recovery.tar.gz",
        controller_sha256="controller-digest",
        original=original,
    )
    commands: list[str] = []
    restored: list[RecoverySnapshot] = []

    class FakeController:
        def run(
            self,
            command: str,
            *,
            timeout_s: float | None = None,
            check: bool = True,
        ) -> subprocess.CompletedProcess[str]:
            del timeout_s, check
            commands.append(command)
            return subprocess.CompletedProcess([], 0, "", "")

        def restore_original_config_files(
            self,
            recovery_snapshot: RecoverySnapshot,
        ) -> None:
            restored.append(recovery_snapshot)

    monkeypatch.setattr(
        fresh_install_module,
        "_wait_for_api_identity",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError("API never became ready")
        ),
    )
    report = _report_with([])
    qualifier = fresh_install_module.FreshInstallQualifier(
        HarnessConfig(
            output_dir=tmp_path / "runs",
            fresh_install=FreshInstallConfig(),
        )
    )
    journal = fresh_install_module._LifecycleJournal(  # pyright: ignore[reportPrivateUsage]
        report,
        ReportWriter(tmp_path / "runs"),
    )

    with pytest.raises(RuntimeError, match="API never became ready"):
        qualifier._restore_physical(  # pyright: ignore[reportPrivateUsage]
            controller=cast(SshTargetController, FakeController()),
            target=target,
            snapshot=snapshot,
            api_base_url="http://127.0.0.1:52415",
            report=report,
            journal=journal,
        )

    assert "SKULK_AUTO_UPDATE=0" in commands[0]
    assert commands[1] == "start selected service"
    assert commands[2] == "stop selected service"
    assert restored == [snapshot]


def test_restoration_verification_detects_every_changed_surface(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = OriginalTargetState(
        git_commit="commit-a",
        git_status="clean",
        config_sha256={"/config": "digest-a"},
        process_arguments=["uv run skulk"],
        service_status="exit=0\nrunning",
        api_node_id="node-a",
        cluster_node_count=3,
    )
    changed = dataclasses.replace(
        original,
        git_commit="commit-b",
        git_status="dirty",
        config_sha256={"/config": "digest-b"},
        process_arguments=["different command"],
        service_status="exit=1\nstopped",
        # A node that never answered at all reports no identity. That is the
        # identity failure worth catching; a *different* identity is what a
        # healthy restart always produces and is asserted separately.
        api_node_id=None,
        cluster_node_count=2,
    )
    controller = SshTargetController(_physical_target())
    monkeypatch.setattr(
        controller,
        "capture_original_state",
        lambda **_kwargs: changed,
    )

    mismatches = controller.verify_restored_state(
        original,
        api_node_id=None,
        cluster_node_count=2,
    )

    # The smaller fleet is deliberately absent: it counts nodes this leg never
    # touched, so it is reported as a warning by the caller rather than as a
    # restoration failure. See the shrunk-fleet test below.
    assert mismatches == [
        "original checkout commit changed",
        "original checkout status changed",
        "original configuration hash changed",
        "original process arguments were not restored",
        "restored node did not report an API identity",
        "original service manager state was not restored",
    ]


def test_restoration_passes_when_only_the_surrounding_fleet_shrank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A recovered target must not fail because a peer outside the leg is down.

    A leg stops and starts exactly one node, so every other member is outside
    the experiment. A peer that is rebooting, still pruning out of the pre-run
    reading, or deliberately quiet for the duration lowers the count while this
    target recovered perfectly. Failing here held the fleet lease on a machine
    whose service, checkout, configuration, and arguments were all restored.
    """

    original = OriginalTargetState(
        git_commit="commit-a",
        git_status="clean",
        config_sha256={"/config": "digest-a"},
        process_arguments=["uv run skulk"],
        service_status="exit=0\nrunning",
        api_node_id="node-a",
        cluster_node_count=2,
    )
    restored = dataclasses.replace(
        original,
        api_node_id="node-b",
        cluster_node_count=1,
    )
    controller = SshTargetController(_physical_target())
    monkeypatch.setattr(
        controller,
        "capture_original_state",
        lambda **_kwargs: restored,
    )

    mismatches = controller.verify_restored_state(
        original,
        api_node_id="node-b",
        cluster_node_count=1,
    )

    assert mismatches == []


def test_restoration_accepts_the_new_identity_a_restart_always_produces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fully restored node reports a different node id and must still pass.

    Skulk regenerates its node identity on every process start and never
    persists it, so stopping and starting the service guarantees a new one.
    Comparing identities for equality failed every physical leg on a machine
    that had actually recovered.
    """

    original = OriginalTargetState(
        git_commit="commit-a",
        git_status="clean",
        config_sha256={"/config": "digest-a"},
        process_arguments=["uv run skulk"],
        service_status="exit=0\nrunning",
        api_node_id="node-before-restart",
        cluster_node_count=5,
    )
    restored = dataclasses.replace(original, api_node_id="node-after-restart")
    controller = SshTargetController(_physical_target())
    monkeypatch.setattr(
        controller,
        "capture_original_state",
        lambda **_kwargs: restored,
    )

    mismatches = controller.verify_restored_state(
        original,
        api_node_id="node-after-restart",
        cluster_node_count=5,
    )

    assert mismatches == []


def test_identity_wait_returns_as_soon_as_the_target_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Readiness is the target answering, not the fleet reaching a given size.

    A leg starts exactly one node, so waiting for a pre-run fleet count made
    readiness depend on peers the leg never touched. On a run where the rest of
    the fabric was deliberately quiet, that wait could never be satisfied and
    spent its whole window before failing a target that was already serving.
    """

    sleeps: list[float] = []
    attempts: list[int] = []

    class FakeClient:
        def __init__(self, _base_url: str) -> None:
            attempts.append(1)

        def __enter__(self) -> "FakeClient":
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def get_node_id(self) -> str:
            if len(attempts) == 1:
                raise RuntimeError("service is still starting")
            return "node-a"

        def get_state(self) -> dict[str, object]:
            # One node, well below the size this fleet had before the run.
            return {"nodeIdentities": {"node-a": {}}, "nodeResources": {}}

    monkeypatch.setattr(fresh_install_module, "SkulkClient", FakeClient)
    monkeypatch.setattr(
        fresh_install_module.time,
        "sleep",
        sleeps.append,
    )

    assert _wait_for_api_identity(
        "http://127.0.0.1:52415",
        timeout_s=1,
        poll_interval_s=0.25,
    ) == ("node-a", 1)
    # Exactly one retry: it polled through the unavailable API and stopped the
    # moment an identity came back, without waiting on fleet size.
    assert sleeps == [0.25]


def _run_failed_physical_lifecycle(
    *,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restoration_mismatches: list[str],
    lifecycle_failure: BaseException | None = None,
) -> tuple[FreshInstallQualificationReport, list[str], list[float], list[bool]]:
    lease = _held_lease(seconds=3600)
    extensions: list[float] = []
    releases: list[bool] = []

    class FakeStore:
        current = lease

        def acquire(self, **_kwargs: object) -> LeaseOutcome:
            return LeaseOutcome(True, self.current, "acquired")

        def read(self) -> FleetLease:
            return self.current

        def extend(self, *, ttl_s: float | None = None) -> LeaseOutcome:
            extensions.append(ttl_s or 0)
            self.current = _held_lease(seconds=ttl_s or 60)
            return LeaseOutcome(True, self.current, "extended")

        def release(self) -> LeaseOutcome:
            releases.append(True)
            return LeaseOutcome(True, FleetLease(), "released")

    commands: list[str] = []
    original = OriginalTargetState(
        git_commit="commit-a",
        git_status="clean",
        config_sha256={"/config": "digest"},
        process_arguments=["uv run skulk"],
        service_status="exit=0\nrunning",
        api_node_id="node-a",
        cluster_node_count=3,
    )

    class FakeController:
        def __init__(self, _target: FreshInstallTarget) -> None:
            pass

        def open_tunnel(self, *, remote_port: int) -> tuple[int, object]:
            assert remote_port == 52415
            return 12345, object()

        def capture_recovery_snapshot(self, **_kwargs: object) -> RecoverySnapshot:
            return RecoverySnapshot(
                remote_path="/private/recovery.tar.gz",
                remote_sha256="digest",
                controller_path=tmp_path / "recovery.tar.gz",
                controller_sha256="digest",
                original=original,
            )

        def run(
            self,
            command: str,
            *,
            timeout_s: float | None = None,
            check: bool = True,
        ) -> subprocess.CompletedProcess[str]:
            del timeout_s, check
            commands.append(command)
            return subprocess.CompletedProcess([], 0, "", "")

        def restore_original_config_files(
            self,
            snapshot: RecoverySnapshot,
        ) -> None:
            assert snapshot.original == original

        def verify_restored_state(
            self,
            _original: OriginalTargetState,
            *,
            api_node_id: str | None,
            cluster_node_count: int | None,
        ) -> list[str]:
            assert api_node_id == "node-a"
            assert cluster_node_count == 3
            return restoration_mismatches

    store = FakeStore()
    monkeypatch.setattr(fresh_install_module, "FleetLockStore", lambda _config: store)
    monkeypatch.setattr(fresh_install_module, "SshTargetController", FakeController)

    class FakeSkulkClient:
        def __init__(self, _base_url: str) -> None:
            pass

        def __enter__(self) -> "FakeSkulkClient":
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def get_diagnostics_node(self) -> dict[str, object]:
            return {}

    monkeypatch.setattr(fresh_install_module, "SkulkClient", FakeSkulkClient)
    monkeypatch.setattr(
        fresh_install_module,
        "_wait_for_api_identity",
        lambda *_args, **_kwargs: ("node-a", 3),
    )
    monkeypatch.setattr(
        fresh_install_module,
        "_terminate_process",
        lambda _process: None,
    )

    def fail_browser_boundary(
        _self: object,
        **_kwargs: object,
    ) -> None:
        if lifecycle_failure is not None:
            raise lifecycle_failure
        raise RuntimeError("forced browser boundary failure")

    monkeypatch.setattr(
        fresh_install_module.FreshInstallQualifier,
        "_execute_clean_install",
        fail_browser_boundary,
    )
    target = _physical_target()
    config = HarnessConfig(
        output_dir=tmp_path / "runs",
        fleet_lock=FleetLock(remote="private", holder="codex"),
        fresh_install=FreshInstallConfig(
            targets={"apple": target},
            snapshot_root=tmp_path / "snapshots",
            lease_ttl_s=90,
            lease_heartbeat_s=30,
            emergency_lease_ttl_s=600,
        ),
    )
    report = fresh_install_module.FreshInstallQualifier(config).qualify_target(
        target_name="apple",
        target=target,
        profile="candidate",
        expected_commit="a" * 40,
    )
    return report, commands, extensions, releases


def test_browser_failure_restores_service_then_releases_lease(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report, commands, extensions, releases = _run_failed_physical_lifecycle(
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        restoration_mismatches=[],
    )

    assert commands == [
        "stop selected service",
        "isolate selected target",
        "restore selected target network",
        "start selected service",
    ]
    assert report.restoration_succeeded is True
    assert report.critical_recovery_required is False
    assert report.passed is False
    assert extensions == []
    assert releases == [True]


def test_interrupt_restores_service_but_can_never_publish_a_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A managed stop is a blocking verdict even when restoration is perfect."""

    report, commands, extensions, releases = _run_failed_physical_lifecycle(
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        restoration_mismatches=[],
        lifecycle_failure=QualificationInterruptedError("signal 2"),
    )

    assert commands == [
        "stop selected service",
        "isolate selected target",
        "restore selected target network",
        "start selected service",
    ]
    assert report.restoration_succeeded is True
    assert report.teardown_succeeded is True
    assert report.passed is False
    assert releases == [True]
    assert extensions == []
    assert any(
        issue.severity == "error" and "interrupted" in issue.message
        for issue in report.issues
    )


def test_failed_lifecycle_stage_is_release_blocking_without_an_issue() -> None:
    report = _report_with([])
    report.lifecycle.append(
        FreshInstallLifecycleStage(
            name="start fresh runtime",
            status="failed",
            started_at=datetime.now(UTC),
            finished_at=datetime.now(UTC),
            message="operator interrupted",
        )
    )

    assert [stage.name for stage in _failed_lifecycle_stages(report)] == [
        "start fresh runtime"
    ]


def test_restore_failure_emergency_extends_and_leaves_lease_held(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report, commands, extensions, releases = _run_failed_physical_lifecycle(
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        restoration_mismatches=["original process arguments were not restored"],
    )

    assert commands == [
        "stop selected service",
        "isolate selected target",
        "restore selected target network",
        "start selected service",
    ]
    assert report.restoration_succeeded is False
    assert report.critical_recovery_required is True
    assert report.passed is False
    assert extensions == [600]
    assert releases == []


def test_runpod_is_clean_cost_bounded_and_teardown_is_confirmed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    public_key = tmp_path / "id.pub"
    private_key = tmp_path / "id"
    public_key.write_text("ssh-ed25519 AAAATEST qualification")
    private_key.write_text("private")
    monkeypatch.setenv("RUNPOD_API_KEY", "secret")
    deleted: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            body = json.loads(request.content)
            assert "mounts" not in body
            assert body["image"] == "nvidia/cuda-node-neutral"
            assert body["gpu"] == {"id": "NVIDIA L4", "count": 1}
            assert body["ports"] == ["22/tcp"]
            assert body["cloud"] == "SECURE"
            return httpx.Response(
                201,
                json={"id": "pod-1", "cost": 1.25, "mounts": {}},
            )
        if request.method == "DELETE":
            deleted.append(request.url.path)
            return httpx.Response(204)
        return httpx.Response(404)

    config = RunPodFreshInstallConfig(
        ssh_public_key_file=public_key,
        ssh_private_key_file=private_key,
        image_name="nvidia/cuda-node-neutral",
        gpu_type_ids=["NVIDIA L4"],
        maximum_hourly_cost_usd=2,
        poll_interval_s=0.001,
        readiness_timeout_s=0.01,
    )
    http_client = httpx.Client(
        base_url="https://api.runpod.io/v2",
        transport=httpx.MockTransport(handler),
    )
    client = RunPodClient(config, client=http_client)

    lease = client.provision(qualification_id="qualification")
    client.terminate_and_confirm(lease.pod_id)

    assert lease.hourly_cost_usd == 1.25
    assert deleted == ["/v2/pods/pod-1"]


def test_runpod_ephemeral_target_preserves_served_engine_contract(
    tmp_path: Path,
) -> None:
    contract = ServedEngineContract(
        backend="llama_server-cuda",
        parallel=16,
        kv_unified=True,
        probe_concurrency=4,
    )
    target = FreshInstallTarget(
        kind="runpod",
        platform="nvidia",
        hardware_class="nvidia-cuda",
        eligible=True,
        expected_backends=["llama_server", "llama_server-cuda"],
        served_engine_contract=contract,
        vision_contract="unavailable",
        text_models=["unsloth/Llama-3.2-1B-Instruct-GGUF"],
    )
    runpod_config = RunPodFreshInstallConfig(
        ssh_public_key_file=tmp_path / "id.pub",
        ssh_private_key_file=tmp_path / "id",
        image_name="nvidia/cuda-node-neutral",
        gpu_type_ids=["NVIDIA L4"],
    )

    ephemeral = _runpod_ephemeral_target(
        target=target,
        runpod_config=runpod_config,
        endpoint=RunPodSshEndpoint(host="203.0.113.10", port=22198),
    )

    assert ephemeral.served_engine_contract == contract
    assert ephemeral.expected_backends == target.expected_backends
    assert ephemeral.text_models == target.text_models


def test_runpod_rejects_over_ceiling_pod_only_after_confirmed_deletion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    public_key = tmp_path / "id.pub"
    private_key = tmp_path / "id"
    public_key.write_text("ssh-ed25519 AAAATEST qualification")
    private_key.write_text("private")
    monkeypatch.setenv("RUNPOD_API_KEY", "secret")
    probes = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal probes
        if request.method == "POST":
            return httpx.Response(
                201,
                json={"id": "pod-costly", "cost": 5.0},
            )
        if request.method == "DELETE":
            return httpx.Response(204)
        probes += 1
        if probes == 1:
            return httpx.Response(200, json={"status": "RUNNING"})
        return httpx.Response(404)

    config = RunPodFreshInstallConfig(
        ssh_public_key_file=public_key,
        ssh_private_key_file=private_key,
        image_name="nvidia/cuda-node-neutral",
        gpu_type_ids=["NVIDIA L4"],
        maximum_hourly_cost_usd=2,
        poll_interval_s=0.001,
        readiness_timeout_s=0.01,
    )
    http_client = httpx.Client(
        base_url="https://api.runpod.io/v2",
        transport=httpx.MockTransport(handler),
    )
    client = RunPodClient(config, client=http_client)

    with pytest.raises(RuntimeError, match="ceiling"):
        client.provision(qualification_id="qualification")

    assert probes == 2


def test_runpod_deletes_created_pod_when_cost_metadata_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    public_key = tmp_path / "id.pub"
    private_key = tmp_path / "id"
    public_key.write_text("ssh-ed25519 AAAATEST qualification")
    private_key.write_text("private")
    monkeypatch.setenv("RUNPOD_API_KEY", "secret")
    deleted: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(201, json={"id": "pod-unknown-cost"})
        if request.method == "DELETE":
            deleted.append(request.url.path)
            return httpx.Response(204)
        return httpx.Response(404)

    config = RunPodFreshInstallConfig(
        ssh_public_key_file=public_key,
        ssh_private_key_file=private_key,
        image_name="nvidia/cuda-node-neutral",
        gpu_type_ids=["NVIDIA L4"],
        maximum_hourly_cost_usd=2,
        poll_interval_s=0.001,
        readiness_timeout_s=0.01,
    )
    http_client = httpx.Client(
        base_url="https://api.runpod.io/v2",
        transport=httpx.MockTransport(handler),
    )
    client = RunPodClient(config, client=http_client)

    with pytest.raises(RuntimeError, match="omitted hourly cost"):
        client.provision(qualification_id="qualification")

    assert deleted == ["/v2/pods/pod-unknown-cost"]


def _runpod_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    gpu_type_ids: list[str] | None = None,
) -> RunPodClient:
    public_key = tmp_path / "id.pub"
    private_key = tmp_path / "id"
    public_key.write_text("ssh-ed25519 AAAATEST qualification")
    private_key.write_text("private")
    monkeypatch.setenv("RUNPOD_API_KEY", "secret")
    config = RunPodFreshInstallConfig(
        ssh_public_key_file=public_key,
        ssh_private_key_file=private_key,
        image_name="nvidia/cuda-node-neutral",
        gpu_type_ids=gpu_type_ids or ["NVIDIA L4"],
        maximum_hourly_cost_usd=2,
        poll_interval_s=0.001,
        readiness_timeout_s=0.01,
    )
    return RunPodClient(
        config,
        client=httpx.Client(
            base_url="https://api.runpod.io/v2",
            transport=httpx.MockTransport(handler),
        ),
    )


def test_runpod_tries_each_gpu_type_in_order_until_one_is_accepted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """v2 takes one GPU type per request; a refused type falls to the next."""

    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            gpu = json.loads(request.content)["gpu"]["id"]
            requested.append(gpu)
            if gpu == "NVIDIA L4":
                return httpx.Response(400, json={"title": "no capacity"})
            return httpx.Response(201, json={"id": "pod-a40", "cost": 0.44})
        return httpx.Response(404)

    client = _runpod_client(
        tmp_path, monkeypatch, handler, gpu_type_ids=["NVIDIA L4", "NVIDIA A40"]
    )

    lease = client.provision(qualification_id="qualification")

    assert requested == ["NVIDIA L4", "NVIDIA A40"]
    assert lease.pod_id == "pod-a40"


def test_runpod_reports_every_refused_gpu_type(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(500, json={"title": "unavailable"})
        return httpx.Response(404)

    client = _runpod_client(
        tmp_path, monkeypatch, handler, gpu_type_ids=["NVIDIA L4", "NVIDIA A40"]
    )

    with pytest.raises(RuntimeError, match="NVIDIA L4: HTTP 500; NVIDIA A40: HTTP 500"):
        client.provision(qualification_id="qualification")


def test_runpod_stops_on_a_rejected_credential(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    posts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal posts
        posts += 1
        return httpx.Response(401, json={"title": "unauthorized"})

    client = _runpod_client(
        tmp_path, monkeypatch, handler, gpu_type_ids=["NVIDIA L4", "NVIDIA A40"]
    )

    with pytest.raises(httpx.HTTPStatusError):
        client.provision(qualification_id="qualification")
    assert posts == 1


def test_runpod_deletes_a_pod_that_arrives_with_a_network_volume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deleted: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(
                201,
                json={
                    "id": "pod-volume",
                    "cost": 0.5,
                    "mounts": {"network": [{"volumeId": "vol", "path": "/workspace"}]},
                },
            )
        if request.method == "DELETE":
            deleted.append(request.url.path)
            return httpx.Response(204)
        return httpx.Response(404)

    client = _runpod_client(tmp_path, monkeypatch, handler)

    with pytest.raises(RuntimeError, match="network volume"):
        client.provision(qualification_id="qualification")
    assert deleted == ["/v2/pods/pod-volume"]


def test_runpod_teardown_accepts_a_terminated_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """v2 defines TERMINATED as permanently deleted; it confirms teardown."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            return httpx.Response(204)
        return httpx.Response(200, json={"id": "pod-1", "status": "TERMINATED"})

    client = _runpod_client(tmp_path, monkeypatch, handler)

    client.terminate_and_confirm("pod-1")


def test_runpod_ssh_endpoint_waits_for_runtime_ports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``runtime`` is null until RUNNING; no endpoint is returned before it."""

    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(200, json={"status": "STARTING", "runtime": None})
        return httpx.Response(
            200,
            json={
                "status": "RUNNING",
                "runtime": {
                    "ports": [
                        {
                            "private": 22,
                            "public": 40022,
                            "type": "tcp",
                            "ip": "198.51.100.7",
                        }
                    ]
                },
            },
        )

    client = _runpod_client(tmp_path, monkeypatch, handler)
    client.config = client.config.model_copy(update={"readiness_timeout_s": 1.0})
    monkeypatch.setattr(runpod_module, "_ssh_banner_ready", lambda *_a, **_k: True)

    endpoint = client.wait_for_ssh("pod-1")

    assert calls == 2
    assert (endpoint.host, endpoint.port) == ("198.51.100.7", 40022)


def test_cancelled_runpod_deadline_does_not_reenter_teardown() -> None:
    terminated: list[str] = []

    class FakeRunPodClient:
        def terminate_and_confirm(self, pod_id: str) -> None:
            terminated.append(pod_id)

    fired = threading.Event()
    cancelled = threading.Event()
    cancelled.set()
    errors: list[Exception] = []

    fresh_install_module._runpod_deadline_teardown(
        client=cast(RunPodClient, FakeRunPodClient()),
        pod_id="pod-already-terminating",
        fired=fired,
        cancelled=cancelled,
        errors=errors,
        teardown_lock=threading.Lock(),
    )

    assert fired.is_set()
    assert terminated == []
    assert errors == []


def test_runpod_ssh_readiness_waits_for_a_real_sshd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A RUNNING pod whose sshd is still booting must not be handed back.

    RunPod publishes the port mapping as soon as the container starts, while
    the bootstrap is still installing and launching sshd. Trusting provider
    metadata alone returned an endpoint that refused the controller's tunnel
    and failed qualification on a pod that was merely slow to boot.
    """

    public_key = tmp_path / "id.pub"
    private_key = tmp_path / "id"
    public_key.write_text("ssh-ed25519 AAAATEST qualification")
    private_key.write_text("private")
    monkeypatch.setenv("RUNPOD_API_KEY", "secret")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "status": "RUNNING",
                "runtime": {
                    "ports": [
                        {
                            "private": 8888,
                            "public": 31000,
                            "type": "http",
                            "ip": "203.0.113.10",
                        },
                        {
                            "private": 22,
                            "public": 22198,
                            "type": "tcp",
                            "ip": "203.0.113.10",
                        },
                    ]
                },
            },
        )

    config = RunPodFreshInstallConfig(
        ssh_public_key_file=public_key,
        ssh_private_key_file=private_key,
        image_name="nvidia/cuda-node-neutral",
        gpu_type_ids=["NVIDIA L4"],
        poll_interval_s=0.001,
        readiness_timeout_s=0.05,
    )
    http_client = httpx.Client(
        base_url="https://api.runpod.io/v2",
        transport=httpx.MockTransport(handler),
    )
    client = RunPodClient(config, client=http_client)

    banners: list[bool] = [False, False, True]
    attempts = 0

    def fake_banner(host: str, port: int, **_kwargs: object) -> bool:
        nonlocal attempts
        assert (host, port) == ("203.0.113.10", 22198)
        result = banners[min(attempts, len(banners) - 1)]
        attempts += 1
        return result

    monkeypatch.setattr(runpod_module, "_ssh_banner_ready", fake_banner)

    endpoint = client.wait_for_ssh("pod-1")

    assert attempts == 3, "readiness must keep polling while sshd is refusing"
    assert (endpoint.host, endpoint.port) == ("203.0.113.10", 22198)


def test_runpod_ssh_readiness_times_out_when_sshd_never_answers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pod that never serves SSH fails on the deadline, not on first probe."""

    public_key = tmp_path / "id.pub"
    private_key = tmp_path / "id"
    public_key.write_text("ssh-ed25519 AAAATEST qualification")
    private_key.write_text("private")
    monkeypatch.setenv("RUNPOD_API_KEY", "secret")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "status": "RUNNING",
                "runtime": {
                    "ports": [
                        {
                            "private": 8888,
                            "public": 31000,
                            "type": "http",
                            "ip": "203.0.113.10",
                        },
                        {
                            "private": 22,
                            "public": 22198,
                            "type": "tcp",
                            "ip": "203.0.113.10",
                        },
                    ]
                },
            },
        )

    config = RunPodFreshInstallConfig(
        ssh_public_key_file=public_key,
        ssh_private_key_file=private_key,
        image_name="nvidia/cuda-node-neutral",
        gpu_type_ids=["NVIDIA L4"],
        poll_interval_s=0.001,
        readiness_timeout_s=0.02,
    )
    http_client = httpx.Client(
        base_url="https://api.runpod.io/v2",
        transport=httpx.MockTransport(handler),
    )
    client = RunPodClient(config, client=http_client)
    monkeypatch.setattr(
        runpod_module, "_ssh_banner_ready", lambda *_args, **_kwargs: False
    )

    with pytest.raises(TimeoutError, match="readiness deadline"):
        client.wait_for_ssh("pod-1")


def test_ssh_host_key_policy_is_strict_for_inventory_and_lenient_for_pods(
    tmp_path: Path,
) -> None:
    """Only an ephemeral pod may trust an unknown host key.

    A provider pod's host key is generated at boot and its address/port pairs
    are recycled between pods, so strict checking rejected the controller's
    very first connection. Real fleet hardware keeps strict checking, because
    there a changed host key is a signal worth stopping on.
    """

    inventory = _physical_target()
    ephemeral = FreshInstallTarget(
        kind="physical",
        platform="nvidia",
        hardware_class="nvidia-cuda",
        eligible=True,
        ssh_host="203.0.113.10",
        ssh_user="root",
        ssh_port=22198,
        ssh_identity_file=tmp_path / "pod-key",
        accept_unknown_host_key=True,
        service_manager="command",
        service_stop_command="true",
        service_start_command="true",
        isolation_enter_command="true",
        isolation_exit_command="true",
        expected_backends=["llama_server", "llama_server-cuda"],
        vision_contract="unavailable",
        text_models=["unsloth/Llama-3.2-1B-Instruct-GGUF"],
    )

    strict_prefix = SshTargetController(inventory)._ssh_prefix()  # pyright: ignore[reportPrivateUsage]
    lenient_prefix = SshTargetController(ephemeral)._ssh_prefix()  # pyright: ignore[reportPrivateUsage]
    lenient_scp = SshTargetController(ephemeral)._scp_prefix()  # pyright: ignore[reportPrivateUsage]

    assert "StrictHostKeyChecking=accept-new" not in strict_prefix
    assert "UserKnownHostsFile=/dev/null" not in strict_prefix
    assert "StrictHostKeyChecking=accept-new" in lenient_prefix
    assert "UserKnownHostsFile=/dev/null" in lenient_prefix
    assert "UserKnownHostsFile=/dev/null" in lenient_scp
    for prefix in (strict_prefix, lenient_prefix, lenient_scp):
        assert "ServerAliveInterval=10" in prefix
        assert "ServerAliveCountMax=3" in prefix
        assert "TCPKeepAlive=yes" in prefix


class _StubContractClient:
    """Minimal API stand-in for the fresh-runtime contract assertions."""

    def __init__(self, reported_commit: str | None = None) -> None:
        self.base_url = "http://127.0.0.1:52415"
        self.request_timeout_s = 5.0
        self.reported_commit = reported_commit

    def get_state(self) -> dict[str, object]:
        """Return one node advertising the expected backend and transport."""

        return {
            "nodeResources": {
                "node-a": {
                    "backends": ["llama_server", "llama_server-vulkan"],
                    "dataTransport": "zenoh",
                }
            },
            "nodeIdentities": {"node-a": {}},
        }

    def get_diagnostics_node(self) -> dict[str, object]:
        """Return runtime provenance carrying this stub's reported commit."""

        return {"runtime": {"skulkCommit": self.reported_commit}}


def test_fresh_contract_checks_topology_and_backends_from_one_snapshot() -> None:
    """A transient peer cannot disappear between topology and backend checks."""

    class DepartingPeerClient(_StubContractClient):
        state_reads = 0

        def get_state(self) -> dict[str, object]:
            self.state_reads += 1
            state = super().get_state()
            if self.state_reads == 1:
                resources = cast(dict[str, object], state["nodeResources"])
                identities = cast(dict[str, object], state["nodeIdentities"])
                resources["departing-peer"] = {}
                identities["departing-peer"] = {}
            return state

    client = DepartingPeerClient()

    with pytest.raises(UnexpectedFreshInstallPeerError, match="observed 2"):
        qualification_checks_module.assert_fresh_runtime_contract(
            cast(SkulkClient, client),
            expected_backends=["llama_server"],
            expected_transport="zenoh",
            expected_commit=None,
        )

    assert client.state_reads == 1


def test_fresh_single_node_rejects_a_peer_joining_after_startup() -> None:
    """Isolation is a continuous invariant, not only a startup assertion."""

    class PeerJoiningClient(_StubContractClient):
        peer_joined = False

        def get_state(self) -> dict[str, object]:
            state = super().get_state()
            if self.peer_joined:
                resources = cast(dict[str, object], state["nodeResources"])
                identities = cast(dict[str, object], state["nodeIdentities"])
                resources["node-b"] = {}
                identities["node-b"] = {}
            return state

    client = PeerJoiningClient()
    expected_node_id = assert_fresh_single_node(cast(SkulkClient, client))
    client.peer_joined = True

    with pytest.raises(UnexpectedFreshInstallPeerError, match="observed 2"):
        assert_fresh_single_node(
            cast(SkulkClient, client),
            expected_node_id=expected_node_id,
        )


def test_fresh_single_node_rejects_runtime_identity_replacement() -> None:
    """A transparent fresh-process restart cannot satisfy the same leg."""

    class ReplacementClient(_StubContractClient):
        node_id = "node-a"

        def get_state(self) -> dict[str, object]:
            return {
                "nodeResources": {self.node_id: {}},
                "nodeIdentities": {self.node_id: {}},
            }

    client = ReplacementClient()
    expected_node_id = assert_fresh_single_node(cast(SkulkClient, client))
    client.node_id = "node-replacement"

    with pytest.raises(RuntimeError, match="identity changed"):
        assert_fresh_single_node(
            cast(SkulkClient, client),
            expected_node_id=expected_node_id,
        )


def test_fresh_cluster_requires_exact_stable_membership() -> None:
    class FleetClient(_StubContractClient):
        node_ids = ["node-a", "node-b", "node-c"]

        def get_state(self) -> dict[str, object]:
            return {
                "nodeResources": {
                    node_id: {
                        "backends": ["mlx"],
                        "dataTransport": "zenoh",
                    }
                    for node_id in self.node_ids
                },
                "nodeIdentities": {node_id: {} for node_id in self.node_ids},
            }

    client = FleetClient()
    expected = assert_fresh_cluster(
        cast(SkulkClient, client),
        expected_node_count=3,
    )
    assert expected == frozenset({"node-a", "node-b", "node-c"})

    client.node_ids = ["node-a", "node-b", "node-replacement"]
    with pytest.raises(RuntimeError, match="identity changed"):
        assert_fresh_cluster(
            cast(SkulkClient, client),
            expected_node_count=3,
            expected_node_ids=expected,
        )

    client.node_ids.append("incidental-node")
    with pytest.raises(UnexpectedFreshInstallPeerError, match="expected 3"):
        assert_fresh_cluster(
            cast(SkulkClient, client),
            expected_node_count=3,
            expected_node_ids=expected,
        )


def test_fresh_runtime_contract_requires_every_member_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pinned = "32fffb7a36f9872b361c20ef47888f452211a8b6"

    class FleetContractClient(_StubContractClient):
        commits = {"node-a": "32fffb7", "node-b": "32fffb7"}

        def get_state(self) -> dict[str, object]:
            return {
                "nodeResources": {
                    "node-a": {
                        "backends": ["mlx"],
                        "dataTransport": "zenoh",
                    },
                    "node-b": {
                        "backends": ["llama_server"],
                        "dataTransport": "zenoh",
                    },
                },
                "nodeIdentities": {
                    node_id: {"skulkCommit": commit}
                    for node_id, commit in self.commits.items()
                },
            }

        def get_diagnostics_node(self) -> dict[str, object]:
            return {"runtime": {"skulkCommit": "32fffb7"}}

    monkeypatch.setattr(
        qualification_checks_module.httpx,
        "get",
        lambda *_args, **_kwargs: httpx.Response(
            200,
            text='<html><body><div id="root"></div></body></html>',
        ),
    )
    client = FleetContractClient()
    provenance = assert_fresh_runtime_contract(
        cast(SkulkClient, client),
        expected_backends=["mlx", "llama_server"],
        expected_transport="zenoh",
        expected_commit=pinned,
        expected_node_count=2,
    )
    assert provenance.node_count == 2

    client.commits["node-b"] = "deadbee"
    with pytest.raises(RuntimeError, match="did not match the pinned candidate"):
        assert_fresh_runtime_contract(
            cast(SkulkClient, client),
            expected_backends=["mlx", "llama_server"],
            expected_transport="zenoh",
            expected_commit=pinned,
            expected_node_count=2,
        )


def test_runtime_monitor_remembers_a_transient_peer_join(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A peer that joins and leaves inside one inference still fails the leg."""

    class PeerJoiningMonitorClient(_StubContractClient):
        state_reads = 0

        def __enter__(self) -> "PeerJoiningMonitorClient":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def get_state(self) -> dict[str, object]:
            state = super().get_state()
            self.state_reads += 1
            if self.state_reads == 2:
                resources = cast(dict[str, object], state["nodeResources"])
                identities = cast(dict[str, object], state["nodeIdentities"])
                resources["transient-peer"] = {}
                identities["transient-peer"] = {}
            return state

    monkeypatch.setattr(
        fresh_install_module,
        "SkulkClient",
        lambda *_args, **_kwargs: PeerJoiningMonitorClient(),
    )
    monitor = fresh_install_module._FreshRuntimeMonitor(  # pyright: ignore[reportPrivateUsage]
        api_base_url="http://127.0.0.1:52415",
        expected_node_id="node-a",
        poll_interval_s=1,
        request_timeout_s=1,
    )
    monitor._poll_interval_s = 0.001  # pyright: ignore[reportPrivateUsage]

    with (
        pytest.raises(UnexpectedFreshInstallPeerError, match="observed 2"),
        monitor,
    ):
        time.sleep(0.05)


@pytest.mark.parametrize(
    ("contract", "served", "expected_failure"),
    [
        ("required", True, None),
        ("required", False, "did not serve the production dashboard build"),
        ("absent", False, None),
        ("absent", True, "declared headless"),
    ],
)
def test_dashboard_contract_asserts_both_shipped_shapes(
    monkeypatch: pytest.MonkeyPatch,
    contract: str,
    served: bool,
    expected_failure: str | None,
) -> None:
    """The low-level checker still asserts explicit headless experiments."""

    body = '<html><body><div id="root"></div></body></html>' if served else "not found"

    def fake_get(url: str, timeout: float | None = None) -> httpx.Response:
        return httpx.Response(200 if served else 404, text=body)

    monkeypatch.setattr(qualification_checks_module.httpx, "get", fake_get)
    client = cast(SkulkClient, _StubContractClient())

    if expected_failure is None:
        provenance = qualification_checks_module.assert_fresh_runtime_contract(
            client,
            expected_backends=["llama_server"],
            expected_transport="zenoh",
            expected_commit=None,
            dashboard_contract=cast(DashboardContract, contract),
        )
        assert provenance.dashboard_build_present is served
        return

    with pytest.raises(RuntimeError, match=expected_failure):
        qualification_checks_module.assert_fresh_runtime_contract(
            client,
            expected_backends=["llama_server"],
            expected_transport="zenoh",
            expected_commit=None,
            dashboard_contract=cast(DashboardContract, contract),
        )


def test_eligible_release_target_requires_dashboard() -> None:
    """An eligible default-install target cannot weaken the dashboard gate."""

    target_data = _physical_target().model_dump()
    target_data["dashboard_contract"] = "absent"

    with pytest.raises(
        ValidationError,
        match="eligible release qualification targets must require the dashboard",
    ):
        FreshInstallTarget.model_validate(target_data)


@pytest.mark.parametrize(
    ("reported_commit", "matches"),
    [
        ("32fffb7", True),
        ("32fffb7a36f9872b361c20ef47888f452211a8b6", True),
        ("32FFFB7", True),
        ("32fffb8", False),
        ("32fff", False),
        ("unknown", False),
        (None, False),
    ],
)
def test_pinned_commit_matches_the_runtime_abbreviation(
    monkeypatch: pytest.MonkeyPatch,
    reported_commit: str | None,
    matches: bool,
) -> None:
    """A pinned full SHA must match the node's abbreviated commit.

    Qualification pins a 40-character SHA, but a node reports
    `git rev-parse --short HEAD`, so an equality test could never succeed and
    every leg stalled until the readiness deadline. Skulk compares builds by
    abbreviation, and this applies the same contract: prefix match, no shorter
    than git's minimum abbreviation, and never a match on an unknown commit.
    """

    pinned = "32fffb7a36f9872b361c20ef47888f452211a8b6"

    def fake_get(url: str, timeout: float | None = None) -> httpx.Response:
        return httpx.Response(
            200, text='<html><body><div id="root"></div></body></html>'
        )

    monkeypatch.setattr(qualification_checks_module.httpx, "get", fake_get)
    client = cast(SkulkClient, _StubContractClient(reported_commit))

    if matches:
        provenance = qualification_checks_module.assert_fresh_runtime_contract(
            client,
            expected_backends=["llama_server"],
            expected_transport="zenoh",
            expected_commit=pinned,
        )
        # The report records what the node actually said, not the pinned value.
        assert provenance.resolved_commit == reported_commit
        return

    with pytest.raises(RuntimeError, match="did not match the pinned candidate"):
        qualification_checks_module.assert_fresh_runtime_contract(
            client,
            expected_backends=["llama_server"],
            expected_transport="zenoh",
            expected_commit=pinned,
        )


class _StubProvisionClient:
    """Record the store and placement calls a headless provisioning leg makes."""

    def __init__(
        self,
        *,
        download_states: list[str],
        placement_ready: bool = True,
        card_add_error: Exception | None = None,
        download_request_error: Exception | None = None,
        previews: list[dict[str, object]] | None = None,
        catalog_model_ids: list[str] | None = None,
    ) -> None:
        self.calls: list[str] = []
        self._catalog_model_ids = catalog_model_ids or []
        self._download_states = iter(download_states)
        self._placement_ready = placement_ready
        self._card_add_error = card_add_error
        self._download_request_error = download_request_error
        default_preview: dict[str, object] = {
            "sharding": "single",
            "instance_meta": "TextInstance",
        }
        self._previews = previews if previews is not None else [default_preview]
        self.placement_request: dict[str, object] | None = None

    def list_models(self) -> list[dict[str, object]]:
        self.calls.append("list_models")
        return [{"id": model_id} for model_id in self._catalog_model_ids]

    def add_model_card(self, model_id: str) -> dict[str, object] | None:
        self.calls.append("add_model_card")
        if self._card_add_error is not None:
            raise self._card_add_error
        return {"model_id": model_id}

    def request_store_download(self, model_id: str) -> dict[str, object] | None:
        self.calls.append("request_store_download")
        if self._download_request_error is not None:
            raise self._download_request_error
        return {"model_id": model_id}

    def get_store_download_status(self, model_id: str) -> dict[str, object] | None:
        self.calls.append("get_store_download_status")
        return {"status": next(self._download_states)}

    def get_placement_previews(self, model_id: str) -> list[dict[str, object]]:
        self.calls.append("get_placement_previews")
        return self._previews

    def place_model(self, **kwargs: object) -> dict[str, object] | None:
        self.calls.append("place_model")
        self.placement_request = dict(kwargs)
        return {"instance_id": "instance-a"}

    def find_placements_for_model(self, model_id: str) -> list[PlacementResult]:
        self.calls.append("find_placements_for_model")
        return [
            PlacementResult(
                model_id=model_id,
                instance_id="instance-a",
                ready=self._placement_ready,
                terminal_failure=not self._placement_ready,
                runner_failure_messages=(
                    [] if self._placement_ready else ["runner exited"]
                ),
            )
        ]


def test_headless_provisioning_walks_the_same_path_the_dashboard_drives() -> None:
    """A target with no web UI must still download, place, and mount the model.

    The browser journey is what provisions the model on a target that serves
    the UI. A headless node has no UI to drive, so it walks the identical
    store-download-then-place endpoints rather than skipping provisioning and
    asking the direct-API parity check to serve a model that was never mounted.
    """

    model_id = "unsloth/Llama-3.2-1B-Instruct-GGUF"
    client = _StubProvisionClient(
        download_states=["downloading", "complete"],
        catalog_model_ids=[model_id],
    )

    _provision_model_over_api(
        cast(SkulkClient, client),
        model_id=model_id,
        model_ready_timeout_s=30,
        poll_interval_s=0,
        heartbeat=None,
    )

    assert client.calls == [
        "list_models",
        "request_store_download",
        "get_store_download_status",
        "get_store_download_status",
        "get_placement_previews",
        "place_model",
        "find_placements_for_model",
    ]
    assert client.placement_request == {
        "model_id": model_id,
        "sharding": "single",
        "instance_meta": "TextInstance",
        "min_nodes": 1,
        "excluded_nodes": [],
    }


def test_headless_provisioning_checks_runtime_during_long_polls() -> None:
    """A peer arriving during a download must abort before placement."""

    model_id = "unsloth/Llama-3.2-1B-Instruct-GGUF"
    client = _StubProvisionClient(
        download_states=["downloading", "complete"],
        catalog_model_ids=[model_id],
    )
    checks = 0

    def fail_after_download_starts() -> None:
        nonlocal checks
        checks += 1
        if checks == 3:
            raise UnexpectedFreshInstallPeerError("peer joined")

    with pytest.raises(UnexpectedFreshInstallPeerError, match="peer joined"):
        _provision_model_over_api(
            cast(SkulkClient, client),
            model_id=model_id,
            model_ready_timeout_s=30,
            poll_interval_s=0,
            heartbeat=None,
            runtime_check=fail_after_download_starts,
        )

    assert "place_model" not in client.calls


def test_headless_provisioning_never_overrides_a_shipped_card() -> None:
    """A model the release ships a card for must not be re-added from the hub.

    ``POST /models/add`` stores a Hugging Face card as a *custom* card, which
    then overrides the shipped one. Adding it here would qualify a card the
    release does not ship. This mirrors the dashboard, which offers "Download"
    for a catalog model and "Add and download" only for one that is not.
    """

    shipped = _StubProvisionClient(
        download_states=["complete"],
        catalog_model_ids=["unsloth/Llama-3.2-1B-Instruct-GGUF"],
    )
    _provision_model_over_api(
        cast(SkulkClient, shipped),
        model_id="unsloth/Llama-3.2-1B-Instruct-GGUF",
        model_ready_timeout_s=30,
        poll_interval_s=0,
        heartbeat=None,
    )
    assert "add_model_card" not in shipped.calls

    uncarded = _StubProvisionClient(
        download_states=["complete"],
        catalog_model_ids=["some/other-model"],
    )
    _provision_model_over_api(
        cast(SkulkClient, uncarded),
        model_id="unsloth/Llama-3.2-1B-Instruct-GGUF",
        model_ready_timeout_s=30,
        poll_interval_s=0,
        heartbeat=None,
    )
    assert "add_model_card" in uncarded.calls


def test_headless_provisioning_failures_fail_the_leg() -> None:
    """Provisioning is a release gate, so no step may degrade into a warning."""

    unreachable = httpx.ConnectError("store unreachable")
    download_refused = _StubProvisionClient(
        download_states=[],
        card_add_error=unreachable,
        download_request_error=unreachable,
    )
    with pytest.raises(RuntimeError, match="after card add failed"):
        _provision_model_over_api(
            cast(SkulkClient, download_refused),
            model_id="model",
            model_ready_timeout_s=30,
            poll_interval_s=0,
            heartbeat=None,
        )

    download_failed = _StubProvisionClient(download_states=["failed"])
    with pytest.raises(RuntimeError, match="store download failed"):
        _provision_model_over_api(
            cast(SkulkClient, download_failed),
            model_id="model",
            model_ready_timeout_s=30,
            poll_interval_s=0,
            heartbeat=None,
        )

    runner_failed = _StubProvisionClient(
        download_states=["complete"], placement_ready=False
    )
    with pytest.raises(RuntimeError, match="runner failed"):
        _provision_model_over_api(
            cast(SkulkClient, runner_failed),
            model_id="model",
            model_ready_timeout_s=30,
            poll_interval_s=0,
            heartbeat=None,
        )

    no_preview = _StubProvisionClient(download_states=["complete"], previews=[])
    with pytest.raises(RuntimeError, match="no viable placement preview"):
        _provision_model_over_api(
            cast(SkulkClient, no_preview),
            model_id="model",
            model_ready_timeout_s=30,
            poll_interval_s=0,
            heartbeat=None,
        )

    only_rejected = _StubProvisionClient(
        download_states=["complete"],
        previews=[{"sharding": "single", "error": "does not fit"}],
    )
    with pytest.raises(RuntimeError, match="no viable placement preview"):
        _provision_model_over_api(
            cast(SkulkClient, only_rejected),
            model_id="model",
            model_ready_timeout_s=30,
            poll_interval_s=0,
            heartbeat=None,
        )


def test_headless_provisioning_skips_previews_the_planner_rejected() -> None:
    """A rejected preview listed first must not shadow a viable one behind it.

    ``/instance/previews`` lists options the planner examined, and an option it
    rejected carries an error. Taking the first entry blindly would place
    against a rejected option and fail a target that was in fact offering a
    working placement, which is the exact false-failure class this gate exists
    to avoid.
    """

    rejected: dict[str, object] = {
        "sharding": "pipeline",
        "instance_meta": "TextInstance",
        "error": "model does not fit on the available nodes",
    }
    viable: dict[str, object] = {
        "sharding": "single",
        "instance_meta": "TextInstance",
    }
    client = _StubProvisionClient(
        download_states=["complete"], previews=[rejected, viable]
    )

    _provision_model_over_api(
        cast(SkulkClient, client),
        model_id="model",
        model_ready_timeout_s=30,
        poll_interval_s=0,
        heartbeat=None,
    )

    assert client.placement_request is not None
    assert client.placement_request["sharding"] == "single"


class _StubConsentDialog:
    """Stand in for the Playwright locator of the first-run consent modal."""

    def __init__(self, *, visible: bool) -> None:
        self._visible = visible
        self._pending_click = ""
        self.clicked: list[str] = []
        self.waited_states: list[str] = []

    def wait_for(self, *, state: str, timeout: float) -> None:
        self.waited_states.append(state)
        if state == "visible" and not self._visible:
            raise TimeoutError("consent dialog never appeared")

    def get_by_role(self, role: str, *, name: str, exact: bool) -> "_StubConsentDialog":
        self._pending_click = f"{role}:{name}"
        return self

    def click(self) -> None:
        self.clicked.append(self._pending_click)


class _StubConsentPage:
    def __init__(self, dialog: _StubConsentDialog) -> None:
        self._dialog = dialog

    def get_by_role(self, role: str) -> "_StubConsentPage":
        return self

    def get_by_text(self, text: str, *, exact: bool) -> str:
        return text

    def filter(self, *, has: object) -> _StubConsentDialog:
        return self._dialog


def test_first_run_consent_modal_is_answered_not_bypassed() -> None:
    """A clean machine shows a blocking consent modal that the journey answers.

    The modal covers the page and intercepts every pointer event until it is
    answered, so a fresh install fails at the first click without this. A
    long-lived operator browser stamped its marker long ago and never sees it,
    which is exactly the fleet-versus-new-user delta this records. "Not now"
    is the deliberate answer: it leaves fleet consent unasked, so a throwaway
    qualification node never enables collection or publishes anything.
    """

    qualifier = DashboardQualifier(
        api_base_url="http://example.invalid",
        artifact_directory=Path("unused"),
        poll_interval_s=1,
        model_ready_timeout_s=1,
    )

    prompted_dialog = _StubConsentDialog(visible=True)
    prompted = qualifier._dismiss_first_run_consent(  # pyright: ignore[reportPrivateUsage]
        cast(Page, _StubConsentPage(prompted_dialog))
    )
    assert prompted is True
    assert prompted_dialog.clicked == ["button:Not now"]
    assert prompted_dialog.waited_states == ["visible", "hidden"]

    absent_dialog = _StubConsentDialog(visible=False)
    absent = qualifier._dismiss_first_run_consent(  # pyright: ignore[reportPrivateUsage]
        cast(Page, _StubConsentPage(absent_dialog))
    )
    assert absent is False
    assert absent_dialog.clicked == []


def _report_with(issues: list[Issue]) -> FreshInstallQualificationReport:
    """Build a minimal finished report carrying the given issues."""

    return FreshInstallQualificationReport(
        qualification_id="fresh-candidate-test",
        profile="candidate",
        platform="apple",
        hardware_class="test-class",
        started_at=datetime.now(UTC),
        install=InstallProvenance(
            mode="fresh_install",
            environment="fresh_install",
            data_transport="zenoh",
            node_count=1,
        ),
        issues=issues,
    )


def test_a_warning_does_not_fail_a_leg_that_otherwise_passed() -> None:
    """Only an error is a release gate; a warning is operator information.

    The fleet-size comparison was deliberately downgraded from a fatal
    restoration failure to a warning so a healthy target would stop being
    declared broken by the state of machines outside the experiment. Failing
    on any issue at all undid that: a leg whose every stage passed, whose
    target restored cleanly, and whose only finding was that warning was
    still reported as a failed release gate. This pins the distinction the
    downgrade was supposed to make.
    """

    warned = _report_with(
        [
            Issue(
                severity="warning",
                message=(
                    "restored fleet is smaller than before the run: 2 -> 1 "
                    "nodes; the target itself restored cleanly"
                ),
            )
        ]
    )
    assert _blocking_issues(warned) == []

    informational = _report_with([Issue(severity="info", message="noted")])
    assert _blocking_issues(informational) == []

    failed = _report_with(
        [
            Issue(severity="warning", message="fleet came back smaller"),
            Issue(severity="error", message="fresh-install leg failed"),
        ]
    )
    blocking = _blocking_issues(failed)
    assert [issue.severity for issue in blocking] == ["error"]


class _StubConversationLocator:
    """Stand in for a Playwright locator used by the conversation reset."""

    def __init__(self, *, matches: int = 1) -> None:
        self.matches = matches
        self.clicks = 0
        self.selected: list[str] = []
        self.waited_states: list[str] = []

    def count(self) -> int:
        return self.matches

    def filter(self, *, visible: bool) -> "_StubConversationLocator":
        assert visible is True
        return self

    def click(self) -> None:
        self.clicks += 1

    @property
    def first(self) -> "_StubConversationLocator":
        return self

    def evaluate(self, expression: str) -> str:
        assert "tagName" in expression
        return "SELECT"

    def select_option(self, value: str) -> None:
        self.selected.append(value)

    def wait_for(self, *, state: str, timeout: float) -> None:
        self.waited_states.append(state)


class _StubConversationPage:
    """A dashboard page whose prior thread clears, or does not."""

    def __init__(self, *, stale_replies: int, clears: bool) -> None:
        self.new_button = _StubConversationLocator()
        self.model_selector = _StubConversationLocator()
        self.message_box = _StubConversationLocator()
        self.assistant = _StubConversationLocator(matches=stale_replies)
        self._clears = clears
        self.idle_polls = 0

    def get_by_role(
        self, role: str, *, name: str, exact: bool
    ) -> _StubConversationLocator:
        assert (role, name, exact) == ("button", "+ New", True)
        return self.new_button

    def get_by_label(self, label: str, *, exact: bool) -> _StubConversationLocator:
        assert exact is True
        if label == "Select chat model":
            return self.model_selector
        if label == "Chat message":
            return self.message_box
        if label == "Assistant message":
            return self.assistant
        raise AssertionError(f"unexpected label {label!r}")

    def wait_for_timeout(self, milliseconds: float) -> None:
        self.idle_polls += 1
        if self._clears:
            self.assistant.matches = 0


class _StubSelectedComposer:
    """Composer proving the sole ready model is already selected."""

    def __init__(self, *, count: int, placeholder: str = "") -> None:
        self.matches = count
        self.placeholder = placeholder
        self.selected: list[str] = []

    def count(self) -> int:
        return self.matches

    def wait_for(self, *, state: str, timeout: float) -> None:
        assert state == "visible"
        assert timeout == 30_000

    @property
    def first(self) -> "_StubSelectedComposer":
        return self

    def evaluate(self, expression: str) -> str:
        assert "tagName" in expression
        return "SELECT"

    def select_option(self, value: str) -> None:
        self.selected.append(value)

    def get_attribute(self, name: str) -> str:
        assert name == "placeholder"
        return self.placeholder


class _StubSelectedModelPage:
    """Chat page with either the explicit select or the sole-model composer."""

    def __init__(self, *, selector_count: int, placeholder: str) -> None:
        self.selector = _StubSelectedComposer(count=selector_count)
        self.message = _StubSelectedComposer(count=1, placeholder=placeholder)

    def get_by_label(self, label: str, *, exact: bool) -> _StubSelectedComposer:
        assert exact is True
        if label == "Select chat model":
            return self.selector
        if label == "Chat message":
            return self.message
        raise AssertionError(f"unexpected label {label!r}")


def test_chat_model_selection_accepts_the_sole_ready_model_composer() -> None:
    qualifier = DashboardQualifier(
        api_base_url="http://example.invalid",
        artifact_directory=Path("unused"),
        poll_interval_s=1,
        model_ready_timeout_s=1,
    )
    custom_selector_page = _StubSelectedModelPage(
        selector_count=0,
        placeholder="Message Qwen3.5-2B-4bit...",
    )
    qualifier._select_chat_model(  # pyright: ignore[reportPrivateUsage]
        cast(Page, custom_selector_page),
        model_id="mlx-community/Qwen3.5-2B-4bit",
    )

    explicit_selector_page = _StubSelectedModelPage(
        selector_count=1,
        placeholder="",
    )
    qualifier._select_chat_model(  # pyright: ignore[reportPrivateUsage]
        cast(Page, explicit_selector_page),
        model_id="org/model",
    )
    assert explicit_selector_page.selector.selected == ["org/model"]



class _StubTextMarker:
    """The inner text a menu option is filtered on."""

    def __init__(self, text: str) -> None:
        self.text = text


class _StubMenuOptions:
    """Listbox options, optionally filtered by one inner element's exact text."""

    def __init__(
        self,
        labels: list[tuple[str, str]],
        menu: "_StubDesignedMenu",
        matches: list[str] | None = None,
    ) -> None:
        self.labels = labels
        self.menu = menu
        self.matches = matches

    def filter(self, *, has: _StubTextMarker) -> "_StubMenuOptions":
        return _StubMenuOptions(
            self.labels,
            self.menu,
            [model_id for short_name, model_id in self.labels if has.text in (short_name, model_id)],
        )

    def count(self) -> int:
        return len(self.labels) if self.matches is None else len(self.matches)

    def click(self) -> None:
        assert self.matches is not None and len(self.matches) == 1
        self.menu.chosen = self.matches[0]
        self.menu.open = False


class _StubDesignedMenu:
    """A designed listbox menu: a labelled button opening role=option rows."""

    def __init__(self, labels: list[tuple[str, str]]) -> None:
        self.open = False
        self.chosen: str | None = None
        self.options = _StubMenuOptions(labels, self)

    # Trigger button.
    @property
    def first(self) -> "_StubDesignedMenu":
        return self

    def wait_for(self, *, state: str, timeout: float) -> None:
        if state == "hidden":
            assert not self.open

    def evaluate(self, expression: str) -> str:
        assert "tagName" in expression
        return "BUTTON"

    def get_attribute(self, name: str) -> str:
        assert name == "aria-expanded"
        return "true" if self.open else "false"

    def click(self) -> None:
        self.open = True

    def inner_text(self) -> str:
        return self.chosen.rsplit("/", maxsplit=1)[-1] if self.chosen else "Select"

    # Listbox.
    def get_by_role(self, role: str) -> _StubMenuOptions:
        assert role == "option"
        assert self.open
        return self.options


class _StubDesignedMenuPage:
    """Dashboard page exposing one designed model menu."""

    def __init__(self, menu: _StubDesignedMenu) -> None:
        self.menu = menu

    def get_by_label(self, label: str, *, exact: bool) -> _StubDesignedMenu:
        assert (label, exact) == ("Select chat model", True)
        return self.menu

    def get_by_role(self, role: str, *, name: str, exact: bool) -> _StubDesignedMenu:
        assert (role, name, exact) == ("listbox", "Select chat model", True)
        return self.menu

    def get_by_text(self, text: str, *, exact: bool) -> _StubTextMarker:
        assert exact is True
        return _StubTextMarker(text)


def test_designed_model_menu_chooses_the_exact_model() -> None:
    qualifier = DashboardQualifier(
        api_base_url="http://example.invalid",
        artifact_directory=Path("unused"),
        poll_interval_s=1,
        model_ready_timeout_s=1,
    )
    menu = _StubDesignedMenu(
        [
            ("Qwen3.5-2B-4bit", "mlx-community/Qwen3.5-2B-4bit"),
            ("Qwen3-VL-4B-Instruct-4bit", "mlx-community/Qwen3-VL-4B-Instruct-4bit"),
        ]
    )
    qualifier._choose_dashboard_model(  # pyright: ignore[reportPrivateUsage]
        cast(Page, _StubDesignedMenuPage(menu)),
        label="Select chat model",
        model_id="mlx-community/Qwen3-VL-4B-Instruct-4bit",
    )
    assert menu.chosen == "mlx-community/Qwen3-VL-4B-Instruct-4bit"
    assert menu.open is False


def test_designed_model_menu_refuses_an_ambiguous_or_missing_model() -> None:
    qualifier = DashboardQualifier(
        api_base_url="http://example.invalid",
        artifact_directory=Path("unused"),
        poll_interval_s=1,
        model_ready_timeout_s=1,
    )
    duplicate_short_names = _StubDesignedMenu(
        [
            ("model-4bit", "first-org/model-4bit"),
            ("model-4bit", "second-org/model-4bit"),
        ]
    )
    with pytest.raises(RuntimeError, match="no single option"):
        qualifier._choose_dashboard_model(  # pyright: ignore[reportPrivateUsage]
            cast(Page, _StubDesignedMenuPage(duplicate_short_names)),
            label="Select chat model",
            model_id="third-org/model-4bit",
        )
    assert duplicate_short_names.chosen is None

    # The full id still separates two options that share a short name.
    qualifier._choose_dashboard_model(  # pyright: ignore[reportPrivateUsage]
        cast(Page, _StubDesignedMenuPage(duplicate_short_names)),
        label="Select chat model",
        model_id="second-org/model-4bit",
    )
    assert duplicate_short_names.chosen == "second-org/model-4bit"


class _StubPersistedMessage:
    """One visible user or assistant message after a dashboard reload."""

    def __init__(self, text: str, *, attachment_name: str | None = None) -> None:
        self.text = text
        self.attachment_name = attachment_name

    def filter(self, *, visible: bool) -> "_StubPersistedMessage":
        assert visible is True
        return self

    @property
    def last(self) -> "_StubPersistedMessage":
        return self

    def wait_for(self, *, state: str, timeout: float) -> None:
        assert state == "visible"
        assert timeout == 30_000

    def inner_text(self) -> str:
        return self.text

    def get_by_alt_text(self, name: str) -> "_StubPersistedAttachment":
        return _StubPersistedAttachment(name == self.attachment_name)


class _StubPersistedAttachment:
    """Attachment locator whose visibility records persisted preview bytes."""

    def __init__(self, visible: bool) -> None:
        self.visible = visible

    def count(self) -> int:
        return int(self.visible)

    def is_visible(self) -> bool:
        return self.visible


class _StubPersistencePage:
    """Dashboard page exposing one persisted active conversation."""

    def __init__(self, *, attachment_name: str | None) -> None:
        self.user = _StubPersistedMessage(
            "Read qualification.png and report a green circle.",
            attachment_name=attachment_name,
        )
        self.assistant = _StubPersistedMessage("AB12CD green circle")
        self.reloads = 0

    def reload(self, *, wait_until: str) -> None:
        assert wait_until == "load"
        self.reloads += 1

    def wait_for_load_state(self, state: str, *, timeout: float) -> None:
        assert state == "networkidle"

    def get_by_label(self, label: str, *, exact: bool) -> _StubPersistedMessage:
        assert exact is True
        if label == "User message":
            return self.user
        if label == "Assistant message":
            return self.assistant
        raise AssertionError(f"unexpected label {label!r}")


def test_dashboard_reload_requires_text_and_attachment_persistence() -> None:
    qualifier = DashboardQualifier(
        api_base_url="http://example.invalid",
        artifact_directory=Path("unused"),
        poll_interval_s=1,
        model_ready_timeout_s=1,
    )
    page = _StubPersistencePage(attachment_name="qualification.png")

    conversation, attachment = qualifier._verify_conversation_persistence(  # pyright: ignore[reportPrivateUsage]
        cast(Page, page),
        expected_user_text="green circle",
        expected_assistant_text="AB12CD",
        attachment_name="qualification.png",
    )

    assert page.reloads == 1
    assert conversation is True
    assert attachment is True

    missing_attachment = _StubPersistencePage(attachment_name=None)
    conversation, attachment = qualifier._verify_conversation_persistence(  # pyright: ignore[reportPrivateUsage]
        cast(Page, missing_attachment),
        expected_user_text="green circle",
        expected_assistant_text="AB12CD",
        attachment_name="qualification.png",
    )
    assert conversation is True
    assert attachment is False


def test_dashboard_reload_can_use_text_journey_matcher() -> None:
    """Reload persistence for text checks must share the live echo contract."""

    qualifier = DashboardQualifier(
        api_base_url="http://example.invalid",
        artifact_directory=Path("unused"),
        poll_interval_s=1,
        model_ready_timeout_s=1,
    )
    phrase = "copper quartz 3543"
    page = _StubPersistencePage(attachment_name=None)
    page.user.text = echo_prompt(phrase)
    page.assistant.text = (
        "Welcome to Copper Quartz, where you're now staying in room 3543."
    )

    conversation, attachment = qualifier._verify_conversation_persistence(  # pyright: ignore[reportPrivateUsage]
        cast(Page, page),
        expected_user_text=echo_prompt(phrase),
        expected_assistant_text=phrase,
        attachment_name=None,
        assistant_matcher=lambda text: echo_matched(phrase, text),
    )

    assert conversation is True
    assert attachment is None


def test_dashboard_reload_accepts_grouped_vision_code() -> None:
    """A saved vision answer uses the live code contract, separators included."""

    qualifier = DashboardQualifier(
        api_base_url="http://example.invalid",
        artifact_directory=Path("unused"),
        poll_interval_s=1,
        model_ready_timeout_s=1,
    )
    fixture = VisionFixture(png=b"", code="AB12CD", color="green", shape="circle")
    page = _StubPersistencePage(attachment_name="qualification.png")
    page.assistant.text = "AB12 CD, green, circle"

    plain, _ = qualifier._verify_conversation_persistence(  # pyright: ignore[reportPrivateUsage]
        cast(Page, page),
        expected_user_text="green circle",
        expected_assistant_text=fixture.code,
        attachment_name="qualification.png",
    )
    assert plain is False

    conversation, attachment = qualifier._verify_conversation_persistence(  # pyright: ignore[reportPrivateUsage]
        cast(Page, page),
        expected_user_text="green circle",
        expected_assistant_text=fixture.code,
        attachment_name="qualification.png",
        assistant_matcher=lambda text: fixture.response_match_details(text)[0],
    )
    assert conversation is True
    assert attachment is True

    page.assistant.text = "AB13 CD, green, circle"
    wrong, _ = qualifier._verify_conversation_persistence(  # pyright: ignore[reportPrivateUsage]
        cast(Page, page),
        expected_user_text="green circle",
        expected_assistant_text=fixture.code,
        attachment_name="qualification.png",
        assistant_matcher=lambda text: fixture.response_match_details(text)[0],
    )
    assert wrong is False


class _StubStreamingAssistant:
    """Assistant locator whose text grows while generation is active."""

    def __init__(self, page: "_StubStreamingPage") -> None:
        self.page = page

    def count(self) -> int:
        return 1

    def filter(self, *, visible: bool) -> "_StubStreamingAssistant":
        assert visible is True
        return self

    def nth(self, index: int) -> "_StubStreamingAssistant":
        assert index == 0
        return self

    def inner_text(self) -> str:
        if self.page.polls < 2:
            return "UJUEUC"
        return "UJUEUC cyan circle"


class _StubStreamingCancel:
    """Cancel control that disappears only after the final stream update."""

    def __init__(self, page: "_StubStreamingPage") -> None:
        self.page = page

    def count(self) -> int:
        return 1 if self.page.polls < 2 else 0


class _StubStreamingPage:
    """Dashboard page exposing a partial answer before generation completes."""

    def __init__(self) -> None:
        self.polls = 0
        self.assistant = _StubStreamingAssistant(self)
        self.cancel = _StubStreamingCancel(self)

    def get_by_label(self, label: str, *, exact: bool) -> _StubStreamingAssistant:
        assert (label, exact) == ("Assistant message", True)
        return self.assistant

    def get_by_role(self, role: str, *, name: str, exact: bool) -> _StubStreamingCancel:
        assert (role, name, exact) == ("button", "Cancel generation", True)
        return self.cancel

    def wait_for_timeout(self, milliseconds: float) -> None:
        assert milliseconds == 500
        self.polls += 1


class _StubHiddenHistoryAssistant:
    """Assistant locator with a current reply plus hidden conversation history."""

    def __init__(self, *, current_only: bool = False) -> None:
        self.current_only = current_only

    def filter(self, *, visible: bool) -> "_StubHiddenHistoryAssistant":
        assert visible is True
        return _StubHiddenHistoryAssistant(current_only=True)

    def count(self) -> int:
        return 1 if self.current_only else 2

    def nth(self, index: int) -> "_StubHiddenHistoryAssistantMessage":
        if self.current_only:
            assert index == 0
            return _StubHiddenHistoryAssistantMessage("PVNA7M amber circle")
        assert index in (0, 1)
        return _StubHiddenHistoryAssistantMessage(
            "PVNA7M amber circle" if index == 0 else "old unrelated reply"
        )


class _StubHiddenHistoryAssistantMessage:
    """One assistant message from the visible or hidden conversation."""

    def __init__(self, text: str) -> None:
        self.text = text

    def inner_text(self) -> str:
        return self.text


class _StubHiddenHistoryPage:
    """Page that keeps a prior conversation mounted but hidden."""

    def __init__(self) -> None:
        self.assistant = _StubHiddenHistoryAssistant()
        self.cancel = _StubAbsentCancel()

    def get_by_label(self, label: str, *, exact: bool) -> _StubHiddenHistoryAssistant:
        assert (label, exact) == ("Assistant message", True)
        return self.assistant

    def get_by_role(self, role: str, *, name: str, exact: bool) -> "_StubAbsentCancel":
        assert (role, name, exact) == ("button", "Cancel generation", True)
        return self.cancel

    def wait_for_timeout(self, milliseconds: float) -> None:
        assert milliseconds == 500


class _StubAbsentCancel:
    """Cancel control after the current response has completed."""

    def count(self) -> int:
        return 0


class _StubAssistantResponseContent:
    """Nested assistant response locator without dashboard chrome."""

    def __init__(self, text: str) -> None:
        self.text = text

    def filter(self, *, visible: bool) -> "_StubAssistantResponseContent":
        assert visible is True
        return self

    def count(self) -> int:
        return 1

    @property
    def last(self) -> "_StubAssistantResponseContent":
        return self

    def inner_text(self) -> str:
        return self.text


class _StubAssistantCardWithChrome:
    """Visible assistant card whose outer text includes controls and metrics."""

    def __init__(self) -> None:
        self.response = _StubAssistantResponseContent("GEM86Z orange circle")

    def filter(self, *, visible: bool) -> "_StubAssistantCardWithChrome":
        assert visible is True
        return self

    def count(self) -> int:
        return 1

    def nth(self, index: int) -> "_StubAssistantCardWithChrome":
        assert index == 0
        return self

    def locator(self, selector: str) -> _StubAssistantResponseContent:
        assert "assistant-response-content" in selector
        return self.response

    def inner_text(self) -> str:
        return "Skulk\nTTFT 2324ms\nGEM86Z orange circle\nCopy\nRegenerate\nDelete"


class _StubAssistantChromePage:
    """Dashboard page exposing the modern response-content test hook."""

    def __init__(self) -> None:
        self.assistant = _StubAssistantCardWithChrome()
        self.cancel = _StubAbsentCancel()

    def get_by_label(self, label: str, *, exact: bool) -> _StubAssistantCardWithChrome:
        assert (label, exact) == ("Assistant message", True)
        return self.assistant

    def get_by_role(self, role: str, *, name: str, exact: bool) -> _StubAbsentCancel:
        assert (role, name, exact) == ("button", "Cancel generation", True)
        return self.cancel

    def wait_for_timeout(self, milliseconds: float) -> None:
        assert milliseconds == 500


def test_assistant_wait_requires_stream_completion() -> None:
    """Seeing the hidden code must not capture a partial vision response."""

    qualifier = DashboardQualifier(
        api_base_url="http://example.invalid",
        artifact_directory=Path("unused"),
        poll_interval_s=1,
        model_ready_timeout_s=1,
    )
    page = _StubStreamingPage()

    response = qualifier._wait_for_assistant(  # pyright: ignore[reportPrivateUsage]
        cast(Page, page),
        expected="UJUEUC",
    )

    # Generation ends at the third read; the fourth confirms the text settled.
    assert page.polls == 3
    assert response == "UJUEUC cyan circle"


class _StubLateFinalChunkAssistant:
    """Assistant card whose final tokens render just after generation ends."""

    def __init__(self, page: "_StubLateFinalChunkPage") -> None:
        self.page = page

    def filter(self, *, visible: bool) -> "_StubLateFinalChunkAssistant":
        assert visible is True
        return self

    def count(self) -> int:
        return 1

    def nth(self, index: int) -> "_StubLateFinalChunkAssistant":
        assert index == 0
        return self

    def inner_text(self) -> str:
        if self.page.polls < 2:
            return "Welcome to Copper Harbor, room"
        return "Welcome to Copper Harbor, room 4824."


class _StubLateFinalChunkCancel:
    """Cancel control that disappears one poll before the final tokens render."""

    def __init__(self, page: "_StubLateFinalChunkPage") -> None:
        self.page = page

    def count(self) -> int:
        return 1 if self.page.polls < 1 else 0


class _StubLateFinalChunkPage:
    """Dashboard page where generation ends before its last chunk is drawn."""

    def __init__(self) -> None:
        self.polls = 0
        self.assistant = _StubLateFinalChunkAssistant(self)
        self.cancel = _StubLateFinalChunkCancel(self)

    def get_by_label(self, label: str, *, exact: bool) -> _StubLateFinalChunkAssistant:
        assert (label, exact) == ("Assistant message", True)
        return self.assistant

    def get_by_role(
        self, role: str, *, name: str, exact: bool
    ) -> _StubLateFinalChunkCancel:
        assert (role, name, exact) == ("button", "Cancel generation", True)
        return self.cancel

    def wait_for_timeout(self, milliseconds: float) -> None:
        assert milliseconds == 500
        self.polls += 1


def test_assistant_wait_waits_for_the_final_chunk_after_generation_ends() -> None:
    """A reply read as generation ends must not lose its last tokens.

    The release gate's dashboard retry check failed this way: the control was
    gone, the reply had not drawn its last token, and the check judged
    "... room" against a phrase ending in the room number.
    """

    qualifier = DashboardQualifier(
        api_base_url="http://example.invalid",
        artifact_directory=Path("unused"),
        poll_interval_s=1,
        model_ready_timeout_s=1,
    )
    page = _StubLateFinalChunkPage()

    response = qualifier._wait_for_assistant(  # pyright: ignore[reportPrivateUsage]
        cast(Page, page),
        expected="4824",
    )

    assert response == "Welcome to Copper Harbor, room 4824."


class _StubEmptyReplyAssistant:
    """Assistant card that never receives any visible text."""

    def filter(self, *, visible: bool) -> "_StubEmptyReplyAssistant":
        assert visible is True
        return self

    def count(self) -> int:
        return 1

    def nth(self, index: int) -> "_StubEmptyReplyAssistant":
        assert index == 0
        return self

    def inner_text(self) -> str:
        return ""


class _StubEmptyReplyCancel:
    """Cancel control shown for the first ``visible_polls`` polls only."""

    def __init__(self, page: "_StubEmptyReplyPage", visible_polls: int) -> None:
        self.page = page
        self.visible_polls = visible_polls

    def count(self) -> int:
        return 1 if self.page.polls < self.visible_polls else 0


class _StubEmptyReplyPage:
    """Dashboard page whose generation completes with an empty reply."""

    def __init__(self, *, cancel_visible_polls: int) -> None:
        self.polls = 0
        self.assistant = _StubEmptyReplyAssistant()
        self.cancel = _StubEmptyReplyCancel(self, cancel_visible_polls)

    def get_by_label(self, label: str, *, exact: bool) -> _StubEmptyReplyAssistant:
        assert (label, exact) == ("Assistant message", True)
        return self.assistant

    def get_by_role(self, role: str, *, name: str, exact: bool) -> _StubEmptyReplyCancel:
        assert (role, name, exact) == ("button", "Cancel generation", True)
        return self.cancel

    def wait_for_timeout(self, milliseconds: float) -> None:
        assert milliseconds == 500
        self.polls += 1


@pytest.mark.parametrize(
    ("cancel_visible_polls", "expected_polls"),
    [(1, 2), (0, 19)],
    ids=["generation-seen", "generation-never-seen"],
)
def test_assistant_wait_returns_a_completed_empty_reply_promptly(
    cancel_visible_polls: int, expected_polls: int
) -> None:
    """An empty reply is a qualification failure to report, not a 30-minute wait."""

    qualifier = DashboardQualifier(
        api_base_url="http://example.invalid",
        artifact_directory=Path("unused"),
        poll_interval_s=1,
        model_ready_timeout_s=1,
    )
    page = _StubEmptyReplyPage(cancel_visible_polls=cancel_visible_polls)

    response = qualifier._wait_for_assistant(  # pyright: ignore[reportPrivateUsage]
        cast(Page, page),
        expected="anything",
    )

    assert response == ""
    assert page.polls == expected_polls


def test_assistant_wait_ignores_hidden_conversation_history() -> None:
    """The active reply must win over mounted cards from hidden threads."""

    qualifier = DashboardQualifier(
        api_base_url="http://example.invalid",
        artifact_directory=Path("unused"),
        poll_interval_s=1,
        model_ready_timeout_s=1,
    )
    page = _StubHiddenHistoryPage()

    response = qualifier._wait_for_assistant(  # pyright: ignore[reportPrivateUsage]
        cast(Page, page),
        expected="PVNA7M",
    )

    assert response == "PVNA7M amber circle"


def test_assistant_wait_reads_response_content_without_dashboard_chrome() -> None:
    """Dashboard qualification should judge only model output text."""

    qualifier = DashboardQualifier(
        api_base_url="http://example.invalid",
        artifact_directory=Path("unused"),
        poll_interval_s=1,
        model_ready_timeout_s=1,
    )
    page = _StubAssistantChromePage()

    response = qualifier._wait_for_assistant(  # pyright: ignore[reportPrivateUsage]
        cast(Page, page),
        expected="GEM86Z",
    )

    assert response == "GEM86Z orange circle"


def test_vision_turn_starts_its_own_conversation() -> None:
    """Each capability check must be judged on its own answer.

    Stacking the vision turn onto the text turn's thread left the earlier
    instruction ("repeat this phrase back exactly and say nothing else")
    standing, and a 4B model obeyed it: shown the image fixture, it answered
    with the previous turn's echo phrase. The leg failed reporting a vision
    defect on a run whose image bytes had provably arrived intact. Resetting
    through the control a user would click keeps the check honest, and
    re-selecting the model covers a new conversation coming up unselected.
    """

    qualifier = DashboardQualifier(
        api_base_url="http://example.invalid",
        artifact_directory=Path("unused"),
        poll_interval_s=1,
        model_ready_timeout_s=1,
    )

    page = _StubConversationPage(stale_replies=2, clears=True)
    message = qualifier._start_new_conversation(  # pyright: ignore[reportPrivateUsage]
        cast(Page, page), model_id="org/vision-model"
    )

    assert page.new_button.clicks == 1
    assert page.model_selector.selected == ["org/vision-model"]
    assert cast(object, message) is page.message_box
    assert page.message_box.waited_states == ["visible"]


def test_a_conversation_that_never_clears_fails_loudly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reset that silently kept the old thread would measure the wrong thing.

    Without this the vision turn would run against the text turn's context
    again and the failure would once more be reported as a vision defect.
    """

    ticks = iter(range(0, 600, 10))
    monkeypatch.setattr(
        dashboard_qualification_module.time, "monotonic", lambda: float(next(ticks))
    )

    page = _StubConversationPage(stale_replies=1, clears=False)
    qualifier = DashboardQualifier(
        api_base_url="http://example.invalid",
        artifact_directory=Path("unused"),
        poll_interval_s=1,
        model_ready_timeout_s=1,
    )

    with pytest.raises(RuntimeError, match="prior assistant messages"):
        qualifier._start_new_conversation(  # pyright: ignore[reportPrivateUsage]
            cast(Page, page), model_id="org/vision-model"
        )


def test_browser_vision_expectation_is_per_model_not_per_target() -> None:
    """A text model must be checked for the absence of a vision path.

    The dashboard enables its attachment control from the selected model's own
    image-input support, so a text model offers no image path even on a target
    whose platform can serve vision. Treating the target's positive contract as
    the per-model expectation demanded a vision fixture for a text model and
    failed the whole leg on a model that had already found, downloaded,
    launched, and chatted successfully.
    """

    vision_models = ["org/vision-model"]

    assert (
        _browser_vision_expectation(
            "org/vision-model",
            vision_models=vision_models,
            card_image_input=True,
        )
        == "positive"
    )
    assert (
        _browser_vision_expectation(
            "org/text-model",
            vision_models=vision_models,
            card_image_input=False,
        )
        == "unavailable"
    )
    # A model the catalog did not report on falls back to the inventory.
    assert (
        _browser_vision_expectation(
            "org/text-model", vision_models=[], card_image_input=None
        )
        == "unavailable"
    )


def test_vision_classification_disagreement_is_named_not_asserted_around() -> None:
    """A card that disagrees with the inventory must fail by saying so.

    The shipped card is the authority for what a model can accept, and the
    inventory list is the operator's statement of intent. When they disagreed,
    deriving the expectation from the list alone made the journey assert
    something untrue about the interface and fail on the assertion, pointing
    diagnosis at the dashboard instead of at the misclassification. This is a
    real case: a small model whose shipped card declares native multimodal
    support was listed as a text model, and the leg failed claiming the
    dashboard offered a false vision path when the card says it is a vision
    model.
    """

    with pytest.raises(RuntimeError, match="vision classification disagrees"):
        _browser_vision_expectation(
            "org/actually-a-vision-model",
            vision_models=[],
            card_image_input=True,
        )
    with pytest.raises(RuntimeError, match="vision classification disagrees"):
        _browser_vision_expectation(
            "org/actually-a-text-model",
            vision_models=["org/actually-a-text-model"],
            card_image_input=False,
        )


def test_failed_browser_journey_reports_the_progress_it_actually_made() -> None:
    """A journey that broke at the last step must not report zero progress.

    The failure path used to return an untouched outcome, so a journey that
    found, downloaded, launched, and chatted successfully and then failed on a
    later assertion was reported as if the very first click had failed. That
    sent diagnosis to the wrong end of the journey entirely.
    """

    progress = _JourneyProgress(model_id="org/model")
    progress.first_run_consent_prompted = True
    progress.found = True
    progress.download_started = True
    progress.launched = True
    progress.selected = True
    progress.text_chat_passed = True

    outcome = progress.outcome(passed=False, message="something later broke")

    assert outcome.model_id == "org/model"
    assert outcome.found is True
    assert outcome.download_started is True
    assert outcome.launched is True
    assert outcome.selected is True
    assert outcome.text_chat_passed is True
    assert outcome.first_run_consent_prompted is True
    assert outcome.passed is False
    assert outcome.message == "something later broke"


def test_untouched_browser_journey_reports_no_progress() -> None:
    """A journey that failed before its first step still reports nothing done."""

    outcome = _JourneyProgress(model_id="org/model").outcome(
        passed=False, message="first click failed"
    )

    assert outcome.found is False
    assert outcome.download_started is False
    assert outcome.launched is False
    assert outcome.selected is False
    assert outcome.text_chat_passed is False
    assert outcome.vision is None
    assert outcome.false_vision_path_offered is None
    assert outcome.passed is False


def test_echo_phrase_does_not_look_like_a_credential() -> None:
    """The echo phrase must not read as a secret to a safety-tuned model.

    A hex nonce (``FRESH-3D8C32F7``) was refused outright by a 1B instruct
    model, which failed a qualification leg on an install that was working
    perfectly. The phrase is ordinary language for that reason, so this
    asserts the property rather than the exact wording.
    """

    for _ in range(50):
        phrase = echo_phrase()
        words = phrase.split(" ")
        assert len(words) == 3
        assert words[0].isalpha() and words[1].isalpha()
        assert words[0] != words[1]
        assert words[2].isdigit() and len(words[2]) == 4
        # No hex-nonce run, and none of the words that cue "secret".
        assert not re.search(r"[0-9a-f]{8}", phrase, re.IGNORECASE)
        assert "-" not in phrase
        assert not re.search(r"token|key|secret|code", phrase, re.IGNORECASE)

    prompt = echo_prompt("amber harbor 1234")
    assert "hotel guest" in prompt
    assert "hotel is named Amber Harbor" in prompt
    assert "room number is 1234" in prompt
    assert prompt.endswith("Mention both Amber Harbor and room 1234 in your sentence.")
    assert "token" not in prompt.lower()
    assert "exactly" not in prompt.lower()
    assert "say nothing else" not in prompt.lower()
    assert "complete text" not in prompt.lower()


def test_echo_phrase_is_unpredictable() -> None:
    """A stale or replayed response must not be able to satisfy the check."""

    assert len({echo_phrase() for _ in range(200)}) > 150


def test_dashboard_transcript_match_tolerates_punctuation_not_wrong_words() -> None:
    assert _transcript_matches(
        "Hello world from the Skulk dashboard.",
        "hello, world from the skulk dashboard",
    )
    assert _transcript_matches(
        "Hello world from the Skulk dashboard.",
        "Hello world from Skulk dashboard.",
    )
    assert not _transcript_matches(
        "Hello world from the Skulk dashboard.",
        "The weather is warm at the hotel.",
    )
    assert not _transcript_matches(
        "release audio bravo hotel seven cedar",
        "release audio bravo hotel seven cedar release audio bravo hotel seven cedar",
    )



def test_dashboard_transcript_match_ignores_the_looped_fixture_restarting() -> None:
    """The fake microphone loops its fixture; its restart is not a misheard word.

    Gate run 12 failed on exactly this transcript: one misheard word in six,
    plus the opening word of the fixture's second pass.
    """

    reference = "release audio bravo hotel seven cedar"
    assert _transcript_matches(reference, "Release Audio Bravo Hotel 7 Seater. Release")
    assert _transcript_matches(reference, "release audio bravo hotel seven cedar release audio")
    # A longer tail is no longer a brief overrun, and only the loop's opening
    # words, without the phrase, is not a transcription of it.
    assert not _transcript_matches(
        reference, "release audio bravo hotel seven cedar release audio bravo hotel"
    )
    assert not _transcript_matches(reference, "release audio")

def test_dashboard_transcript_match_reads_digits_as_their_number_words() -> None:
    """A recognizer writing "7" for "seven" has not misheard the word."""

    assert _transcript_matches(
        "release audio bravo hotel seven cedar",
        "Release audio Bravo Hotel 7 Cedar",
    )
    # One misheard word in six stays within the quarter word-error bound.
    assert _transcript_matches(
        "release audio bravo hotel seven cedar",
        "Release Audio Bravo Hotel 7 Seater",
    )
    # Two real errors in six do not, whatever the number formatting.
    assert not _transcript_matches(
        "release audio bravo hotel seven cedar",
        "release audio bravo hotel 8 seater",
    )


def test_dashboard_stt_fixture_is_non_silent_and_stops_before_looping() -> None:
    fixture = (
        Path(dashboard_qualification_module.__file__).parent
        / "fixtures"
        / "dashboard-stt-release.wav"
    )

    duration_s, rms = _pcm_wav_duration_and_rms(fixture.read_bytes())

    assert duration_s == pytest.approx(2.793, abs=0.001)
    assert rms > 100
    assert 2_500 <= _fake_microphone_recording_ms(fixture) < 2_793


def test_dashboard_cleanup_closes_browser_when_artifact_capture_fails(
    tmp_path: Path,
) -> None:
    calls: list[str] = []

    class FakePage:
        def screenshot(self, **_kwargs: object) -> None:
            calls.append("screenshot")
            raise RuntimeError("page already closed")

    class FakeTracing:
        def stop(self, **_kwargs: object) -> None:
            calls.append("trace")

    class FakeContext:
        tracing = FakeTracing()

    class FakeBrowser:
        def close(self) -> None:
            calls.append("browser")

    error = _capture_and_close_browser(
        cast(Page, FakePage()),
        cast(BrowserContext, FakeContext()),
        cast(Browser, FakeBrowser()),
        screenshot_path=tmp_path / "final.png",
        trace_path=tmp_path / "trace.zip",
    )

    assert isinstance(error, RuntimeError)
    assert calls == ["screenshot", "trace", "browser"]


def test_echo_match_accepts_a_recapitalized_reply() -> None:
    """A model that capitalizes its reply has still proven the chat path works.

    The browser waiter already returns on a case-insensitive match, so a
    case-sensitive assertion afterwards would reject a response the wait had
    declared good.
    """

    assert echo_matched("amber harbor 4821", "Amber Harbor 4821")
    assert echo_matched("amber harbor 4821", "Sure! amber harbor 4821")
    assert echo_matched(
        "amber harbor 4821",
        "The harbor looked amber when flight 4821 arrived.",
    )
    assert not echo_matched("amber harbor 4821", "amber harbor 4822")
    assert not echo_matched("amber harbor 4821", "amber harbor 14821")


def test_failed_text_chat_reports_what_the_model_actually_said() -> None:
    """A refused prompt must be distinguishable from a broken chat path.

    Both produce ``text_chat_passed: false``. Only the response text says
    which one happened, and reading it out of a screenshot is not diagnosis.
    """

    progress = _JourneyProgress(model_id="org/model")
    progress.text_chat_response = "I can't assist with that request."

    message = progress.failure_message()

    assert message is not None
    assert "I can't assist with that request." in message
    assert progress.outcome(passed=False, message=message).message == message


def test_passing_text_chat_carries_no_failure_message() -> None:
    """A journey that met its assertions reports no explanation."""

    assert _JourneyProgress(model_id="org/model").failure_message() is None


def test_failed_vision_reports_what_the_model_actually_said() -> None:
    """A vision miss must be distinguishable from a broken image path.

    The image digest already proves the bytes arrived, so what remains
    unexplained is the answer itself. Reading it out of a screenshot is not
    diagnosis: shown the fixture, a model once replied with the previous
    turn's echo phrase, and only the response text revealed that the two
    checks were sharing a conversation.
    """

    progress = _JourneyProgress(model_id="org/model")
    progress.vision_response = "quartz cobalt 2911 square"

    message = progress.failure_message()

    assert message is not None
    assert "quartz cobalt 2911 square" in message
    assert "vision response" in message


def test_both_chat_and_vision_failures_are_reported_together() -> None:
    """One failing check must not hide the other."""

    progress = _JourneyProgress(model_id="org/model")
    progress.text_chat_response = "I can't assist with that."
    progress.vision_response = "a blue triangle"

    message = progress.failure_message()

    assert message is not None
    assert "I can't assist with that." in message
    assert "a blue triangle" in message


def test_fleet_check_failure_is_recorded_and_the_run_continues(
    tmp_path: Path,
) -> None:
    """A failed model check fails its stage and the leg, but later stages run."""

    report = _report_with([])
    journal = fresh_install_module._LifecycleJournal(  # pyright: ignore[reportPrivateUsage]
        report,
        ReportWriter(tmp_path / "runs"),
    )
    continue_after = fresh_install_module._continue_after_check_failure  # pyright: ignore[reportPrivateUsage]
    deferred = fresh_install_module._DeferredCheckError  # pyright: ignore[reportPrivateUsage]

    with continue_after(report, journal, _healthy_fleet), journal.stage("dashboard fleet journey: a"):
        raise deferred("dashboard journey failed for a")
    with continue_after(report, journal, _healthy_fleet), journal.stage("direct fleet API parity: a"):
        pass

    assert [stage.status for stage in report.lifecycle] == ["failed", "passed"]
    assert report.lifecycle[0].message == "dashboard journey failed for a"
    blocking = fresh_install_module._blocking_issues(report)  # pyright: ignore[reportPrivateUsage]
    assert [issue.message for issue in blocking] == [
        "fresh-install fleet check failed: dashboard journey failed for a"
    ]


def test_infrastructure_failure_still_ends_the_run(tmp_path: Path) -> None:
    """Only check failures are deferred; anything else still propagates."""

    report = _report_with([])
    journal = fresh_install_module._LifecycleJournal(  # pyright: ignore[reportPrivateUsage]
        report,
        ReportWriter(tmp_path / "runs"),
    )
    continue_after = fresh_install_module._continue_after_check_failure  # pyright: ignore[reportPrivateUsage]

    with (
        pytest.raises(RuntimeError, match="member 3 stopped"),
        continue_after(report, journal, _healthy_fleet),
        journal.stage("dashboard fleet journey: a"),
    ):
        raise RuntimeError("member 3 stopped")

    assert [stage.status for stage in report.lifecycle] == ["failed"]
    assert fresh_install_module._blocking_issues(report) == []  # pyright: ignore[reportPrivateUsage]


def _healthy_fleet() -> None:
    """Runtime check for a fleet and lease that are still healthy."""


def test_lost_lease_during_a_failed_check_still_ends_the_run(
    tmp_path: Path,
) -> None:
    """A check that failed because the lease went away must not be deferred."""

    report = _report_with([])
    journal = fresh_install_module._LifecycleJournal(  # pyright: ignore[reportPrivateUsage]
        report,
        ReportWriter(tmp_path / "runs"),
    )
    continue_after = fresh_install_module._continue_after_check_failure  # pyright: ignore[reportPrivateUsage]
    deferred = fresh_install_module._DeferredCheckError  # pyright: ignore[reportPrivateUsage]

    def _lease_lost() -> None:
        raise RuntimeError("fleet lease lost")

    with (
        pytest.raises(RuntimeError, match="fleet lease lost"),
        continue_after(report, journal, _lease_lost),
        journal.stage("dashboard fleet journey: a"),
    ):
        raise deferred("dashboard journey failed for a")

    assert [stage.status for stage in report.lifecycle] == ["failed"]
    assert fresh_install_module._blocking_issues(report) == []  # pyright: ignore[reportPrivateUsage]


def test_unlaunched_model_skips_its_engine_and_api_checks_and_the_run_continues(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A journey that never launched its model must not end the fleet run."""

    apple = _whole_fleet_target("apple")
    amd = FreshInstallTarget.model_validate(
        {
            **_whole_fleet_target("amd").model_dump(),
            "expected_backends": ["llama_server", "llama_server-vulkan"],
            "served_engine_contract": ServedEngineContract(
                backend="llama_server-vulkan"
            ).model_dump(),
        }
    )
    unlaunched_model = "unsloth/Llama-3.2-1B-Instruct-GGUF"
    artifact_directory = tmp_path / "artifacts"
    artifact_directory.mkdir()
    report = FreshInstallQualificationReport(
        qualification_id="continue",
        profile="candidate",
        platform="mixed",
        hardware_class="mixed",
        started_at=datetime.now(UTC),
        install=InstallProvenance(
            mode="fresh_install",
            environment="fresh_install",
            expected_commit="c" * 40,
        ),
    )
    journal = fresh_install_module._LifecycleJournal(  # pyright: ignore[reportPrivateUsage]
        report,
        ReportWriter(tmp_path / "runs"),
    )

    class Client:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def __enter__(self) -> "Client":
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def resolved_thinking_toggle_by_model(self) -> dict[str, bool]:
            return {}

        def resolved_image_input_by_model(self) -> dict[str, bool]:
            return {"mlx-community/Qwen3.5-2B-4bit": True}

        def find_placements_for_model(self, _model_id: str) -> list[PlacementResult]:
            return []

    class RuntimeMonitor:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def __enter__(self) -> "RuntimeMonitor":
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def raise_if_failed(self) -> None:
            pass

    class Dashboard:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def qualify(
            self, *, model_id: str, vision_contract: str, fixture: object
        ) -> DashboardJourneyOutcome:
            del vision_contract, fixture
            if model_id == unlaunched_model:
                return DashboardJourneyOutcome(
                    model_id=model_id,
                    found=True,
                    launched=False,
                    passed=False,
                    message=f"Launch timed out for {model_id}",
                )
            return DashboardJourneyOutcome(model_id=model_id, passed=True)

        def qualify_experience(
            self, *, model_id: str, expected_node_count: int
        ) -> DashboardExperienceEvidence:
            return DashboardExperienceEvidence(
                model_id=model_id,
                settings_opened=True,
                settings_saved=True,
                topology_expected_nodes=expected_node_count,
                topology_visible_nodes=expected_node_count,
                request_failure_visible=True,
                request_retry_passed=True,
                webkit_loaded=True,
                webkit_text_chat_passed=True,
                passed=True,
            )

    class Heartbeat:
        def raise_if_failed(self) -> None:
            pass

    def _no_engine_probe(**_kwargs: object) -> None:
        raise AssertionError("the unlaunched model's engine must not be probed")

    text_calls: list[str] = []

    def _direct_text(*_args: object, **kwargs: object) -> SimpleNamespace:
        text_calls.append(str(kwargs["model_id"]))
        return SimpleNamespace(passed=True, response="ok")

    monkeypatch.setattr(fresh_install_module, "SkulkClient", Client)
    monkeypatch.setattr(fresh_install_module, "_FreshRuntimeMonitor", RuntimeMonitor)
    monkeypatch.setattr(fresh_install_module, "DashboardQualifier", Dashboard)
    monkeypatch.setattr(
        fresh_install_module, "_qualify_served_engine_fleet", _no_engine_probe
    )
    monkeypatch.setattr(
        fresh_install_module,
        "assert_fresh_cluster",
        lambda *_args, **_kwargs: frozenset({"node-a", "node-b"}),
    )
    monkeypatch.setattr(fresh_install_module, "qualify_direct_text", _direct_text)
    monkeypatch.setattr(
        fresh_install_module,
        "qualify_direct_vision",
        lambda *_args, **_kwargs: VisionFixtureEvidence(
            channel="api",
            fixture_sha256="3" * 64,
            code_sha256="4" * 64,
            expected_shape="square",
            expected_color="green",
            response_matched_code=True,
            response_matched_attribute=True,
            passed=True,
        ),
    )
    monkeypatch.setattr(
        fresh_install_module, "_wait_for_no_placement", lambda *_args, **_kwargs: None
    )

    qualifier = fresh_install_module.FreshInstallQualifier(
        HarnessConfig(fresh_install=FreshInstallConfig())
    )
    members = cast(
        list[fresh_install_module._PhysicalFleetMemberRuntime],  # pyright: ignore[reportPrivateUsage]
        [SimpleNamespace(target=apple), SimpleNamespace(target=amd)],
    )
    qualifier._qualify_fleet_models(  # pyright: ignore[reportPrivateUsage]
        api_base_url="http://127.0.0.1:42000",
        members=members,
        contract_members=members,
        expected_node_ids=frozenset({"node-a", "node-b"}),
        report=report,
        journal=journal,
        artifact_directory=artifact_directory,
        heartbeat=cast(AuthoritativeLeaseHeartbeat, Heartbeat()),
    )

    assert unlaunched_model not in text_calls
    assert "mlx-community/Qwen3.5-2B-4bit" in text_calls
    stages = {stage.name: stage.status for stage in report.lifecycle}
    assert stages[f"dashboard fleet journey: {unlaunched_model}"] == "failed"
    assert f"served engine fleet contract: {unlaunched_model}" not in stages
    assert f"stop temporary fleet placement: {unlaunched_model}" in stages
    assert stages["dashboard release experience"] == "passed"
    assert [
        issue.message for issue in fresh_install_module._blocking_issues(report)  # pyright: ignore[reportPrivateUsage]
    ] == [
        "fresh-install fleet check failed: "
        f"Launch timed out for {unlaunched_model}"
    ]
