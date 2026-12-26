"""Command-line interface for the Skulk test harness."""

from __future__ import annotations

import json
import socket
import subprocess
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import httpx
import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from typer.core import TyperCommand

from skulk_test_harness import __version__, fleet_run, stability
from skulk_test_harness import submit as submit_module
from skulk_test_harness.client import SkulkClient
from skulk_test_harness.compare import compare, load_reports, select_run_dirs
from skulk_test_harness.dashboard_qualification import DashboardQualifier
from skulk_test_harness.fleet_lock import MAIN_SEGMENT, FleetLockStore
from skulk_test_harness.fresh_install import FreshInstallQualifier
from skulk_test_harness.goal_parser import parse_goal
from skulk_test_harness.machine_leases import (
    JOB_ENVIRONMENT_VARIABLE,
    CoordinationUnavailableError,
    JobMode,
    LeaseJob,
    LeaseRefusedError,
    MachineLeaseStore,
    format_time,
    new_job,
    normalize_commit,
)
from skulk_test_harness.models import (
    ComparisonRecord,
    FleetLock,
    FreshInstallProfile,
    HarnessConfig,
    PlacementPolicy,
    RunSpec,
    StabilityReport,
)
from skulk_test_harness.orchestrator import HarnessRunner
from skulk_test_harness.reporting import ReportWriter
from skulk_test_harness.specs import load_config, load_model_sets, load_test_sets
from skulk_test_harness.steward_qualification import qualify_steward
from skulk_test_harness.video_qualification import (
    BASELINE,
    VideoApiQualification,
    VideoProfile,
)

app = typer.Typer(help="Agent-controlled Skulk end-to-end test and benchmark harness.")
models_app = typer.Typer(help="Inspect model sets and live Skulk model catalog.")
tests_app = typer.Typer(help="Inspect named test sets.")
stability_app = typer.Typer(
    help="Run cluster stability suites (failover/churn/soak/refusal)."
)
fleet_app = typer.Typer(
    help="Coordinate exclusive access to a shared test fleet across agents."
)
fresh_install_app = typer.Typer(
    help="Qualify the literal fresh-install experience used for release gates."
)
video_app = typer.Typer(
    help="Check an exact LTX candidate through an isolated video API."
)
steward_app = typer.Typer(help="Qualify Skulk's resident intelligent-fabric service.")
app.add_typer(models_app, name="models")
app.add_typer(tests_app, name="tests")
app.add_typer(stability_app, name="stability")
app.add_typer(fleet_app, name="fleet")
app.add_typer(fresh_install_app, name="fresh-install")
app.add_typer(video_app, name="video")
app.add_typer(steward_app, name="steward")

console = Console()


def _version_callback(value: bool) -> None:
    """Print the installed harness version and exit (for ``--version``)."""

    if value:
        typer.echo(__version__)
        raise typer.Exit()


@app.callback()
def _main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Print the harness version and exit.",
        ),
    ] = False,
) -> None:
    """Agent-controlled Skulk end-to-end test and benchmark harness."""


# A small public model that can shard across multiple nodes, used as the default
# target for the stability suites when the operator does not pass --model.
DEFAULT_STABILITY_MODEL = "mlx-community/Qwen3.5-9B-4bit"


ConfigPath = Annotated[
    Path,
    typer.Option(
        "--config",
        "-c",
        help="Harness config YAML. Defaults to skulk-harness.yaml if present.",
    ),
]


def _load_runner(config_path: Path) -> tuple[HarnessConfig, HarnessRunner]:
    config = load_config(config_path)
    model_sets = load_model_sets(config.model_sets_path).model_sets
    test_sets = load_test_sets(config.test_sets_path).test_sets
    return config, HarnessRunner(
        config=config,
        model_sets=model_sets,
        test_sets=test_sets,
    )


def _load_fleet_store(
    cfg: HarnessConfig, *, segment: str = MAIN_SEGMENT
) -> FleetLockStore | None:
    """Build the fleet-lock store, or ``None`` when the lease is not configured.

    ``segment`` selects an independent named lease (its own lock file in the
    coordination repo), so agents working disjoint hardware pools stop
    serializing on one mutex. The main segment keeps the historical file.
    """

    if cfg.fleet_lock is None:
        return None
    try:
        return FleetLockStore(cfg.fleet_lock, segment=segment)
    except ValueError as exception:
        console.print(f"[bold red]REFUSED[/]: {exception}")
        raise typer.Exit(code=2) from exception


def _require_fleet_or_refuse(
    cfg: HarnessConfig, *, force: bool, segment: str = MAIN_SEGMENT
) -> None:
    """Refuse to touch the fleet when another agent holds the lease.

    A safety net for the execute paths: the primary mechanism is the explicit
    ``fleet acquire`` / ``fleet release`` bracket an agent wraps a whole deploy
    session in. Does nothing when the lease is unconfigured (single-operator
    use) or already held by this agent. ``force`` overrides the refusal.
    """

    store = _load_fleet_store(cfg, segment=segment)
    if store is None:
        return
    assert cfg.fleet_lock is not None
    lease = store.read()
    now = datetime.now(UTC)
    if lease.is_held(now) and lease.holder != cfg.fleet_lock.holder:
        if force:
            console.print(
                f"[yellow]--force[/]: proceeding although the fleet is held by "
                f"{lease.holder} (branch {lease.branch})"
            )
            return
        console.print(
            f"[bold red]REFUSED[/]: the shared fleet is held by {lease.holder} "
            f"(branch {lease.branch}, expires {lease.expires_at}). Wait for it to "
            "free, or pass --force to override."
        )
        raise typer.Exit(code=1)


def _eligible_fleet_node_ids(
    cfg: HarnessConfig, state: dict[str, object]
) -> set[str] | None:
    """Resolve and validate the configured friendly-name eligibility allowlist."""

    if not cfg.eligible_fleet_nodes:
        return None

    identities = _dict_field(state, "nodeIdentities")
    if not identities:
        raise ValueError(
            "eligible_fleet_nodes is configured, but /state has no nodeIdentities"
        )

    ids_by_friendly_name: dict[str, list[str]] = {}
    for node_id, raw_identity in identities.items():
        if not isinstance(raw_identity, dict):
            continue
        friendly_name = raw_identity.get("friendlyName")
        if isinstance(friendly_name, str):
            ids_by_friendly_name.setdefault(friendly_name, []).append(node_id)

    requested = set(cfg.eligible_fleet_nodes)
    missing = requested - ids_by_friendly_name.keys()
    if missing:
        raise ValueError(
            "configured-fleet eligibility violation: required node(s) are absent: "
            f"{sorted(missing)}"
        )

    ambiguous = sorted(
        name for name in requested if len(ids_by_friendly_name[name]) != 1
    )
    if ambiguous:
        raise ValueError(
            "configured-fleet eligibility violation: friendly name(s) are "
            f"ambiguous: {ambiguous}"
        )

    return {ids_by_friendly_name[name][0] for name in requested}


def _placement_scope_from_state(
    cfg: HarnessConfig, state: dict[str, object]
) -> tuple[list[str], list[str]]:
    """Return resolved eligible IDs and currently incidental IDs."""

    eligible = _eligible_fleet_node_ids(cfg, state)
    if eligible is None:
        return [], []
    identities = _dict_field(state, "nodeIdentities")
    return sorted(eligible), sorted(identities.keys() - eligible)


def _require_shipping_data_transport(
    cfg: HarnessConfig, state: dict[str, object]
) -> None:
    """Refuse an E2E run whose live fleet is not on the required DATA transport.

    The configured-fleet battery is regression coverage, but it still must not
    normalize a transport configuration different from what Skulk ships.
    ``nodeResources`` carries each node's startup-resolved transport; require a
    complete, uniform match before any placement or model-store mutation.
    Generic harness profiles leave the requirement unset.
    """
    required = cfg.required_data_transport
    if required is None:
        return
    resources = _dict_field(state, "nodeResources")
    identities = _dict_field(state, "nodeIdentities")
    if not resources:
        raise ValueError(
            f"required_data_transport={required!r}, but /state has no "
            "nodeResources transport advertisements"
        )
    if not identities:
        raise ValueError(
            f"required_data_transport={required!r}, but /state has no "
            "nodeIdentities to define the live fleet"
        )

    eligible = _eligible_fleet_node_ids(cfg, state)
    considered_node_ids = (
        eligible if eligible is not None else resources.keys() | identities.keys()
    )

    mismatches: list[str] = []
    for node_id in considered_node_ids:
        identity = identities.get(node_id)
        friendly_name = (
            identity.get("friendlyName")
            if isinstance(identity, dict)
            and isinstance(identity.get("friendlyName"), str)
            else node_id
        )
        raw_resource = resources.get(node_id)
        observed = (
            raw_resource.get("dataTransport")
            if isinstance(raw_resource, dict)
            else None
        )
        if observed != required:
            rendered = observed if isinstance(observed, str) else "missing"
            mismatches.append(f"{friendly_name}={rendered}")

    if mismatches:
        raise ValueError(
            f"E2E shipping-profile violation: required DATA transport "
            f"{required!r}, observed {', '.join(sorted(mismatches))}. Refusing "
            "to qualify a runtime path different from the one we ship."
        )


def _require_execution_preflight(
    cfg: HarnessConfig, *, force: bool, segment: str = MAIN_SEGMENT
) -> tuple[list[str], list[str]]:
    """Apply every safety and shipping-contract gate before fleet mutation.

    All execution entry points share this preflight so natural-language goals,
    named runs, and stability suites cannot certify a transport path that the
    configured profile does not ship.
    """
    _require_fleet_or_refuse(cfg, force=force, segment=segment)
    if cfg.required_data_transport is None and not cfg.eligible_fleet_nodes:
        return [], []
    with SkulkClient(
        cfg.api_base_url, request_timeout_s=cfg.request_timeout_s
    ) as client:
        try:
            state = client.get_state()
            scope = _placement_scope_from_state(cfg, state)
            _require_shipping_data_transport(cfg, state)
        except ValueError as exception:
            console.print(f"[bold red]REFUSED[/]: {exception}")
            raise typer.Exit(code=1) from exception
    return scope


def _read_configured_placement_scope(
    cfg: HarnessConfig,
) -> tuple[list[str], list[str]]:
    """Resolve a configured inventory for a non-mutating plan."""
    if not cfg.eligible_fleet_nodes:
        return [], []
    with SkulkClient(
        cfg.api_base_url, request_timeout_s=cfg.request_timeout_s
    ) as client:
        try:
            return _placement_scope_from_state(cfg, client.get_state())
        except ValueError as exception:
            console.print(f"[bold red]REFUSED[/]: {exception}")
            raise typer.Exit(code=1) from exception


def _policy_with_placement_scope(
    policy: PlacementPolicy,
    scope: tuple[list[str], list[str]],
) -> PlacementPolicy:
    """Constrain a placement policy to the resolved configured inventory."""
    eligible_node_ids, incidental_node_ids = scope
    return policy.model_copy(
        update={
            "eligible_nodes": eligible_node_ids,
            "excluded_nodes": sorted(
                set(policy.excluded_nodes).union(incidental_node_ids)
            ),
        }
    )


def _print_lease(store: FleetLockStore) -> None:
    lease = store.read()
    now = datetime.now(UTC)
    table = Table(title="Fleet lease")
    table.add_column("Field")
    table.add_column("Value")
    held = lease.is_held(now)
    table.add_row("state", "HELD" if held else "free")
    if lease.state == "held" and not held:
        table.add_row("(note)", "lock is past its TTL and is treated as free")
    for label, value in (
        ("holder", lease.holder),
        ("branch", lease.branch),
        ("host", lease.host),
        ("battery", lease.battery),
        ("acquired_at", lease.acquired_at),
        ("expires_at", lease.expires_at),
        ("heartbeat_at", lease.heartbeat_at),
        ("note", lease.note),
    ):
        if value:
            table.add_row(label, str(value))
    console.print(table)


@fresh_install_app.command("qualify")
def fresh_install_qualify(
    profile: Annotated[
        FreshInstallProfile,
        typer.Option(
            "--profile",
            help="candidate pins a commit; shipping runs the literal main installer.",
        ),
    ],
    expected_commit: Annotated[
        str | None,
        typer.Option(
            "--expected-commit",
            help="Full 40-character commit certified by every mandatory leg.",
        ),
    ] = None,
    resume_from: Annotated[
        Path | None,
        typer.Option(
            "--resume-from",
            help=(
                "Resume a narrowly supported failed cell from a restored "
                "fresh-install predecessor; the replacement still performs "
                "a normal whole-fleet fresh install."
            ),
        ),
    ] = None,
    config: ConfigPath = Path("skulk-harness.yaml"),
) -> None:
    """Run the atomic fresh physical E2E plus RunPod release gate."""

    cfg = load_config(config)
    if cfg.fresh_install is None:
        console.print("[bold red]REFUSED[/]: config has no fresh_install section")
        raise typer.Exit(code=2)
    if expected_commit is None:
        console.print(
            f"[bold red]REFUSED[/]: {profile} requires --expected-commit with "
            "the full commit that the release gate will certify"
        )
        raise typer.Exit(code=2)
    try:
        report = FreshInstallQualifier(cfg).qualify_release_matrix(
            profile=profile,
            expected_commit=expected_commit,
            resume_from=resume_from,
        )
    except ValueError as exception:
        console.print(f"[bold red]REFUSED[/]: {exception}")
        raise typer.Exit(code=2) from exception
    status = "[green]PASS[/]" if report.passed else "[bold red]FAIL[/]"
    console.print(
        f"{status} atomic release qualification report="
        f"{cfg.output_dir / report.qualification_id}"
    )
    if not report.passed:
        raise typer.Exit(code=1)


@fresh_install_app.command("diagnose")
def fresh_install_diagnose(
    profile: Annotated[
        FreshInstallProfile,
        typer.Option(
            "--profile",
            help="candidate pins a commit; shipping runs the literal main installer.",
        ),
    ],
    expected_commit: Annotated[
        str | None,
        typer.Option(
            "--expected-commit",
            help=(
                "Full 40-character promoted commit. Candidate installs it "
                "directly; shipping asserts the literal main installer resolved it."
            ),
        ),
    ] = None,
    target: Annotated[
        list[str] | None,
        typer.Option(
            "--target",
            help="Eligible inventory target to run; repeat or omit for the matrix.",
        ),
    ] = None,
    physical_fleet: Annotated[
        list[str] | None,
        typer.Option(
            "--physical-fleet",
            help=(
                "Eligible physical topology to install and qualify together; "
                "repeat or omit for every configured release fleet."
            ),
        ),
    ] = None,
    config: ConfigPath = Path("skulk-harness.yaml"),
) -> None:
    """Run selected fresh-install legs without producing a release verdict."""

    cfg = load_config(config)
    if cfg.fresh_install is None:
        console.print("[bold red]REFUSED[/]: config has no fresh_install section")
        raise typer.Exit(code=2)
    if expected_commit is None:
        console.print(
            f"[bold red]REFUSED[/]: {profile} requires --expected-commit with "
            "the full commit that the release gate will certify"
        )
        raise typer.Exit(code=2)
    if target is None and physical_fleet is None:
        console.print(
            "[bold red]REFUSED[/]: diagnostics require --target or "
            "--physical-fleet; use fresh-install qualify for the release matrix"
        )
        raise typer.Exit(code=2)
    try:
        selected = (
            []
            if target is None and physical_fleet is not None
            else cfg.fresh_install.eligible_targets(target)
        )
        selected_fleets = (
            []
            if physical_fleet is None and target is not None
            else cfg.fresh_install.eligible_physical_fleets(physical_fleet)
        )
        fleet_member_names = {
            target_name
            for _fleet_name, fleet_config in selected_fleets
            for target_name in fleet_config.member_targets
        }
        explicitly_selected_names = {name for name, _target in selected}
        duplicate = fleet_member_names & explicitly_selected_names if target else set()
        if duplicate:
            raise ValueError(
                "target(s) selected both individually and through a physical "
                f"fleet: {sorted(duplicate)}"
            )
        selected = [
            (name, target_config)
            for name, target_config in selected
            if name not in fleet_member_names
        ]
    except ValueError as exception:
        console.print(f"[bold red]REFUSED[/]: {exception}")
        raise typer.Exit(code=2) from exception
    if not selected and not selected_fleets:
        console.print(
            "[bold red]REFUSED[/]: no explicitly eligible targets or "
            "physical fleets selected"
        )
        raise typer.Exit(code=2)

    qualifier = FreshInstallQualifier(cfg)
    failed = False
    critical_recovery = False
    for fleet_name, fleet_config in selected_fleets:
        console.print(
            f"[bold]Diagnostic fresh install[/] {profile}: "
            f"mixed/{fleet_config.hardware_class}"
        )
        report = qualifier.qualify_physical_fleet(
            fleet_name=fleet_name,
            fleet=fleet_config,
            profile=profile,
            expected_commit=expected_commit,
        )
        status = (
            "[green]DIAGNOSTIC PASS[/]"
            if report.passed
            else "[bold red]DIAGNOSTIC FAIL[/]"
        )
        console.print(
            f"{status} {report.platform}/{report.hardware_class} "
            f"report={qualifier.writer.run_dir(report.qualification_id)}"
        )
        failed = failed or not report.passed
        if report.critical_recovery_required:
            critical_recovery = True
            console.print(
                "[bold red]CRITICAL[/]: recovery is incomplete; the lease remains "
                "held and no further target will be tested."
            )
            break
        if not report.passed:
            console.print(
                "[bold red]STOPPED[/]: the physical fleet failed qualification; "
                "later provider legs were not started."
            )
            break
    if critical_recovery:
        if failed:
            raise typer.Exit(code=1)
        return
    if failed:
        raise typer.Exit(code=1)
    for target_name, target_config in selected:
        console.print(
            f"[bold]Diagnostic fresh install[/] {profile}: "
            f"{target_config.platform}/{target_config.hardware_class}"
        )
        report = qualifier.qualify_target(
            target_name=target_name,
            target=target_config,
            profile=profile,
            expected_commit=expected_commit,
        )
        status = (
            "[green]DIAGNOSTIC PASS[/]"
            if report.passed
            else "[bold red]DIAGNOSTIC FAIL[/]"
        )
        console.print(
            f"{status} {report.platform}/{report.hardware_class} "
            f"report={qualifier.writer.run_dir(report.qualification_id)}"
        )
        failed = failed or not report.passed
        if report.critical_recovery_required:
            console.print(
                "[bold red]CRITICAL[/]: recovery is incomplete; the lease remains "
                "held and no further target will be tested."
            )
            break
    if failed:
        raise typer.Exit(code=1)


@fleet_app.command("status")
def fleet_status(
    config: ConfigPath = Path("skulk-harness.yaml"),
    segment: Annotated[
        str | None,
        typer.Option(
            "--segment",
            help=(
                "Show only this named segment lease. By default every machine is "
                "shown when machine leases are configured, else the main pool."
            ),
        ),
    ] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print machine-readable JSON.")
    ] = False,
) -> None:
    """Show who holds the machines, what is installed, and who is waiting."""

    cfg = load_config(config)
    if segment is None and cfg.fleet_lock and cfg.fleet_lock.machine_leases:
        with _report_lease_problems():
            _print_machine_leases(cfg.fleet_lock, as_json=as_json)
        return
    store = _load_fleet_store(cfg, segment=segment or MAIN_SEGMENT)
    if as_json:
        typer.echo("null" if store is None else store.read().to_json().strip())
        return
    if store is None:
        console.print(
            "fleet lock is not configured (no `fleet_lock` in the harness "
            "config); shared-fleet coordination is disabled."
        )
        return
    _print_lease(store)


@fleet_app.command("acquire")
def fleet_acquire(
    branch: Annotated[
        str, typer.Option("--branch", help="Branch being deployed to the fleet.")
    ],
    config: ConfigPath = Path("skulk-harness.yaml"),
    host: Annotated[
        str | None,
        typer.Option("--host", help="Driving host (defaults to this machine)."),
    ] = None,
    battery: Annotated[
        str | None, typer.Option("--battery", help="Battery/suite being run.")
    ] = None,
    ttl_minutes: Annotated[
        float | None,
        typer.Option("--ttl-minutes", help="Lease lifetime; config default if unset."),
    ] = None,
    note: Annotated[str | None, typer.Option("--note")] = None,
    segment: Annotated[
        str,
        typer.Option(
            "--segment",
            help=(
                "Named fleet segment to operate on (independent lease per "
                "segment); default is the shared main pool."
            ),
        ),
    ] = MAIN_SEGMENT,
) -> None:
    """Acquire the shared fleet, or refuse if another agent holds it."""

    cfg = load_config(config)
    store = _load_fleet_store(cfg, segment=segment)
    if store is None:
        console.print("fleet lock is not configured; nothing to acquire.")
        return
    with _report_lease_problems():
        outcome = store.acquire(
            branch=branch,
            host=host or socket.gethostname(),
            battery=battery,
            ttl_s=None if ttl_minutes is None else ttl_minutes * 60.0,
            note=note,
        )
    if outcome.ok:
        console.print(f"[bold green]OK[/]: {outcome.message}")
        _print_lease(store)
        return
    console.print(f"[bold red]REFUSED[/]: {outcome.message}")
    raise typer.Exit(code=1)


@fleet_app.command("extend")
def fleet_extend(
    config: ConfigPath = Path("skulk-harness.yaml"),
    ttl_minutes: Annotated[
        float | None,
        typer.Option("--ttl-minutes", help="New lifetime; config default if unset."),
    ] = None,
    segment: Annotated[
        str,
        typer.Option(
            "--segment",
            help=(
                "Named fleet segment to operate on (independent lease per "
                "segment); default is the shared main pool."
            ),
        ),
    ] = MAIN_SEGMENT,
) -> None:
    """Push the lease TTL forward (holder only). Use during a long battery."""

    cfg = load_config(config)
    store = _load_fleet_store(cfg, segment=segment)
    if store is None:
        console.print("fleet lock is not configured; nothing to extend.")
        return
    with _report_lease_problems():
        outcome = store.extend(
            ttl_s=None if ttl_minutes is None else ttl_minutes * 60.0
        )
    if outcome.ok:
        console.print(f"[bold green]OK[/]: {outcome.message}")
        _print_lease(store)
        return
    console.print(f"[bold red]FAILED[/]: {outcome.message}")
    raise typer.Exit(code=1)


@fleet_app.command("release")
def fleet_release(
    config: ConfigPath = Path("skulk-harness.yaml"),
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Release even if another agent holds it (break a stuck lock).",
        ),
    ] = False,
    segment: Annotated[
        str,
        typer.Option(
            "--segment",
            help=(
                "Named fleet segment to operate on (independent lease per "
                "segment); default is the shared main pool."
            ),
        ),
    ] = MAIN_SEGMENT,
) -> None:
    """Release the shared fleet so another agent can take it."""

    cfg = load_config(config)
    store = _load_fleet_store(cfg, segment=segment)
    if store is None:
        console.print("fleet lock is not configured; nothing to release.")
        return
    outcome = store.release(force=force)
    if outcome.ok:
        console.print(f"[bold green]OK[/]: {outcome.message}")
        return
    console.print(f"[bold red]FAILED[/]: {outcome.message}")
    raise typer.Exit(code=1)


def _say(message: str) -> None:
    """Report to the person, leaving standard output to the supervised command."""

    # Whoever started a job may be gone; that must not end the job.
    with suppress(BrokenPipeError):
        typer.echo(f"fleet: {message}", err=True)


@contextmanager
def _report_lease_problems() -> Iterator[None]:
    """Turn a refusal or an unreachable lease record into a clear exit."""

    try:
        yield
    except LeaseRefusedError as error:
        _say(f"REFUSED: {error}")
        raise typer.Exit(code=1) from error
    except CoordinationUnavailableError as error:
        _say(f"cannot reach the lease record: {error}")
        raise typer.Exit(code=fleet_run.EXIT_NOT_STARTED) from error


def _machine_lease_store(config: Path) -> tuple[FleetLock, MachineLeaseStore]:
    """Load the per-machine lease store, or explain what is missing."""

    lock = load_config(config).fleet_lock
    if lock is None or lock.machine_leases is None:
        _say("machine leases need a `fleet_lock.machine_leases` section in the config")
        raise typer.Exit(code=2)
    return lock, MachineLeaseStore(lock, fleet_run.TIMINGS)


def _new_job(
    lock: FleetLock,
    *,
    machines: str,
    mode: JobMode,
    purpose: str,
    memory_gb: float | None = None,
    reserved_until: datetime | None = None,
) -> LeaseJob:
    """Validate a request, exiting with code 2 when it could never be granted."""

    assert lock.machine_leases is not None
    try:
        return new_job(
            lock.machine_leases,
            holder=lock.holder,
            host=socket.gethostname(),
            purpose=purpose,
            mode=mode,
            machines=machines,
            memory_gb=memory_gb,
            reserved_until=reserved_until,
        )
    except LeaseRefusedError as error:
        _say(f"REFUSED: {error}")
        raise typer.Exit(code=2) from error


def _ago(moment: datetime) -> str:
    """How long ago something happened, by this machine's clock."""

    seconds = (datetime.now(UTC) - moment).total_seconds()
    return f"{seconds:.0f} s ago" if seconds < 120 else f"{seconds / 60:.0f} min ago"


def _print_machine_leases(lock: FleetLock, *, as_json: bool) -> None:
    """Print machines, their jobs and notes, segment leases, and the line."""

    leases = lock.machine_leases
    assert leases is not None
    record = MachineLeaseStore(lock, fleet_run.TIMINGS).read()
    now = datetime.now(UTC)
    segments = {
        name: lease
        for name, lease in fleet_run.read_segments(lock).items()
        if lease.is_held(now)
    }
    if as_json:
        report = record.model_dump(mode="json", by_alias=True)
        for entry, job in (
            *zip(report["running"], record.running, strict=True),
            *zip(report["waiting"], record.waiting, strict=True),
        ):
            entry["looks_dead"] = job.looks_dead(now, fleet_run.TIMINGS)
        report["machines"] = {
            name: machine.model_dump() for name, machine in leases.machines.items()
        }
        report["segment_leases"] = {
            name: lease.model_dump(by_alias=True) for name, lease in segments.items()
        }
        typer.echo(json.dumps(report, indent=2))
        return

    table = Table(title="Fleet machines", show_lines=True)
    for column in ("Machine", "Installed", "Jobs"):
        table.add_column(column)
    names = dict.fromkeys(leases.machines)
    names |= dict.fromkeys(name for job in record.running for name in job.machines)
    for name in names:
        note = record.installed.get(name)
        jobs = [
            _describe_job(job, now) for job in record.running if name in job.machines
        ]
        jobs += [
            f"segment lease {segment}: {lease.holder}, branch {lease.branch}, "
            f"until {lease.expires_at}"
            for segment, lease in segments.items()
            if name in leases.segment_machines(segment)
        ]
        machine = leases.machines.get(name)
        size = f"{machine.memory_gb:g} GB" if machine else "not in this config"
        installed = (
            f"{note.commit[:12]}\n{note.holder}, {format_time(note.at)}\n{note.why}"
            if note
            else "unknown"
        )
        table.add_row(
            escape(f"{name}\n{size}"),
            escape(installed),
            escape("\n\n".join(jobs) or "free"),
        )
    console.print(table)
    if record.waiting:
        console.print("Waiting, first in line first:")
        for position, job in enumerate(record.waiting, start=1):
            console.print(
                escape(
                    f"{position}. {', '.join(job.machines)}: {_describe_job(job, now)}"
                )
            )


def _describe_job(job: LeaseJob, now: datetime) -> str:
    """One job for the status table."""

    memory = f", {job.memory_gb:g} GB" if job.memory_gb is not None else ""
    since = (
        f"started {format_time(job.started_at)}"
        if job.started_at
        else f"waiting since {format_time(job.requested_at)}"
    )
    if job.reserved_until is not None:
        life = f"reserved until {format_time(job.reserved_until)}"
    else:
        life = f"checked in {_ago(job.checked_in_at)}"
        if job.stop_requested:
            life += ", asked to stop"
    if job.looks_dead(now, fleet_run.TIMINGS):
        life += ", LOOKS DEAD"
    return (
        f"{job.holder}: {job.purpose} ({job.mode}{memory})\n"
        f"job {job.job_id} on {job.host}\n{since}, {life}"
    )


class _RunCommand(TyperCommand):
    """Lets ``--wait`` stand without a number, meaning no time limit."""

    def parse_args(self, ctx: Any, args: list[str]) -> list[str]:
        """Give a bare ``--wait`` an infinite value before normal parsing."""

        end = args.index("--") if "--" in args else len(args)
        if "--wait" in args[:end]:
            following = args.index("--wait") + 1
            if following >= end or args[following].startswith("-"):
                args = [*args[:following], "inf", *args[following:]]
        return super().parse_args(ctx, args)


@fleet_app.command("run", cls=_RunCommand)
def fleet_run_command(
    command: Annotated[
        list[str], typer.Argument(help="Command to run, after `--`.", metavar="COMMAND")
    ],
    machines: Annotated[
        str, typer.Option("--machines", help="Comma-separated machine names, or all.")
    ],
    mode: Annotated[
        JobMode,
        typer.Option(
            "--mode",
            help="test shares a machine while memory fits; exclusive shares nothing.",
        ),
    ],
    memory_gb: Annotated[
        float | None,
        typer.Option(
            "--memory-gb", help="Memory used on each machine; required for test."
        ),
    ] = None,
    needs_commit: Annotated[
        str | None,
        typer.Option(
            "--needs-commit",
            help="Refuse unless every machine is recorded as having this commit.",
        ),
    ] = None,
    wait: Annotated[
        float | None,
        typer.Option(
            "--wait",
            metavar="[MINUTES]",
            help="Wait in line, for this long or without limit, instead of refusing.",
        ),
    ] = None,
    purpose: Annotated[
        str | None,
        typer.Option("--purpose", help="Shown to others; default: the program name."),
    ] = None,
    detach: Annotated[
        bool,
        typer.Option(
            "--detach",
            help="Run in the background, survive this terminal, and write a log.",
        ),
    ] = False,
    config: ConfigPath = Path("skulk-harness.yaml"),
) -> None:
    """Run one command while holding machines, and free them when it ends."""

    lock, _ = _machine_lease_store(config)
    job = _new_job(
        lock,
        machines=machines,
        mode=mode,
        # Not the arguments: they may hold secrets, and everyone reads this.
        purpose=purpose or Path(command[0]).name,
        memory_gb=memory_gb,
    )
    try:
        commit = normalize_commit(needs_commit) if needs_commit else None
    except LeaseRefusedError as error:
        _say(f"REFUSED: {error}")
        raise typer.Exit(code=2) from error

    def supervise(on_settled: Callable[[], None] = lambda: None) -> int:
        return fleet_run.JobSupervisor(
            lock,
            job,
            timings=fleet_run.TIMINGS,
            say=_say,
            needs_commit=commit,
            wait_s=None if wait is None else wait * 60.0,
            on_settled=on_settled,
        ).run(command)

    if not detach:
        raise typer.Exit(code=supervise())
    log_path = fleet_run.job_log_path(lock, job.job_id)
    code = fleet_run.detach(log_path, supervise)
    if code is not None:
        typer.echo(log_path.read_text(errors="replace"), err=True, nl=False)
        raise typer.Exit(code=code)
    typer.echo(job.job_id)
    _say(f"job {job.job_id} continues in the background; log: {log_path}")


@fleet_app.command("stop")
def fleet_stop(
    job: Annotated[str, typer.Argument(help="Job id, from `fleet status`.")],
    force: Annotated[
        bool, typer.Option("--force", help="Stop a job that belongs to someone else.")
    ] = False,
    config: ConfigPath = Path("skulk-harness.yaml"),
) -> None:
    """Ask a running or waiting job to stop, or end a reservation."""

    _, store = _machine_lease_store(config)
    with _report_lease_problems():
        _say(store.request_stop(job, force=force))


@fleet_app.command("installed")
def fleet_installed(
    machine: Annotated[str, typer.Argument(help="Machine that was installed.")],
    commit: Annotated[str, typer.Argument(help="Commit that is now on it.")],
    why: Annotated[str, typer.Option("--why", help="Why it was installed.")],
    job: Annotated[
        str | None,
        typer.Option(
            "--job",
            envvar=JOB_ENVIRONMENT_VARIABLE,
            help="Job holding the machine; known already inside `fleet run`.",
        ),
    ] = None,
    config: ConfigPath = Path("skulk-harness.yaml"),
) -> None:
    """Record what is installed on a machine you hold exclusively."""

    _, store = _machine_lease_store(config)
    if job is None:
        _say("REFUSED: run this inside `fleet run --mode exclusive`, or pass --job")
        raise typer.Exit(code=2)
    with _report_lease_problems():
        store.record_installed(machine, commit, why=why, job_id=job)
    _say(f"recorded {commit[:12]} on {machine}")


@fleet_app.command("reserve")
def fleet_reserve(
    machines: Annotated[
        str, typer.Option("--machines", help="Comma-separated machine names, or all.")
    ],
    until: Annotated[
        str,
        typer.Option(
            "--until",
            help="ISO 8601 end, e.g. 2030-01-31T18:00; local time without an offset.",
        ),
    ],
    owner: Annotated[
        bool, typer.Option("--owner", help="Confirm that you are the human owner.")
    ] = False,
    purpose: Annotated[
        str, typer.Option("--purpose", help="Shown to others.")
    ] = "reserved by the owner",
    config: ConfigPath = Path("skulk-harness.yaml"),
) -> None:
    """Hold machines without a running job. For the human owner only."""

    lock, _ = _machine_lease_store(config)
    assert lock.machine_leases is not None
    if not (owner and lock.machine_leases.owner):
        _say(
            "REFUSED: reservations are for the human owner, whose config sets "
            "fleet_lock.machine_leases.owner: true, and need --owner. Everyone "
            "else uses `fleet run`."
        )
        raise typer.Exit(code=2)
    try:
        end = datetime.fromisoformat(until).astimezone(UTC)
    except ValueError as error:
        _say(f"REFUSED: {until!r} is not an ISO 8601 time")
        raise typer.Exit(code=2) from error
    job = _new_job(
        lock, machines=machines, mode="exclusive", purpose=purpose, reserved_until=end
    )
    code = fleet_run.JobSupervisor(
        lock, job, timings=fleet_run.TIMINGS, say=_say
    ).acquire()
    if code is not None:
        raise typer.Exit(code=code)
    typer.echo(job.job_id)
    _say(
        f"reserved {', '.join(job.machines)} until {format_time(end)}; "
        f"end it early with `fleet stop {job.job_id}`"
    )


@app.command()
def doctor(config: ConfigPath = Path("skulk-harness.yaml")) -> None:
    """Check the configured Skulk API and print a compact cluster summary."""

    cfg = load_config(config)
    with SkulkClient(
        cfg.api_base_url,
        request_timeout_s=cfg.request_timeout_s,
        generation_timeout_s=cfg.generation_timeout_s,
    ) as client:
        node_id = client.get_node_id()
        state = client.get_state()
        models = client.list_models()
        issues = client.detect_runner_state_drift()
        issues.extend(client.detect_machines_out_of_step())

    instances = _dict_field(state, "instances")
    runners = _dict_field(state, "runners")
    memory = _dict_field(state, "nodeMemory")

    table = Table(title="Skulk Harness Doctor")
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("API", cfg.api_base_url)
    table.add_row("API node", node_id)
    table.add_row("Known models", str(len(models)))
    table.add_row("Cluster memory nodes", str(len(memory)))
    table.add_row("Instances", str(len(instances)))
    table.add_row("Runner states", str(len(runners)))
    table.add_row("State drift issues", str(len(issues)))
    console.print(table)
    for issue in issues:
        label = "[red]error[/red]" if issue.severity == "error" else "[yellow]warning[/yellow]"
        console.print(f"{label} {issue.message} {issue.evidence}")
    if any(issue.severity == "error" for issue in issues):
        raise typer.Exit(code=1)


@app.command("chat-page")
def chat_page(
    model_id: Annotated[
        str,
        typer.Option("--model", "-m", help="A text model that is already running."),
    ],
    config: ConfigPath = Path("skulk-harness.yaml"),
) -> None:
    """Check that the chat page stays usable while a very long reply arrives.

    The reply is scripted in the browser, so the model only has to be running.
    """

    cfg = load_config(config)
    evidence = DashboardQualifier(
        api_base_url=cfg.api_base_url,
        artifact_directory=cfg.output_dir / "chat-page",
        poll_interval_s=cfg.poll_interval_s,
        model_ready_timeout_s=cfg.placement_ready_timeout_s,
    ).qualify_chat_page(model_id=model_id)
    console.print_json(evidence.model_dump_json())
    if not evidence.passed:
        console.print(f"[red]FAIL[/red] {evidence.message}")
        raise typer.Exit(code=1)
    console.print("[green]PASS[/green] The chat page stayed usable.")


@steward_app.command("qualify")
def steward_qualify(
    config: ConfigPath = Path("skulk-harness.yaml"),
    diagnostic_node: Annotated[
        str | None,
        typer.Option(
            "--diagnostic-node",
            help=(
                "Friendly node name for the remote diagnostics check. By default "
                "the harness prefers a node advertising apiAvailable=false."
            ),
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            help="Evidence JSON path. Defaults under the configured runs directory.",
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Proceed even if another agent holds the shared-fleet lease.",
        ),
    ] = False,
    segment: Annotated[
        str,
        typer.Option(
            "--segment",
            help=(
                "Named fleet segment whose independent lease protects this "
                "qualification; default is the shared main pool."
            ),
        ),
    ] = MAIN_SEGMENT,
) -> None:
    """Run the release-blocking resident status, identity, and tool checks."""

    cfg = load_config(config)
    eligible_node_ids, _incidental_node_ids = _require_execution_preflight(
        cfg, force=force, segment=segment
    )
    with SkulkClient(
        cfg.api_base_url,
        request_timeout_s=cfg.request_timeout_s,
        generation_timeout_s=cfg.generation_timeout_s,
        stream_read_timeout_s=cfg.stream_read_timeout_s,
    ) as client:
        evidence = qualify_steward(
            client,
            diagnostic_node_name=diagnostic_node,
            eligible_node_ids=(set(eligible_node_ids) if eligible_node_ids else None),
        )

    if output is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        output = cfg.output_dir / f"steward-qualification-{stamp}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(asdict(evidence), indent=2, sort_keys=True) + "\n")
    output.chmod(0o600)

    table = Table(title="Intelligent Fabric Qualification")
    table.add_column("Check")
    table.add_column("Result")
    for check in evidence.checks:
        table.add_row(check, "PASS")
    for failure in evidence.failures:
        table.add_row(failure, "FAIL")
    console.print(table)
    console.print(f"Evidence: {output}")
    if not evidence.passed:
        raise typer.Exit(code=1)


@models_app.command("sets")
def list_model_sets(config: ConfigPath = Path("skulk-harness.yaml")) -> None:
    """List configured named model sets."""

    cfg = load_config(config)
    model_sets = load_model_sets(cfg.model_sets_path).model_sets
    table = Table(title="Model Sets")
    table.add_column("Name")
    table.add_column("Explicit")
    table.add_column("Selectors")
    table.add_column("HF Seeds")
    table.add_column("Description")
    for name, model_set in model_sets.items():
        table.add_row(
            name,
            str(len(model_set.models)),
            str(len(model_set.selectors)),
            str(len(model_set.huggingface_seeds)),
            model_set.description,
        )
    console.print(table)


@models_app.command("catalog")
def list_catalog(config: ConfigPath = Path("skulk-harness.yaml")) -> None:
    """List live Skulk catalog models from the configured API."""

    cfg = load_config(config)
    with SkulkClient(
        cfg.api_base_url, request_timeout_s=cfg.request_timeout_s
    ) as client:
        catalog = client.list_models()
    table = Table(title="Skulk Model Catalog")
    table.add_column("Model")
    table.add_column("Family")
    table.add_column("Tasks")
    table.add_column("Capabilities")
    for item in catalog:
        model_id = str(
            item.get("hugging_face_id") or item.get("id") or item.get("name")
        )
        table.add_row(
            model_id,
            str(item.get("family") or ""),
            ", ".join(_string_list(item.get("tasks"))),
            ", ".join(_string_list(item.get("capabilities"))),
        )
    console.print(table)


@models_app.command("store")
def list_store(config: ConfigPath = Path("skulk-harness.yaml")) -> None:
    """List models currently registered in the Skulk model store."""

    cfg = load_config(config)
    with SkulkClient(
        cfg.api_base_url, request_timeout_s=cfg.request_timeout_s
    ) as client:
        registry = client.get_store_registry() or {}
    entries = _registry_entries(registry)
    table = Table(title="Skulk Model Store")
    table.add_column("Model")
    table.add_column("Bytes")
    table.add_column("Downloaded")
    for entry in entries:
        table.add_row(
            str(entry.get("model_id") or entry.get("id") or ""),
            str(entry.get("total_bytes") or ""),
            str(entry.get("downloaded_at") or ""),
        )
    console.print(table)


@models_app.command("add")
def add_model(
    model_id: Annotated[str, typer.Argument(help="Hugging Face model ID.")],
    config: ConfigPath = Path("skulk-harness.yaml"),
) -> None:
    """Ask Skulk to add/fetch a model card."""

    cfg = load_config(config)
    with SkulkClient(
        cfg.api_base_url, request_timeout_s=cfg.request_timeout_s
    ) as client:
        payload = client.add_model_card(model_id)
    console.print(payload or {"status": "ok", "model_id": model_id})


@models_app.command("download")
def download_model(
    model_id: Annotated[str, typer.Argument(help="Hugging Face model ID.")],
    config: ConfigPath = Path("skulk-harness.yaml"),
    wait: Annotated[bool, typer.Option("--wait/--no-wait")] = False,
) -> None:
    """Request a model-store download for a model."""

    cfg = load_config(config)
    with SkulkClient(
        cfg.api_base_url,
        request_timeout_s=cfg.request_timeout_s,
        generation_timeout_s=cfg.generation_timeout_s,
    ) as client:
        payload = client.request_store_download(model_id)
        console.print(payload or {"status": "requested", "model_id": model_id})
        if wait:
            deadline = time.monotonic() + cfg.store_download_timeout_s
            while time.monotonic() < deadline:
                status = client.get_store_download_status(model_id) or {}
                console.print(status)
                status_text = str(
                    status.get("status") or status.get("state") or ""
                ).lower()
                if status_text in {"complete", "completed", "ready", "succeeded"}:
                    return
                if status_text in {"failed", "error"}:
                    raise typer.Exit(code=1)
                time.sleep(cfg.poll_interval_s)
            raise typer.Exit(code=124)


@tests_app.command("sets")
def list_test_sets(config: ConfigPath = Path("skulk-harness.yaml")) -> None:
    """List configured named test sets."""

    cfg = load_config(config)
    test_sets = load_test_sets(cfg.test_sets_path).test_sets
    table = Table(title="Test Sets")
    table.add_column("Name")
    table.add_column("Tests")
    table.add_column("Description")
    for name, test_set in test_sets.items():
        table.add_row(name, str(len(test_set.tests)), test_set.description)
    console.print(table)


@app.command()
def plan(
    model_set: Annotated[str, typer.Option("--model-set", "-m")],
    test_set: Annotated[str, typer.Option("--test-set", "-t")],
    config: ConfigPath = Path("skulk-harness.yaml"),
    sharding: Annotated[
        str,
        typer.Option(help="Exact placement sharding contract: Pipeline or Tensor."),
    ] = "Pipeline",
    instance_meta: Annotated[
        str,
        typer.Option(
            help="Exact placement shape contract: MlxRing, MlxJaccl, or LlamaRpc."
        ),
    ] = "MlxRing",
    min_nodes: Annotated[
        int | None, typer.Option(help="Minimum node count override")
    ] = None,
    max_nodes: Annotated[
        int | None, typer.Option(help="Maximum node count override")
    ] = None,
) -> None:
    """Plan a harness run without mutating the cluster."""

    cfg, runner = _load_runner(config)
    policy = PlacementPolicy(
        # CLI placement flags are qualification contracts. A plan that silently
        # substitutes Pipeline for Tensor would not describe the run requested
        # by the operator and could make a later E2E result look valid.
        strategy="exact",
        sharding=sharding,  # type: ignore[arg-type]
        instance_meta=instance_meta,  # type: ignore[arg-type]
        min_nodes=min_nodes,
        max_nodes=max_nodes,
    )
    policy = _policy_with_placement_scope(
        policy,
        _read_configured_placement_scope(cfg),
    )
    spec = RunSpec(
        model_set=model_set,
        test_set=test_set,
        mode="plan",
        placement=policy,
    )
    report = runner.plan(spec)
    run_dir = ReportWriter(cfg.output_dir).write(report)
    _print_report_summary(report, run_dir)


@app.command()
def run(
    model_set: Annotated[str, typer.Option("--model-set", "-m")],
    test_set: Annotated[str, typer.Option("--test-set", "-t")],
    config: ConfigPath = Path("skulk-harness.yaml"),
    execute: Annotated[
        bool,
        typer.Option(
            "--execute/--dry-run",
            help="Actually mutate the cluster and run tests. Dry-run writes a plan.",
        ),
    ] = False,
    ensure_store_downloads: Annotated[
        bool, typer.Option(help="Request model-store downloads before placement.")
    ] = False,
    retain_instances: Annotated[
        bool,
        typer.Option("--retain-instances/--delete-created-instances"),
    ] = True,
    delete_staged_models: Annotated[
        bool,
        typer.Option(
            "--delete-staged-models",
            help="Evict each model's staged weights from the store after its run "
            "(benchmark hygiene; off by default to keep the store warm).",
        ),
    ] = False,
    keep_downloaded_models: Annotated[
        bool,
        typer.Option(
            "--keep-downloaded-models",
            help="Keep models this run downloaded into the store. By default, "
            "with --ensure-store-downloads, the harness deletes exactly the "
            "models it caused to be downloaded once their instances are torn "
            "down; models already in the store are never deleted.",
        ),
    ] = False,
    sharding: Annotated[
        str,
        typer.Option(help="Exact placement sharding contract: Pipeline or Tensor."),
    ] = "Pipeline",
    instance_meta: Annotated[
        str,
        typer.Option(
            help="Exact placement shape contract: MlxRing, MlxJaccl, or LlamaRpc."
        ),
    ] = "MlxRing",
    min_nodes: Annotated[
        int | None, typer.Option(help="Minimum node count override")
    ] = None,
    max_nodes: Annotated[
        int | None, typer.Option(help="Maximum node count override")
    ] = None,
    exclude_nodes: Annotated[
        str | None,
        typer.Option(
            "--exclude-nodes",
            help="Comma-separated friendly node names (e.g. 'node-a') to exclude "
            "from placement. Used to force a model onto a specific node the "
            "planner would not otherwise pick -- e.g. exclude the larger AMD "
            "node so a GGUF/served cell lands on the smaller one for coverage.",
        ),
    ] = None,
    fail_on_issue: Annotated[
        bool,
        typer.Option(
            "--fail-on-issue/--no-fail-on-issue",
            help="Exit non-zero when any test result fails or an error-severity "
            "issue is recorded (execute mode only). On by default so a battery / "
            "CI goes red on a regression instead of silently green.",
        ),
    ] = True,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Proceed even if another agent holds the shared-fleet lease.",
        ),
    ] = False,
) -> None:
    """Run or dry-run a named test set against a named model set."""

    cfg, runner = _load_runner(config)
    # An executed run mutates the shared fleet; refuse if another agent holds the
    # lease. A dry-run only reads/plans, so it never needs the fleet.
    placement_scope: tuple[list[str], list[str]] | None = None
    if execute:
        placement_scope = _require_execution_preflight(cfg, force=force)
    elif cfg.eligible_fleet_nodes:
        placement_scope = _read_configured_placement_scope(cfg)
    # Resolve friendly names to live libp2p node IDs before building the
    # spec: placement exclusion is by node ID, but node IDs are ephemeral so a
    # battery cell can only name a node by its stable friendly name.
    eligible_node_ids, incidental_node_ids = placement_scope or ([], [])
    excluded_node_ids: list[str] = list(incidental_node_ids)
    requested = [n.strip() for n in (exclude_nodes or "").split(",") if n.strip()]
    if requested:
        with SkulkClient(
            cfg.api_base_url, request_timeout_s=cfg.request_timeout_s
        ) as client:
            excluded_node_ids.extend(client.resolve_node_ids(requested))
    excluded_node_ids = sorted(set(excluded_node_ids))
    spec = RunSpec(
        model_set=model_set,
        test_set=test_set,
        mode="execute" if execute else "plan",
        ensure_store_downloads=ensure_store_downloads,
        retain_instances=retain_instances,
        delete_staged_models=delete_staged_models,
        keep_downloaded_models=keep_downloaded_models,
        placement=PlacementPolicy(
            # An executed qualification must fail when the requested shape is
            # unavailable. Falling back here can produce internally consistent
            # metrics for the wrong engine topology.
            strategy="exact",
            sharding=sharding,  # type: ignore[arg-type]
            instance_meta=instance_meta,  # type: ignore[arg-type]
            min_nodes=min_nodes,
            max_nodes=max_nodes,
            excluded_nodes=excluded_node_ids,
            eligible_nodes=eligible_node_ids,
        ),
    )
    report = runner.execute(spec) if execute else runner.plan(spec)
    run_dir = ReportWriter(cfg.output_dir).write(report)
    _print_report_summary(report, run_dir)

    # The exit code is the gate: without this, `run` always exited 0 even when a
    # result failed, so batteries (and the served-MTP correctness cell) looked
    # green on a real regression. Only judge an executed run -- a dry-run plan has
    # no results to fail on.
    if execute and fail_on_issue:
        result_failed = any(not r.passed for r in report.results)
        run_errored = any(i.severity == "error" for i in report.issues)
        # Coverage first: an incomplete run (some models never placed/tested) is
        # not a clean pass even with zero test failures. Report it explicitly so
        # "0 tests failed" can never be mistaken for "everything ran".
        tested_models = len({r.model_id for r in report.results})
        total_models = len(report.models)
        if tested_models < total_models:
            console.print(
                f"[bold yellow]COVERAGE[/]: only {tested_models}/{total_models} "
                "models placed and tested; the rest never became ready "
                "(see run-level issues)"
            )
        if result_failed or run_errored:
            failed = sum(1 for r in report.results if not r.passed)
            console.print(
                f"[bold red]FAIL[/]: {failed} test result(s) failed"
                + (" + run-level error issue(s)" if run_errored else "")
                + f"  [models tested {tested_models}/{total_models}]"
            )
            raise typer.Exit(code=1)
        # An executed run that placed NOTHING is a silent skip, not a pass:
        # the first pooled-rpc cell run no-opped (0 placements, 0 results,
        # rc=0) because no preview matched during the telemetry warm-up
        # window, and the battery read green. Zero placements with models
        # resolved means the cell never tested anything; fail loud.
        if report.results == [] and not report.placements:
            console.print(
                "[bold red]FAIL[/]: run placed no instances and produced no "
                "results (silent skip -- check placement previews/telemetry)"
            )
            raise typer.Exit(code=1)


@app.command()
def goal(
    text: Annotated[str, typer.Argument(help="Natural-language harness goal.")],
    config: ConfigPath = Path("skulk-harness.yaml"),
    execute: Annotated[
        bool,
        typer.Option("--execute/--dry-run", help="Execute the parsed goal."),
    ] = False,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Proceed even if another agent holds the shared-fleet lease.",
        ),
    ] = False,
) -> None:
    """Parse a constrained natural-language goal into a plan or run."""

    cfg, runner = _load_runner(config)
    placement_scope = (
        _require_execution_preflight(cfg, force=force)
        if execute
        else _read_configured_placement_scope(cfg)
    )
    spec = parse_goal(
        text,
        model_set_names=list(runner.model_sets),
        test_set_names=list(runner.test_sets),
        execute=execute,
    )
    spec = spec.model_copy(
        update={
            "placement": _policy_with_placement_scope(
                spec.placement,
                placement_scope,
            )
        }
    )
    report = runner.execute(spec) if execute else runner.plan(spec)
    run_dir = ReportWriter(cfg.output_dir).write(report)
    _print_report_summary(report, run_dir)


@app.command("compare")
def compare_runs(
    baseline: Annotated[
        str,
        typer.Option(
            "--baseline",
            "-b",
            help="Baseline run selector: a run directory, or a substring matched "
            "against run-dir names (e.g. 'dense-singles' or a run-id prefix).",
        ),
    ],
    candidate: Annotated[
        str,
        typer.Option(
            "--candidate",
            "-n",
            help="Candidate run selector (same matching rules as --baseline).",
        ),
    ],
    config: ConfigPath = Path("skulk-harness.yaml"),
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            help="Write the machine-readable ComparisonRecord JSON here.",
        ),
    ] = None,
) -> None:
    """Compare two run sets like-for-like and surface trust guards.

    Aggregates each side's results per model (median decode tok/s and TTFT over
    substantive samples, short outputs excluded but counted) and prints the
    candidate-vs-baseline deltas together with the guards that make a delta
    untrustworthy (node-set/cache mismatch, low sample count, short-output
    noise, issue-marked runs, missing fingerprint). This is the reproducible
    form of a "is the new branch actually faster?" investigation.
    """

    cfg = load_config(config)
    runs_root = cfg.output_dir
    baseline_dirs = select_run_dirs(runs_root, baseline)
    candidate_dirs = select_run_dirs(runs_root, candidate)
    if not baseline_dirs:
        console.print(f"[red]No runs matched baseline selector[/red]: {baseline!r}")
        raise typer.Exit(code=2)
    if not candidate_dirs:
        console.print(f"[red]No runs matched candidate selector[/red]: {candidate!r}")
        raise typer.Exit(code=2)

    record = compare(
        load_reports(baseline_dirs),
        load_reports(candidate_dirs),
        baseline_label=baseline,
        candidate_label=candidate,
    )
    _print_comparison(record)
    if out is not None:
        out.write_text(record.model_dump_json(indent=2, by_alias=True))
        console.print(f"\nWrote comparison record -> [cyan]{out}[/cyan]")


ModelOption = Annotated[
    str,
    typer.Option("--model", "-m", help="Model ID to exercise (multinode-capable)."),
]


def _stability_client(cfg: HarnessConfig) -> SkulkClient:
    return SkulkClient(
        cfg.api_base_url,
        request_timeout_s=cfg.request_timeout_s,
        generation_timeout_s=cfg.generation_timeout_s,
    )


def _write_stability(cfg: HarnessConfig, report: StabilityReport) -> None:
    run_dir = ReportWriter(cfg.output_dir).write_stability(report)
    _print_stability_summary(report, run_dir)


def _require_destructive_opt_in(execute_destructive: bool) -> None:
    if execute_destructive:
        return
    console.print(
        "[bold red]Refusing destructive stability command.[/] "
        "Pass --execute-destructive to allow SSH kill/relaunch operations."
    )
    raise typer.Exit(code=2)


@stability_app.command("failover")
def stability_failover(
    model: ModelOption = DEFAULT_STABILITY_MODEL,
    config: ConfigPath = Path("skulk-harness.yaml"),
    min_nodes: Annotated[int, typer.Option(help="Minimum nodes to place across.")] = 2,
    execute_destructive: Annotated[
        bool,
        typer.Option(
            "--execute-destructive",
            help="Allow this command to kill/relaunch Skulk over SSH.",
        ),
    ] = False,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Proceed even if another agent holds the shared-fleet lease.",
        ),
    ] = False,
) -> None:
    """Crash the master mid-stream and assert the cluster survives (#273)."""

    _require_destructive_opt_in(execute_destructive)
    cfg = load_config(config)
    eligible_node_ids, incidental_node_ids = _require_execution_preflight(
        cfg, force=force
    )
    with _stability_client(cfg) as client:
        report = stability.run_failover(
            client,
            cfg,
            model,
            min_nodes=min_nodes,
            eligible_node_ids=eligible_node_ids,
            excluded_node_ids=incidental_node_ids,
        )
    _write_stability(cfg, report)


@stability_app.command("churn")
def stability_churn(
    model: ModelOption = DEFAULT_STABILITY_MODEL,
    config: ConfigPath = Path("skulk-harness.yaml"),
    rounds: Annotated[int, typer.Option(help="Kill/relaunch rounds to run.")] = 3,
    execute_destructive: Annotated[
        bool,
        typer.Option(
            "--execute-destructive",
            help="Allow this command to kill/relaunch Skulk over SSH.",
        ),
    ] = False,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Proceed even if another agent holds the shared-fleet lease.",
        ),
    ] = False,
) -> None:
    """Repeatedly crash and relaunch a non-master node, asserting recovery."""

    _require_destructive_opt_in(execute_destructive)
    cfg = load_config(config)
    eligible_node_ids, incidental_node_ids = _require_execution_preflight(
        cfg, force=force
    )
    with _stability_client(cfg) as client:

        def resolve_placement_scope() -> tuple[list[str], list[str]]:
            return _placement_scope_from_state(cfg, client.get_state())

        report = stability.run_churn(
            client,
            cfg,
            model,
            rounds=rounds,
            eligible_node_ids=eligible_node_ids,
            excluded_node_ids=incidental_node_ids,
            placement_scope_resolver=resolve_placement_scope,
        )
    _write_stability(cfg, report)


@stability_app.command("soak")
def stability_soak(
    model: ModelOption = DEFAULT_STABILITY_MODEL,
    config: ConfigPath = Path("skulk-harness.yaml"),
    concurrency: Annotated[
        int, typer.Option(help="Concurrent completion workers.")
    ] = 4,
    duration_s: Annotated[
        float, typer.Option(help="Soak duration in seconds.")
    ] = 120.0,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Proceed even if another agent holds the shared-fleet lease.",
        ),
    ] = False,
) -> None:
    """Drive sustained concurrent load and report latency/failures."""

    cfg = load_config(config)
    eligible_node_ids, incidental_node_ids = _require_execution_preflight(
        cfg, force=force
    )
    with _stability_client(cfg) as client:
        report = stability.run_soak(
            client,
            cfg,
            model,
            concurrency=concurrency,
            duration_s=duration_s,
            eligible_node_ids=eligible_node_ids,
            excluded_node_ids=incidental_node_ids,
        )
    _write_stability(cfg, report)


@stability_app.command("refusal")
def stability_refusal(
    model: ModelOption = DEFAULT_STABILITY_MODEL,
    config: ConfigPath = Path("skulk-harness.yaml"),
    execute_destructive: Annotated[
        bool,
        typer.Option(
            "--execute-destructive",
            help="Allow this command to run a destructive placement-refusal suite.",
        ),
    ] = False,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Proceed even if another agent holds the shared-fleet lease.",
        ),
    ] = False,
) -> None:
    """Assert an impossible placement is refused or re-placed, not wedged (#290)."""

    _require_destructive_opt_in(execute_destructive)
    cfg = load_config(config)
    eligible_node_ids, incidental_node_ids = _require_execution_preflight(
        cfg, force=force
    )
    with _stability_client(cfg) as client:
        report = stability.run_placement_refusal(
            client,
            cfg,
            model,
            eligible_node_ids=eligible_node_ids,
            excluded_node_ids=incidental_node_ids,
        )
    _write_stability(cfg, report)


def _print_stability_summary(report: StabilityReport, run_dir: Path) -> None:
    error_count = sum(1 for issue in report.issues if issue.severity == "error")
    warning_count = sum(1 for issue in report.issues if issue.severity == "warning")
    table = Table(title=f"Stability {report.suite}: {report.run_id}")
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("Model", report.model_id)
    table.add_row("Result", "PASS" if report.passed else "FAIL")
    table.add_row("Errors", str(error_count))
    table.add_row("Warnings", str(warning_count))
    if report.latency is not None:
        table.add_row("Completions", str(report.latency.count))
        table.add_row("Failures", str(report.latency.failures))
        if report.latency.p50_s is not None:
            table.add_row("p50 s", f"{report.latency.p50_s:.2f}")
        if report.latency.p95_s is not None:
            table.add_row("p95 s", f"{report.latency.p95_s:.2f}")
    table.add_row("Report dir", str(run_dir))
    console.print(table)
    for issue in report.issues:
        color = "red" if issue.severity == "error" else "yellow"
        console.print(f"[{color}]{issue.severity}[/{color}] {issue.message}")


def _print_report_summary(report, run_dir: Path) -> None:  # noqa: ANN001
    passed = sum(1 for result in report.results if result.passed)
    failed = sum(1 for result in report.results if not result.passed)
    # Coverage is the headline signal: "0 tests failed" is misleading when only
    # some models actually placed and ran. Count DISTINCT models that produced at
    # least one result against the models the set asked for.
    tested_models = len({result.model_id for result in report.results})
    total_models = len(report.models)
    coverage = f"{tested_models}/{total_models}"
    if tested_models < total_models:
        coverage = f"[yellow]{coverage}  (incomplete)[/yellow]"
    table = Table(title=f"Harness Run {report.run_id}")
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("Models tested", coverage)
    table.add_row("Models", str(len(report.models)))
    table.add_row("Placements", str(len(report.placements)))
    table.add_row("Results passed", str(passed))
    table.add_row("Results failed", str(failed))
    table.add_row(
        "Issues",
        str(len(report.issues) + sum(len(result.issues) for result in report.results)),
    )
    table.add_row("Report dir", str(run_dir))
    console.print(table)


def _print_comparison(record: ComparisonRecord) -> None:
    """Render a ComparisonRecord: decode-tps deltas per model plus guards."""
    title = f"{record.candidate_label}  vs  {record.baseline_label}  (decode tok/s)"
    table = Table(title=title)
    table.add_column("Model")
    table.add_column("Baseline", justify="right")
    table.add_column("Candidate", justify="right")
    table.add_column("Δ", justify="right")
    table.add_column("Guards")

    for model in record.models:
        decode = next((d for d in model.deltas if d.metric == "decode_tps"), None)
        base = (
            f"{decode.baseline:.1f}" if decode and decode.baseline is not None else "-"
        )
        cand = (
            f"{decode.candidate:.1f}"
            if decode and decode.candidate is not None
            else "-"
        )
        if decode is not None and decode.percent_delta is not None:
            pct = decode.percent_delta
            # Higher decode tok/s is better; green for a real gain, red for loss.
            color = "green" if pct >= 0 else "red"
            delta = f"[{color}]{pct:+.1f}%[/{color}]"
        else:
            delta = "-"
        guards = ", ".join(g.replace("_", " ") for g in model.guards) or ""
        guard_text = f"[yellow]{guards}[/yellow]" if guards else ""
        table.add_row(model.model_id.split("/")[-1], base, cand, delta, guard_text)

    console.print(table)
    if record.guards:
        console.print(
            "\n[yellow]run-set guards[/yellow]: "
            + ", ".join(g.replace("_", " ") for g in record.guards)
        )
    console.print(
        f"[dim]baseline: {len(record.baseline_run_ids)} run(s) · "
        f"candidate: {len(record.candidate_run_ids)} run(s)[/dim]"
    )


def _dict_field(payload: dict[str, object], key: str) -> dict[str, object]:
    value = payload.get(key)
    if isinstance(value, dict):
        return {str(k): v for k, v in value.items()}
    return {}


def _string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value]


def _registry_entries(registry: dict[str, object]) -> list[dict[str, object]]:
    entries = registry.get("entries")
    if isinstance(entries, list):
        return [entry for entry in entries if isinstance(entry, dict)]
    return []


@app.command()
def submit(
    run_path: Annotated[
        Path, typer.Argument(help="Run directory or report.json to submit.")
    ],
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print the exact payload instead of sending."),
    ] = False,
    github_token: Annotated[
        str | None, typer.Option("--github-token", help="GitHub token for attribution.")
    ] = None,
    ingest_url: Annotated[
        str | None,
        typer.Option(
            "--ingest-url",
            help="Ingest API base URL (also read from SKULK_INGEST_URL; "
            "defaults to the public ledger).",
        ),
    ] = None,
) -> None:
    """Submit a run to the Foxlight community benchmarks ledger.

    Slims and redacts the report CLIENT-side (no generated text and no
    operator identifiers ever leave the machine), authenticates with your
    GitHub account for attribution, and queues the run for manual review.
    Use --dry-run to inspect the exact payload first. Never contacts a
    Skulk cluster.
    """

    # Resolved at call time so SKULK_INGEST_URL set after import still applies.
    resolved_ingest_url = ingest_url or submit_module.default_ingest_url()
    try:
        report_path = submit_module.locate_report(run_path)
        raw = json.loads(report_path.read_text())
        payload = submit_module.slim_and_redact_report(raw)
        if dry_run:
            typer.echo(json.dumps(payload, indent=2))
            typer.echo(
                f"[dry-run] would POST to {resolved_ingest_url}/v1/submissions",
                err=True,
            )
            return
        token = submit_module.resolve_github_token(github_token)
        result = submit_module.post_submission(payload, token, resolved_ingest_url)
        typer.echo(json.dumps(result, indent=2))
    except submit_module.SubmitError as exc:
        typer.echo(f"submit failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@video_app.command("plan")
def video_plan(
    profile: Annotated[
        Path, typer.Option("--profile", help="Reviewed exact-candidate JSON profile.")
    ],
) -> None:
    """Print the five LTX baseline cells offline, without a time estimate."""
    try:
        candidate = VideoProfile.model_validate_json(profile.read_bytes())
    except (ValueError, OSError) as error:
        typer.echo(f"invalid video profile: {error}", err=True)
        raise typer.Exit(code=2) from error
    typer.echo(
        json.dumps(
            {
                "scope": "API/media baseline checks; not complete qualification",
                "cells": [
                    {
                        "name": cell.name,
                        "body": cell.body(candidate.model),
                        "parts": cell.parts,
                    }
                    for cell in BASELINE
                ],
            },
            indent=2,
        )
    )


@video_app.command("run")
def video_run(
    profile: Annotated[
        Path, typer.Option("--profile", help="Reviewed exact-candidate JSON profile.")
    ],
    artifacts: Annotated[
        Path,
        typer.Option(
            "--artifacts",
            help="New private evidence directory; must not already exist.",
        ),
    ],
    config: ConfigPath = Path("skulk-harness.yaml"),
) -> None:
    """Run scoped LTX API checks under the configured fleet lease policy.

    Provision the isolated candidate and acquire the normal shared-fleet lease
    first. This command changes no placement or engine installation. Its raw
    evidence can contain operator details and is never submitted publicly.
    """
    try:
        candidate = VideoProfile.model_validate_json(profile.read_bytes())
        _require_fleet_or_refuse(load_config(config), force=False)
        with httpx.Client(
            base_url=candidate.api_url.rstrip("/"), timeout=30.0, follow_redirects=False
        ) as client:
            VideoApiQualification(candidate, client).run(artifacts)
    except (
        ValueError,
        RuntimeError,
        OSError,
        httpx.HTTPError,
        subprocess.SubprocessError,
    ) as error:
        typer.echo(f"video API checks failed: {error}", err=True)
        raise typer.Exit(code=1) from error
    typer.echo(
        "Baseline API/media checks passed. Quality, semantic audio sync, external peak memory and lifecycle acceptance remain separate gates."
    )
