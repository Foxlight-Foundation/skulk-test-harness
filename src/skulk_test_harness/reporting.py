"""Report writers for harness runs."""

from __future__ import annotations

import json
from pathlib import Path

from skulk_test_harness.models import (
    FreshInstallQualificationReport,
    Issue,
    ReleaseQualificationReport,
    RunReport,
    StabilityReport,
)
from skulk_test_harness.utils import slugify


class ReportWriter:
    """Writes machine-readable and human-readable run artifacts."""

    def __init__(self, output_root: Path) -> None:
        self.output_root = output_root

    def run_dir(self, run_id: str) -> Path:
        """Return the output directory for ``run_id``."""

        return self.output_root / slugify(run_id)

    def write(self, report: RunReport) -> Path:
        """Write report JSON, JSONL event log, and Markdown summary."""

        run_dir = self.run_dir(report.run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "report.json").write_text(
            report.model_dump_json(indent=2, serialize_as_any=True)
        )
        (run_dir / "events.jsonl").write_text(_jsonl(report))
        (run_dir / "summary.md").write_text(_markdown(report))
        return run_dir

    def write_stability(self, report: StabilityReport) -> Path:
        """Write a stability suite report's JSON and Markdown summary."""

        run_dir = self.run_dir(report.run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "report.json").write_text(
            report.model_dump_json(indent=2, serialize_as_any=True)
        )
        (run_dir / "summary.md").write_text(_stability_markdown(report))
        return run_dir

    def write_fresh_install(self, report: FreshInstallQualificationReport) -> Path:
        """Write a private fresh-install report and lifecycle summary."""

        run_dir = self.run_dir(report.qualification_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        report_path = run_dir / "fresh-install-report.json"
        report_path.write_text(report.model_dump_json(indent=2))
        report_path.chmod(0o600)
        summary_path = run_dir / "fresh-install-summary.md"
        summary_path.write_text(_fresh_install_markdown(report))
        summary_path.chmod(0o600)
        return run_dir

    def write_release_qualification(self, report: ReleaseQualificationReport) -> Path:
        """Write one private atomic release-gate report and summary."""

        run_dir = self.run_dir(report.qualification_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        run_dir.chmod(0o700)
        report_path = run_dir / "release-qualification-report.json"
        report_path.write_text(report.model_dump_json(indent=2))
        report_path.chmod(0o600)
        summary_path = run_dir / "release-qualification-summary.md"
        summary_path.write_text(_release_qualification_markdown(report))
        summary_path.chmod(0o600)
        return run_dir


def _jsonl(report: RunReport) -> str:
    rows: list[dict[str, object]] = []
    rows.append(
        {
            "type": "run_started",
            "run_id": report.run_id,
            "at": report.started_at.isoformat(),
        }
    )
    for issue in report.issues:
        rows.append({"type": "issue", **issue.model_dump(mode="json")})
    for placement in report.placements:
        rows.append({"type": "placement", **placement.model_dump(mode="json")})
    for result in report.results:
        rows.append({"type": "test_result", **result.model_dump(mode="json")})
    if report.finished_at is not None:
        rows.append(
            {
                "type": "run_finished",
                "run_id": report.run_id,
                "at": report.finished_at.isoformat(),
            }
        )
    return "\n".join(json.dumps(row, default=str) for row in rows) + "\n"


def _markdown(report: RunReport) -> str:
    lines: list[str] = [
        f"# Skulk Harness Run: {report.run_id}",
        "",
        f"- Started: `{report.started_at.isoformat()}`",
        f"- Finished: `{report.finished_at.isoformat() if report.finished_at else 'running'}`",
        f"- Model set: `{report.spec.model_set}`",
        f"- Test set: `{report.spec.test_set}`",
        *(
            [f"  - {report.test_set_description}"]
            if report.test_set_description
            else []
        ),
        f"- Mode: `{report.spec.mode}`",
        "",
        "## Models",
        "",
    ]
    if report.models:
        for model in report.models:
            lines.append(
                f"- `{model.model_id}` ({model.source}) {model.detail}".rstrip()
            )
    else:
        lines.append("- None")

    lines.extend(["", "## Placements", ""])
    if report.placements:
        lines.append("| Model | Instance | Nodes | Ready | Reused |")
        lines.append("|---|---:|---:|---:|---:|")
        for placement in report.placements:
            lines.append(
                "| "
                f"`{placement.model_id}` | "
                f"`{placement.instance_id or ''}` | "
                f"{len(placement.node_ids)} | "
                f"{'yes' if placement.ready else 'no'} | "
                f"{'yes' if placement.reused_existing else 'no'} |"
            )
    else:
        lines.append("- None")

    lines.extend(["", "## Results", ""])
    if report.results:
        lines.append(
            "| Model | Test | Rep | Pass | TTFT s | Wall TPS | WER | Content Chars | Generated Chars | Artifact |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for result in report.results:
            metrics = result.metrics
            artifact = f"`{result.artifact_path}`" if result.artifact_path else ""
            lines.append(
                "| "
                f"`{result.model_id}` | "
                f"`{result.test_name}` | "
                f"{result.repetition} | "
                f"{'yes' if result.passed else 'no'} | "
                f"{_fmt(metrics.ttft_s)} | "
                f"{_fmt(metrics.wall_tps)} | "
                f"{_fmt(metrics.word_error_rate)} | "
                f"{metrics.output_chars} | "
                f"{metrics.generated_chars} | "
                f"{artifact} |"
            )
    else:
        lines.append("- None")

    concurrent_results = [r for r in report.results if r.kind == "concurrent"]
    if concurrent_results:
        lines.extend(["", "## Concurrency", ""])
        lines.append(
            "| Model | Test | Conc | OK/Total | Aggregate TPS | Per-req TPS "
            "(mean/p50/p90) | TTFT s (p50/p90) |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for result in concurrent_results:
            metrics = result.metrics
            ok_total = (
                f"{metrics.concurrent_succeeded}/{metrics.concurrent_total_requests}"
            )
            per_req = (
                f"{_fmt(metrics.per_request_generation_tps_mean)}/"
                f"{_fmt(metrics.per_request_generation_tps_p50)}/"
                f"{_fmt(metrics.per_request_generation_tps_p90)}"
            )
            ttft = f"{_fmt(metrics.ttft_p50_s)}/{_fmt(metrics.ttft_p90_s)}"
            lines.append(
                "| "
                f"`{result.model_id}` | "
                f"`{result.test_name}` | "
                f"{metrics.concurrency} | "
                f"{ok_total} | "
                f"{_fmt(metrics.aggregate_generation_tps)} | "
                f"{per_req} | "
                f"{ttft} |"
            )

    all_issues = [
        *report.issues,
        *(issue for r in report.results for issue in r.issues),
    ]
    lines.extend(["", "## Issues", ""])
    if all_issues:
        for issue in all_issues:
            lines.extend(_issue_lines(issue))
    else:
        lines.append("- None")
    lines.append("")
    return "\n".join(lines)


def _issue_lines(issue: Issue) -> list[str]:
    scope = ""
    if issue.model_id:
        scope += f" model=`{issue.model_id}`"
    if issue.test_name:
        scope += f" test=`{issue.test_name}`"
    return [f"- **{issue.severity}**{scope}: {issue.message}"]


def _stability_markdown(report: StabilityReport) -> str:
    lines: list[str] = [
        f"# Skulk Stability Suite: {report.suite}",
        "",
        f"- Run: `{report.run_id}`",
        f"- Model: `{report.model_id}`",
        f"- Started: `{report.started_at.isoformat()}`",
        f"- Finished: `{report.finished_at.isoformat() if report.finished_at else 'running'}`",
        f"- Result: **{'PASS' if report.passed else 'FAIL'}**",
        "",
    ]
    if report.latency is not None:
        latency = report.latency
        lines.extend(
            [
                "## Latency",
                "",
                f"- Successful completions: {latency.count}",
                f"- Failures: {latency.failures}",
                f"- p50: {_fmt(latency.p50_s)} s",
                f"- p95: {_fmt(latency.p95_s)} s",
                f"- max: {_fmt(latency.max_s)} s",
                "",
            ]
        )

    lines.extend(["## Observations", ""])
    if report.observations:
        for key in sorted(report.observations):
            lines.append(f"- `{key}`: {report.observations[key]}")
    else:
        lines.append("- None")

    lines.extend(["", "## Issues", ""])
    if report.issues:
        for issue in report.issues:
            lines.extend(_issue_lines(issue))
    else:
        lines.append("- None")
    lines.append("")
    return "\n".join(lines)


def _fresh_install_markdown(report: FreshInstallQualificationReport) -> str:
    """Render an operator-readable qualification and recovery summary."""

    lines = [
        f"# Fresh-install qualification: {'PASS' if report.passed else 'FAIL'}",
        "",
        f"- Qualification: `{report.qualification_id}`",
        f"- Profile: `{report.profile}`",
        f"- Platform: `{report.platform}`",
        f"- Hardware class: `{report.hardware_class}`",
        f"- Expected commit: `{report.install.expected_commit or 'unknown'}`",
        f"- Resolved commit: `{report.install.resolved_commit or 'unknown'}`",
        f"- DATA transport: `{report.install.data_transport or 'unknown'}`",
        f"- Node count: `{report.install.node_count or 'unknown'}`",
        f"- Restoration: `{report.restoration_succeeded}`",
        f"- Teardown: `{report.teardown_succeeded}`",
        f"- Critical recovery required: `{report.critical_recovery_required}`",
        "",
        "## Physical members",
        "",
    ]
    if report.members:
        for member in report.members:
            lines.append(
                f"- Member `{member.ordinal}` / `{member.platform}` / "
                f"`{member.hardware_class}`: commit "
                f"`{member.resolved_commit or 'unknown'}`, transport "
                f"`{member.data_transport or 'unknown'}`, backends "
                f"`{', '.join(member.detected_backends) or 'unknown'}`, "
                f"dashboard `{member.dashboard_build_present}`, "
                f"restored `{member.restored}`"
            )
    else:
        lines.append("- Not applicable")
    lines.extend(
        [
            "",
            "## Dashboard release experience",
            "",
        ]
    )
    if report.dashboard_experience is not None:
        evidence = report.dashboard_experience
        lines.append(
            f"- `{evidence.model_id}`: Settings opened/saved "
            f"`{evidence.settings_opened}/{evidence.settings_saved}`, topology "
            f"`{evidence.topology_visible_nodes}/{evidence.topology_expected_nodes}`, "
            f"failure/retry `{evidence.request_failure_visible}/"
            f"{evidence.request_retry_passed}`, WebKit load/chat "
            f"`{evidence.webkit_loaded}/{evidence.webkit_text_chat_passed}`, "
            f"passed `{evidence.passed}`"
        )
        load = evidence.chat_page_load
        if load is not None:
            lines.append(
                f"- Long chat reply: page unresponsive for `{load.blocked_share:.0%}` "
                f"of `{load.duration_s}` s, typical/slowest keystroke "
                f"`{load.typing_median_ms}/{load.typing_worst_ms}` ms, "
                f"passed `{load.passed}`"
            )
    else:
        lines.append("- Not applicable")
    if report.dashboard_audio is not None:
        audio = report.dashboard_audio
        lines.append(
            f"- Audio `{audio.speech_synthesis_model}` -> "
            f"`{audio.transcription_model}`: TTS bytes "
            f"`{audio.synthesis_audio_bytes}`, duration/RMS "
            f"`{audio.synthesis_duration_s}/{audio.synthesis_rms}`, "
            f"voice/language `{audio.synthesis_request_voice}/"
            f"{audio.synthesis_request_language}`, sentence requests "
            f"`{audio.multi_sentence_request_count}`, pinned "
            f"`{audio.multi_sentence_voice_pinned}`, "
            f"replay requests `{audio.replay_request_count}`, replay "
            f"voice/language/inputs "
            f"`{audio.replay_voice_pinned}/{audio.replay_language_matched}/"
            f"{audio.replay_inputs_matched}`, "
            f"transcription request "
            f"`{audio.transcription_request_observed}`, transcript matched "
            f"`{audio.transcript_matched}`, passed `{audio.passed}`"
        )
    else:
        lines.append("- Audio: not applicable")
    if report.cell_resumption is not None:
        resumption = report.cell_resumption
        lines.append(
            f"- Resumed `{resumption.resumed_stage}` from qualification "
            f"`{resumption.predecessor_qualification_id}`: reused models "
            f"`{', '.join(resumption.reused_model_ids)}`, rerun models "
            f"`{', '.join(resumption.rerun_model_ids)}`, manifest "
            f"`{resumption.completed_stage_manifest_sha256}`, passed "
            f"`{resumption.passed}`"
        )
    lines.extend(["", "## Complete fresh-fleet E2E battery", ""])
    if report.e2e_battery is not None:
        battery = report.e2e_battery
        lines.append(
            f"- Cells `{battery.completed_cell_count}/{battery.cell_count}`, "
            f"reports `{battery.report_count}`, results "
            f"`{battery.passed_result_count}/{battery.result_count}`, "
            f"fresh provenance `{battery.fresh_provenance_report_count}/"
            f"{battery.report_count}`, exact commit "
            f"`{battery.expected_commit_report_count}/{battery.report_count}`, "
            f"live commit `{battery.live_commit_report_count}/"
            f"{battery.report_count}`, "
            f"exact topology `{battery.exact_topology_report_count}/"
            f"{battery.report_count}`, "
            f"issues `{battery.issue_count}`, passed `{battery.passed}`"
        )
    else:
        lines.append("- Not run")
    if report.e2e_resumption is not None:
        resumption = report.e2e_resumption
        lines.append(
            f"- Resumed `{resumption.resumed_stage}` from qualification "
            f"`{resumption.predecessor_qualification_id}`: sealed cells "
            f"`{resumption.completed_cell_count}`, passed results "
            f"`{resumption.passed_result_count}`, manifest "
            f"`{resumption.completed_cell_manifest_sha256}`, passed "
            f"`{resumption.passed}`"
        )
    lines.extend(["", "## Served engines", ""])
    if report.served_engines:
        for evidence in report.served_engines:
            lines.append(
                f"- `{evidence.model_id}` / `{evidence.backend}`: "
                f"parallel `{evidence.observed_parallel}` "
                f"(expected `{evidence.expected_parallel}`), "
                f"unified KV `{evidence.kv_unified_observed}`, "
                f"maximum active `{evidence.maximum_observed_active}`, "
                f"batching `{evidence.batching_reported}`, "
                f"survived `{evidence.runner_survived}`, "
                f"passed `{evidence.passed}`"
            )
    else:
        lines.append("- Not applicable")
    lines.extend(
        [
            "",
            "## Lifecycle",
            "",
        ]
    )
    for stage in report.lifecycle:
        lines.append(f"- `{stage.status}` **{stage.name}**: {stage.message or ''}")
    lines.extend(["", "## Issues", ""])
    if report.issues:
        for issue in report.issues:
            lines.extend(_issue_lines(issue))
    else:
        lines.append("- None")
    lines.append("")
    return "\n".join(lines)


def _release_qualification_markdown(report: ReleaseQualificationReport) -> str:
    """Render the single release verdict spanning every mandatory platform."""

    lines = [
        f"# Release qualification: {'PASS' if report.passed else 'FAIL'}",
        "",
        f"- Qualification: `{report.qualification_id}`",
        f"- Profile: `{report.profile}`",
        f"- Expected commit: `{report.expected_commit}`",
        f"- Required platforms: `{', '.join(report.required_platforms)}`",
        f"- Lease released: `{report.lease_released}`",
        f"- Critical recovery required: `{report.critical_recovery_required}`",
        "",
        "## Mandatory legs",
        "",
    ]
    for leg in report.legs:
        predecessor_id = (
            leg.e2e_resumption.predecessor_qualification_id
            if leg.e2e_resumption is not None
            else (
                leg.cell_resumption.predecessor_qualification_id
                if leg.cell_resumption is not None
                else None
            )
        )
        resumption = (
            f", resumed from `{predecessor_id}`" if predecessor_id is not None else ""
        )
        lines.append(
            f"- `{leg.platform}` / `{leg.hardware_class}`: passed "
            f"`{leg.passed}`, complete E2E `{leg.complete_e2e_passed}`, "
            f"critical recovery `{leg.critical_recovery_required}`, report "
            f"`{leg.qualification_id}`{resumption}"
        )
    if not report.legs:
        lines.append("- None")
    lines.extend(["", "## Issues", ""])
    if report.issues:
        for issue in report.issues:
            lines.extend(_issue_lines(issue))
    else:
        lines.append("- None")
    lines.append("")
    return "\n".join(lines)


def _fmt(value: float | None) -> str:
    return "" if value is None else f"{value:.2f}"
