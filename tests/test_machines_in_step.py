"""A machine that quietly stops following the cluster must fail the run."""

from collections.abc import Iterator
from typing import Literal

import pytest
from typer.testing import CliRunner

from skulk_test_harness import client as client_module
from skulk_test_harness.cli import app
from skulk_test_harness.client import ClusterApiOwner, SkulkApiError, SkulkClient
from skulk_test_harness.models import Issue


def _check(
    monkeypatch: pytest.MonkeyPatch,
    readings: dict[str, list[int | None]],
    *,
    unreachable: tuple[str, ...] = (),
) -> list[Issue]:
    """Run the check against scripted positions; the last reading repeats."""

    scripts: dict[str, Iterator[int | None]] = {
        name: iter(values) for name, values in readings.items()
    }
    latest: dict[str, int | None] = {}

    def applied(base_url: str) -> int | None:
        latest[base_url] = next(scripts[base_url], latest.get(base_url))
        return latest[base_url]

    clock = [0.0]
    monkeypatch.setattr(client_module, "_applied_event_index", applied)
    monkeypatch.setattr(client_module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        client_module.time,
        "sleep",
        lambda seconds: clock.__setitem__(0, clock[0] + seconds),
    )
    client = SkulkClient("http://controller.test:52415")
    monkeypatch.setattr(
        client,
        "get_state",
        lambda: {
            "nodeIdentities": {
                f"id-{name}": {"friendlyName": name}
                for name in (*readings, *unreachable)
            }
        },
    )
    monkeypatch.setattr(
        client,
        "get_cluster_api_owners",
        lambda: [
            ClusterApiOwner(node_id=f"id-{name}", base_url=name) for name in readings
        ],
    )
    return client.detect_machines_out_of_step()


def test_machines_in_step_raise_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _check(monkeypatch, {"a": [2316], "b": [2316], "c": [2314, 2316]}) == []


def test_a_machine_stuck_on_an_old_session_is_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The positions seen on the real cluster.
    issues = _check(monkeypatch, {"a": [2315], "stuck": [1], "b": [2315]})
    assert [issue.severity for issue in issues] == ["error"]
    assert issues[0].message.endswith(": stuck")
    assert issues[0].evidence["last_event_applied"] == {"a": 2315, "stuck": 1, "b": 2315}


def test_a_machine_that_cannot_be_asked_is_reported_but_does_not_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    issues = _check(monkeypatch, {"a": [10], "b": [None]}, unreachable=("c",))
    assert [issue.severity for issue in issues] == ["info"]
    assert issues[0].evidence == {"machines": ["b", "c"]}


def test_a_machine_that_stops_answering_is_unchecked_not_behind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    issues = _check(monkeypatch, {"steady": [10], "gone": [9, None]})
    assert [issue.severity for issue in issues] == ["info"]
    assert issues[0].evidence == {"machines": ["gone"]}


def test_a_refused_question_never_costs_a_finished_run_its_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = SkulkClient("http://controller.test:52415")

    def refuse() -> dict[str, object]:
        raise SkulkApiError("GET", "/state", 503, "restarting")

    monkeypatch.setattr(client, "get_state", refuse)
    assert [issue.severity for issue in client.detect_machines_out_of_step()] == [
        "warning"
    ]


@pytest.mark.parametrize(("severity", "status"), [("error", 1), ("warning", 0)])
def test_doctor_exits_with_an_error_when_a_machine_stays_behind(
    monkeypatch: pytest.MonkeyPatch, severity: Literal["error", "warning"], status: int
) -> None:
    issue = Issue(severity=severity, message="one stopped following it")
    empty: dict[str, object] = {}
    for name, answer in {
        "get_node_id": "node",
        "get_state": empty,
        "list_models": [],
        "detect_runner_state_drift": [],
        "detect_machines_out_of_step": [issue],
    }.items():

        def reply(_client: SkulkClient, answer: object = answer) -> object:
            return list(answer) if isinstance(answer, list) else answer

        monkeypatch.setattr(SkulkClient, name, reply)

    result = CliRunner().invoke(app, ["doctor"])

    assert result.exit_code == status
    assert f"{severity} one stopped following it" in result.output
