"""Clean, cost-bounded RunPod provisioning with confirmed teardown."""

from __future__ import annotations

import os
import socket
import time
from dataclasses import dataclass

import httpx

from skulk_test_harness.models import RunPodFreshInstallConfig

# REST v1 (rest.runpod.io/v1) was retired on 2026-11-15 and its host no
# longer resolves. v2 nests GPU settings, takes one GPU type per request,
# reports cost as ``cost``, status as ``status`` and SSH ports under
# ``runtime.ports``.
_RUNPOD_API = "https://api.runpod.io/v2"


@dataclass(frozen=True)
class RunPodLease:
    """Minimum private pod metadata needed by the controller."""

    pod_id: str
    hourly_cost_usd: float


@dataclass(frozen=True)
class RunPodSshEndpoint:
    """Ephemeral SSH control surface for a running pod."""

    host: str
    port: int


class RunPodClient:
    """Small RunPod REST client restricted to ephemeral qualification pods."""

    def __init__(
        self,
        config: RunPodFreshInstallConfig,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        self.config = config
        api_key = os.environ.get(config.api_key_environment)
        if not api_key:
            raise ValueError(
                f"missing RunPod credential environment {config.api_key_environment!r}"
            )
        self._owned_client = client is None
        self._client = client or httpx.Client(
            base_url=_RUNPOD_API,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=30.0,
        )

    def close(self) -> None:
        """Close the owned HTTP client."""

        if self._owned_client:
            self._client.close()

    def __enter__(self) -> "RunPodClient":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def provision(self, *, qualification_id: str) -> RunPodLease:
        """Create a clean pod with no network volume or Skulk image."""

        public_key = self.config.ssh_public_key_file.expanduser().read_text().strip()
        if not public_key:
            raise ValueError("RunPod SSH public key file is empty")
        payload = self._create_first_available(
            qualification_id=qualification_id, public_key=public_key
        )
        pod_id = payload.get("id")
        cost = _number(payload.get("cost"))
        if not isinstance(pod_id, str):
            raise RuntimeError("RunPod create response omitted pod id")
        if cost is None:
            # Once the provider returns an id, the pod may already be billing.
            # Preserve fail-closed cost validation without orphaning that pod.
            self.terminate_and_confirm(pod_id)
            raise RuntimeError("RunPod create response omitted hourly cost")
        lease = RunPodLease(pod_id=pod_id, hourly_cost_usd=cost)
        if cost > self.config.maximum_hourly_cost_usd:
            self.terminate_and_confirm(pod_id)
            raise RuntimeError(
                "RunPod hourly cost exceeds configured qualification ceiling"
            )
        if self.config.require_no_network_volume and _has_network_volume(payload):
            self.terminate_and_confirm(pod_id)
            raise RuntimeError("RunPod unexpectedly attached a network volume")
        return lease

    def _create_first_available(
        self, *, qualification_id: str, public_key: str
    ) -> dict[str, object]:
        """Create the pod on the first configured GPU type the provider accepts.

        v2 takes a single GPU type per request, where v1 took a list and chose
        by availability. Each type is tried in the configured order. A refused
        request creates no pod, so moving on to the next type cannot orphan one.
        Sending no ``mounts`` gives the pod no persistent or network storage.
        """

        failures: list[str] = []
        for gpu_type in self.config.gpu_type_ids:
            response = self._client.post(
                "/pods",
                json={
                    "name": f"skulk-fresh-{qualification_id[:24]}",
                    "cloud": self.config.cloud_type,
                    "gpu": {"id": gpu_type, "count": 1},
                    "image": self.config.image_name,
                    "disk": self.config.container_disk_gb,
                    "ports": ["22/tcp"],
                    "env": {"QUALIFICATION_SSH_PUBLIC_KEY": public_key},
                    "entrypoint": ["/bin/bash", "-lc"],
                    "cmd": [_sshd_bootstrap_command()],
                },
            )
            if response.status_code in {200, 201}:
                return _object(response.json())
            if response.status_code in {401, 403}:
                response.raise_for_status()
            failures.append(f"{gpu_type}: HTTP {response.status_code}")
        raise RuntimeError(
            "RunPod refused every configured GPU type: " + "; ".join(failures)
        )

    def wait_for_ssh(self, pod_id: str) -> RunPodSshEndpoint:
        """Wait until the clean pod actually accepts SSH on its mapped port.

        The provider reports RUNNING and publishes the port mapping as soon as
        the container starts, but the bootstrap still has to install and launch
        sshd. Returning on the provider record alone hands the controller an
        endpoint that refuses the connection, so readiness is confirmed against
        a real SSH banner rather than provider metadata.
        """

        deadline = time.monotonic() + self.config.readiness_timeout_s
        while time.monotonic() < deadline:
            payload = self.get(pod_id)
            host, port = _public_ssh_port(payload)
            if (
                payload.get("status") == "RUNNING"
                and isinstance(host, str)
                and host
                and port is not None
                and _ssh_banner_ready(host, port)
            ):
                return RunPodSshEndpoint(host=host, port=port)
            time.sleep(self.config.poll_interval_s)
        raise TimeoutError("RunPod did not expose SSH before the readiness deadline")

    def get(self, pod_id: str) -> dict[str, object]:
        """Return the current provider record for one qualification pod."""

        response = self._client.get(f"/pods/{pod_id}")
        response.raise_for_status()
        return _object(response.json())

    def terminate_and_confirm(self, pod_id: str) -> None:
        """Delete a pod and poll until the provider confirms it no longer exists."""

        response = self._client.delete(f"/pods/{pod_id}")
        if response.status_code not in {204, 404}:
            response.raise_for_status()
        deadline = time.monotonic() + max(60.0, self.config.readiness_timeout_s)
        while time.monotonic() < deadline:
            probe = self._client.get(f"/pods/{pod_id}")
            if probe.status_code == 404:
                return
            if probe.status_code >= 400:
                probe.raise_for_status()
            # v2 defines TERMINATED as "permanently deleted".
            if _object(probe.json()).get("status") == "TERMINATED":
                return
            time.sleep(self.config.poll_interval_s)
        raise TimeoutError("RunPod still existed after the teardown deadline")


def _ssh_banner_ready(host: str, port: int, *, timeout_s: float = 5.0) -> bool:
    """Return whether an SSH server is answering on *host*:*port*.

    A refused connection, a timeout, or a proxy that accepts the TCP session
    without producing an ``SSH-`` identification string all mean the pod is
    still booting, not that qualification should fail.
    """

    try:
        with socket.create_connection((host, port), timeout=timeout_s) as connection:
            connection.settimeout(timeout_s)
            return connection.recv(4).startswith(b"SSH-")
    except OSError:
        return False


def _sshd_bootstrap_command() -> str:
    """Return a neutral-container bootstrap that only enables SSH control."""

    return (
        "set -e; "
        "apt-get update -qq; "
        "DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
        "openssh-server ca-certificates curl git; "
        "curl -fsSL https://deb.nodesource.com/setup_22.x | bash -; "
        "DEBIAN_FRONTEND=noninteractive apt-get install -y -qq nodejs; "
        "mkdir -p /run/sshd /root/.ssh; "
        'printf "%s\\n" "$QUALIFICATION_SSH_PUBLIC_KEY" '
        "> /root/.ssh/authorized_keys; "
        "chmod 700 /root/.ssh; chmod 600 /root/.ssh/authorized_keys; "
        "exec /usr/sbin/sshd -D -e"
    )


def _public_ssh_port(payload: dict[str, object]) -> tuple[str | None, int | None]:
    """Return the public address and port that map to the pod's port 22.

    v2 lists live mappings in ``runtime.ports`` as ``{private, public, type,
    ip}``; ``runtime`` is null until the pod is RUNNING.
    """

    runtime = payload.get("runtime")
    ports = runtime.get("ports") if isinstance(runtime, dict) else None
    if not isinstance(ports, list):
        return None, None
    for entry in ports:
        if not isinstance(entry, dict):
            continue
        if _integer(entry.get("private")) != 22 or entry.get("type") != "tcp":
            continue
        host = entry.get("ip")
        return (host if isinstance(host, str) and host else None), _integer(
            entry.get("public")
        )
    return None, None


def _has_network_volume(payload: dict[str, object]) -> bool:
    """Return whether the provider attached a network volume (``mounts.network``)."""

    mounts = payload.get("mounts")
    network = mounts.get("network") if isinstance(mounts, dict) else None
    return bool(network)


def _object(value: object) -> dict[str, object]:
    """Validate a JSON object without allowing Any to spread."""

    if not isinstance(value, dict):
        raise TypeError("expected RunPod API to return an object")
    return {str(key): item for key, item in value.items()}


def _number(value: object) -> float | None:
    """Parse a provider numeric field."""

    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _integer(value: object) -> int | None:
    """Parse a provider port mapping."""

    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None
