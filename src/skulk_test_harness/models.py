"""Typed configuration and report models for the Skulk harness."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PlacementStrategy = Literal["minimum", "single", "exact"]
ShardingMode = Literal["Pipeline", "Tensor"]
InstanceMeta = Literal["MlxRing", "MlxJaccl", "LlamaRpc"]
AudioResponseFormat = Literal["mp3", "wav", "flac", "ogg", "opus"]
TranscriptionResponseFormat = Literal[
    "json", "text", "verbose_json", "srt", "vtt", "ndjson"
]
OwnerTopology = Literal["any", "local_remote"]
SpeechOwnerTopology = OwnerTopology
TestKind = Literal[
    "chat",
    "code",
    "artifact",
    "tool",
    "cancel",
    "concurrent",
    "error",
    "embedding",
    "audio_speech",
    "audio_speech_streaming",
    "audio_speech_pressure",
    "audio_voices",
    "audio_transcription",
    "audio_translation",
    "audio_transcription_streaming",
    "realtime_transcription",
    "realtime_conversation",
    "fabric_speech_chain",
    "speech_roundtrip",
    "speech_translation_roundtrip",
    "speech_reference_roundtrip",
    "vision_data_plane",
    "image_generation",
    "image_edit",
]
# Kinds that run as one plain streamed chat request, with no runner of their own.
ORDINARY_TEXT_KINDS: frozenset[str] = frozenset({"chat", "code", "artifact", "tool"})
RunMode = Literal["plan", "execute"]
IssueSeverity = Literal["info", "warning", "error"]
FreshInstallProfile = Literal["candidate", "shipping"]
FreshInstallPlatform = Literal["apple", "amd", "nvidia", "mixed"]
FreshInstallTargetKind = Literal["physical", "runpod"]
ServiceManager = Literal["launchd", "systemd", "command"]
FreshInstallStageStatus = Literal["pending", "running", "passed", "failed", "skipped"]
DataTransport = Literal["zenoh", "gossipsub"]
# ``absent`` is retained for separate, explicit ``--headless`` experiments.
# Release qualification itself runs the default installer command, so every
# eligible target is required to serve the dashboard.
DashboardContract = Literal["required", "absent"]


class HarnessBaseModel(BaseModel):
    """Base model with strict extra-field handling for harness config."""

    model_config = ConfigDict(extra="forbid")


class ClusterNode(HarnessBaseModel):
    """SSH-reachable control surface for one physical cluster node.

    The harness uses this to crash and relaunch a node's skulk process during
    the stability suites (failover/churn). It is intentionally separate from the
    libp2p node identity: ``ssh_host`` is an SSH alias/hostname, while the live
    libp2p ``node_id`` is ephemeral and discovered from cluster state at runtime.
    """

    ssh_host: str = Field(
        description="SSH host or alias used to reach this node (passed to `ssh`)."
    )
    repo_path: str | None = Field(
        default=None,
        description=(
            "Backward-compatible Skulk checkout path used to build a default "
            "relaunch command when relaunch_command is not set."
        ),
    )
    kill_command: str | None = Field(
        default=None,
        description="Optional shell command used to stop Skulk on this node.",
    )
    relaunch_command: str | None = Field(
        default=None,
        description="Optional shell command used to relaunch Skulk on this node.",
    )


class FleetMachine(HarnessBaseModel):
    """One machine that ``fleet run`` can lease."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    memory_gb: float = Field(
        gt=0,
        description=(
            "Memory that test jobs may share on this machine. Test leases are "
            "admitted while the sum of what they declare stays within it."
        ),
    )
    critical: bool = Field(
        default=False,
        description=(
            "Whether the whole cluster depends on this machine, for example "
            "because it holds the model store. An exclusive lease that includes "
            "it must cover every machine."
        ),
    )


class MachineLeases(HarnessBaseModel):
    """Config for per-machine leases that last as long as one running job.

    Every operator must use the same machines, memory sizes and segment map:
    each harness decides from its own copy of this section.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    machines: dict[str, FleetMachine] = Field(
        min_length=1,
        description="Every machine that can be leased, by name.",
    )
    branch: str = Field(
        default="fleet-leases",
        min_length=1,
        description=(
            "Branch of the coordination repo that holds only the lease record. "
            "Created on first use and rewritten by check-ins, so it must not be "
            "a branch that carries anything else."
        ),
    )
    legacy_segments: dict[str, tuple[str, ...]] = Field(
        default_factory=dict,
        description=(
            "Which machines each `fleet acquire --segment` lease covers. A "
            "segment not listed here counts as covering every machine."
        ),
    )
    owner: bool = Field(
        default=False,
        description=(
            "Set only in the human owner's own config: allows `fleet reserve`. "
            "A convention between cooperating operators, not access control."
        ),
    )

    @model_validator(mode="after")
    def _names_are_usable(self) -> MachineLeases:
        for name in self.machines:
            if name == "all" or "," in name or name != name.strip() or not name:
                raise ValueError(f"{name!r} cannot be used as a machine name")
        for segment, names in self.legacy_segments.items():
            unknown = sorted(set(names) - set(self.machines))
            if unknown:
                raise ValueError(
                    f"legacy segment {segment!r} names unknown machines: {unknown}"
                )
        return self

    def segment_machines(self, segment: str) -> frozenset[str]:
        """Machines a legacy segment lease covers; all of them when unlisted."""

        return frozenset(self.legacy_segments.get(segment, tuple(self.machines)))


class FleetLock(HarnessBaseModel):
    """Config for the git-backed fleet lease (exclusive shared-fleet access).

    When two agents work the same codebase and both deploy branches to one
    shared test fleet, two end-to-end runs at once corrupt each other because
    Skulk does not support mixed-version clusters. The fleet lease is a mutex
    over the fleet, backed by a small JSON file in a shared git repo: acquiring
    means committing a claim and pushing, and a rejected non-fast-forward push
    means another agent won the race.

    This section is optional. With no ``fleet_lock`` config the lease is disabled
    and every fleet-lock operation is a no-op, so community users of the public
    harness are unaffected.
    """

    remote: str = Field(
        description=(
            "Git remote URL of the coordination repo that holds the lock file "
            "(e.g. the private foxlight-docs repo). The harness clones it into "
            "cache_dir and pushes lock updates to it."
        )
    )
    holder: str = Field(
        description=(
            "This agent's stable name (e.g. 'claude' or 'codex'). Identifies who "
            "holds the fleet so the other agent's runs are refused, and so only "
            "the holder can extend or release without --force."
        )
    )
    branch: str = Field(
        default="main",
        description="Branch in the coordination repo that carries the lock file.",
    )
    path: str = Field(
        default="coordination/fleet-lock.json",
        description="Path to the lock JSON within the coordination repo.",
    )
    default_ttl_s: float = Field(
        default=1800.0,
        gt=0,
        description=(
            "Default lease lifetime in seconds. A lock past its expiry is treated "
            "as free, so a crashed run that never releases cannot wedge the fleet. "
            "Long batteries should extend the lease to stay live."
        ),
    )
    cache_dir: Path | None = Field(
        default=None,
        description=(
            "Local directory for the coordination-repo clone. Defaults to "
            "~/.cache/skulk-test-harness/fleet-lock when unset."
        ),
    )
    machine_leases: MachineLeases | None = Field(
        default=None,
        description=(
            "Optional per-machine leases used by `fleet run`. Without this "
            "section only the older whole-fleet and segment leases exist."
        ),
    )

    @model_validator(mode="after")
    def _lease_branch_is_separate(self) -> FleetLock:
        leases = self.machine_leases
        if leases is not None and leases.branch == self.branch:
            raise ValueError(
                "machine_leases.branch must differ from fleet_lock.branch: the "
                "lease branch is rewritten and may hold nothing else"
            )
        return self


class ServedEngineContract(HarnessBaseModel):
    """Release-blocking runtime contract for a served text engine.

    Static backend detection is not enough: a fresh node can advertise
    ``llama_server`` while launching it in serial mode. This contract verifies
    the effective child-process flags and then proves requests overlap through
    Skulk's own performance-envelope observations.
    """

    backend: str = Field(
        min_length=1,
        description=(
            "Resolved runtime backend tag expected in performance evidence, "
            "such as llama_server-vulkan or llama_server-cuda."
        ),
    )
    parallel: int = Field(
        default=16,
        ge=2,
        description="Exact shipped llama-server parallel-slot count.",
    )
    kv_unified: bool = Field(
        default=True,
        description="Whether the shipped runner must enable unified KV storage.",
    )
    probe_concurrency: int = Field(
        default=4,
        ge=2,
        description="Safe concurrent request count used to prove live overlap.",
    )


class DashboardAudioContract(HarnessBaseModel):
    """Audio models used to prove the fresh dashboard's real speech controls."""

    speech_synthesis_model: str = Field(
        min_length=1,
        description=(
            "TTS model found, downloaded, launched, and exercised through the "
            "dashboard's Speak draft control."
        ),
    )
    transcription_model: str = Field(
        min_length=1,
        description=(
            "STT model found, downloaded, launched, and exercised through the "
            "dashboard's browser-recording control."
        ),
    )
    expected_voice: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Stable voice identifier that every dashboard TTS segment must send."
        ),
    )
    expected_language: str = Field(
        default="English",
        min_length=1,
        description=(
            "Model-language value derived from the dashboard locale and required "
            "on every dashboard TTS request."
        ),
    )


class FreshInstallTarget(HarnessBaseModel):
    """One explicitly eligible target for destructive fresh-install qualification.

    Inventory is opt-in: only entries with ``eligible=true`` can be selected.
    This keeps incidental nodes that appear in the Skulk fabric out of the
    qualification lifecycle.
    """

    kind: FreshInstallTargetKind
    platform: FreshInstallPlatform
    hardware_class: str = Field(
        min_length=1,
        description="Stable public hardware class, not a private node name.",
    )
    eligible: bool = Field(
        default=False,
        description="Explicit opt-in required before this target can be selected.",
    )
    exclusion_reason: str | None = Field(
        default=None,
        description="Operator-facing reason an ineligible target is excluded.",
    )
    ssh_host: str | None = Field(
        default=None,
        description="SSH alias used only by the local controller for physical targets.",
    )
    ssh_user: str | None = Field(
        default=None,
        description="Optional SSH username for a physical target.",
    )
    ssh_port: int = Field(
        default=22,
        ge=1,
        le=65535,
        description="SSH port for a physical target.",
    )
    ssh_identity_file: Path | None = Field(
        default=None,
        description="Optional private-key path. Never copied into reports.",
    )
    accept_unknown_host_key: bool = Field(
        default=False,
        description=(
            "Trust an unknown SSH host key on first contact. Only ever set for "
            "an ephemeral provider-created pod, whose host key is generated at "
            "boot and cannot be known in advance. Inventory targets leave this "
            "false so a changed host key on real hardware still fails loudly."
        ),
    )
    service_manager: ServiceManager = Field(
        default="command",
        description="How the pre-existing Skulk service is controlled.",
    )
    service_stop_command: str | None = Field(
        default=None,
        description="Command that stops only the selected target's existing Skulk.",
    )
    service_start_command: str | None = Field(
        default=None,
        description="Command that restores only the selected target's existing Skulk.",
    )
    service_status_command: str | None = Field(
        default=None,
        description="Optional command used to capture and verify service status.",
    )
    isolation_enter_command: str | None = Field(
        default=None,
        description=(
            "Target-local command that blocks only Skulk discovery/fabric traffic "
            "while preserving SSH, forcing the temporary install to remain one node."
        ),
    )
    isolation_exit_command: str | None = Field(
        default=None,
        description=(
            "Command that reverses isolation before restoring the original service."
        ),
    )
    runtime_isolation_prefix: str | None = Field(
        default=None,
        description=(
            "Optional infrastructure-only process wrapper placed before the "
            "literal installer-printed runtime command. It may enforce target "
            "network isolation but must not add Skulk flags or environment "
            "overrides."
        ),
    )
    whole_fleet_member: bool = Field(
        default=False,
        description=(
            "Whether this physical target is controlled only as part of a "
            "physical_fleets entry and therefore runs with normal networking."
        ),
    )
    original_checkout: str | None = Field(
        default=None,
        description="Existing Skulk checkout inspected during snapshot and restoration.",
    )
    original_config_paths: list[str] = Field(
        default_factory=list,
        description="Existing configuration paths whose hashes must survive unchanged.",
    )
    expected_backends: list[str] = Field(
        min_length=1,
        description="Backends that the clean install must detect.",
    )
    expected_data_transport: DataTransport = Field(
        default="zenoh",
        description="DATA transport shipped for this platform.",
    )
    served_engine_contract: ServedEngineContract | None = Field(
        default=None,
        description=(
            "Optional release-blocking child-process and live-concurrency "
            "contract for a served text backend."
        ),
    )
    vision_contract: Literal["positive", "unavailable"] = Field(
        description="Required vision behavior; never converted into an adaptive skip.",
    )
    dashboard_contract: DashboardContract = Field(
        default="required",
        description=(
            "Whether the web UI must be served. Every eligible default-install "
            "release target must use 'required'; 'absent' is reserved for "
            "separate, explicitly headless experiments."
        ),
    )
    text_models: list[str] = Field(
        default_factory=list,
        description="Models qualified through text chat.",
    )
    vision_models: list[str] = Field(
        default_factory=list,
        description="Models qualified with exact hidden-code image assertions.",
    )
    dashboard_audio: DashboardAudioContract | None = Field(
        default=None,
        description=(
            "Optional release-blocking TTS and STT dashboard journey. Omit on "
            "platforms whose shipped backend contract does not include speech."
        ),
    )

    @model_validator(mode="after")
    def _validate_control_surface(self) -> "FreshInstallTarget":
        """Require the control surface implied by the target kind and contract."""

        if self.eligible and self.exclusion_reason:
            raise ValueError("eligible targets cannot declare exclusion_reason")
        if self.eligible and self.dashboard_contract != "required":
            raise ValueError(
                "eligible release qualification targets must require the dashboard"
            )
        if self.kind == "physical":
            if not self.ssh_host:
                raise ValueError("physical targets require ssh_host")
            if not self.service_stop_command or not self.service_start_command:
                raise ValueError(
                    "physical targets require service_stop_command and "
                    "service_start_command"
                )
            if (
                self.eligible
                and self.service_manager in {"launchd", "systemd"}
                and not any(
                    PurePosixPath(config_path).name == "skulk.env"
                    for config_path in self.original_config_paths
                )
            ):
                raise ValueError(
                    "eligible launchd/systemd targets must include skulk.env in "
                    "original_config_paths so recovery can suppress auto-update "
                    "and restore the archived bytes"
                )
            if bool(self.isolation_enter_command) != bool(self.isolation_exit_command):
                raise ValueError(
                    "physical target isolation commands must be supplied as a pair"
                )
            if not self.whole_fleet_member and (
                not self.isolation_enter_command or not self.isolation_exit_command
            ):
                raise ValueError(
                    "physical targets require reversible Skulk-network isolation "
                    "commands unless whole_fleet_member=true"
                )
            if self.whole_fleet_member and self.runtime_isolation_prefix:
                raise ValueError(
                    "whole-fleet members cannot declare runtime isolation prefixes"
                )
            if self.platform == "mixed":
                raise ValueError("individual fresh-install targets cannot be mixed")
        if self.kind == "runpod" and self.platform != "nvidia":
            raise ValueError("runpod targets must use platform='nvidia'")
        if self.vision_contract == "positive" and not self.vision_models:
            raise ValueError("positive vision targets require vision_models")
        if self.vision_contract == "unavailable" and self.vision_models:
            raise ValueError("vision-unavailable targets cannot list vision_models")
        if (
            self.dashboard_audio is not None
            and "mlx_audio" not in self.expected_backends
        ):
            raise ValueError("dashboard_audio requires mlx_audio in expected_backends")
        if self.dashboard_audio is not None and self.dashboard_contract != "required":
            raise ValueError("dashboard_audio requires dashboard_contract='required'")
        if (
            self.served_engine_contract is not None
            and self.served_engine_contract.backend not in self.expected_backends
        ):
            raise ValueError(
                "served_engine_contract backend must be listed in expected_backends"
            )
        if self.runtime_isolation_prefix and "SKULK_" in self.runtime_isolation_prefix:
            raise ValueError(
                "runtime_isolation_prefix cannot add Skulk environment overrides"
            )
        return self


class FreshInstallPhysicalFleet(HarnessBaseModel):
    """A real multi-node hardware topology qualified as one fresh installation."""

    hardware_class: str = Field(
        min_length=1,
        description="Public description of the complete physical topology.",
    )
    eligible: bool = Field(
        default=False,
        description="Explicit opt-in required before the fleet can be selected.",
    )
    exclusion_reason: str | None = Field(
        default=None,
        description="Operator-facing reason an ineligible fleet is excluded.",
    )
    member_targets: list[str] = Field(
        min_length=2,
        description="Physical target inventory keys installed and restored together.",
    )
    entrypoint_target: str = Field(
        min_length=1,
        description="Member whose dashboard and API drive user-journey qualification.",
    )
    e2e_entrypoint_target: str | None = Field(
        default=None,
        description=(
            "Optional member whose fresh API and model store drive the complete "
            "E2E battery; defaults to entrypoint_target."
        ),
    )
    qualification_targets: list[str] = Field(
        min_length=1,
        description=(
            "Members whose platform model contracts compose the fleet matrix. "
            "Other members still install, join, and contribute backend capacity."
        ),
    )
    e2e_battery_script: Path = Field(
        default=Path("examples/foxlight/run_e2e_battery.sh"),
        description=(
            "Repository-relative full E2E battery executed while the freshly "
            "installed fleet is still live."
        ),
    )
    e2e_battery_timeout_s: float = Field(
        default=86400.0,
        gt=0,
        description="Hard wall-clock limit for the complete fresh-fleet battery.",
    )
    original_segments: list[list[str]] | None = Field(
        default=None,
        description=(
            "How the members are grouped into separate live clusters before the "
            "run, when they are not one cluster (for example two development "
            "segments). Each group must list members exactly once. The original "
            "services are checked and restored per group; the fresh install "
            "still joins every member into one cluster. Omitted means all members "
            "form one original cluster."
        ),
    )
    model_store_target: str | None = Field(
        default=None,
        description=(
            "Member that hosts the fresh fleet's model store. Before first start "
            "every member's installer-written skulk.yaml names it as the shared "
            "store host, as that file's own comment tells an operator to do. "
            "Omitted keeps the installer default, where the fleet converges on "
            "the elected master's store wherever that lands."
        ),
    )
    model_store_address: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Address the other members use to reach model_store_target's store "
            "listener. Required with model_store_target."
        ),
    )
    allow_running_models: bool = Field(
        default=False,
        description=(
            "Start even though the original fleet is serving models. Stopping the "
            "original services stops them, and Skulk's restart recovery brings "
            "them back when the services are restored. The report records each "
            "segment's running instance count. Off by default: an operator must "
            "opt in to interrupting live work."
        ),
    )

    @model_validator(mode="after")
    def _validate_members(self) -> "FreshInstallPhysicalFleet":
        """Require a stable, unambiguous member and contract selection."""

        if self.eligible and self.exclusion_reason:
            raise ValueError("eligible physical fleets cannot declare exclusion_reason")
        if len(set(self.member_targets)) != len(self.member_targets):
            raise ValueError("physical fleet member_targets must be unique")
        if self.entrypoint_target not in self.member_targets:
            raise ValueError("physical fleet entrypoint_target must be a member")
        if (
            self.e2e_entrypoint_target is not None
            and self.e2e_entrypoint_target not in self.member_targets
        ):
            raise ValueError("physical fleet e2e_entrypoint_target must be a member")
        if not set(self.qualification_targets).issubset(self.member_targets):
            raise ValueError("physical fleet qualification_targets must be members")
        if len(set(self.qualification_targets)) != len(self.qualification_targets):
            raise ValueError("physical fleet qualification_targets must be unique")
        if (self.model_store_target is None) != (self.model_store_address is None):
            raise ValueError(
                "physical fleet model_store_target and model_store_address go together"
            )
        if (
            self.model_store_target is not None
            and self.model_store_target not in self.member_targets
        ):
            raise ValueError("physical fleet model_store_target must be a member")
        if self.original_segments is not None:
            grouped = [name for segment in self.original_segments for name in segment]
            if any(not segment for segment in self.original_segments):
                raise ValueError("physical fleet original_segments cannot be empty")
            if sorted(grouped) != sorted(self.member_targets):
                raise ValueError(
                    "physical fleet original_segments must list every member exactly once"
                )
        return self


class RunPodFreshInstallConfig(HarnessBaseModel):
    """Clean ephemeral RunPod provisioning policy.

    Credentials are read from environment or local files and are never included
    in qualification reports.
    """

    api_key_environment: str = Field(
        default="RUNPOD_API_KEY",
        description="Environment variable containing the RunPod API key.",
    )
    ssh_public_key_file: Path = Field(
        description="Public SSH key injected into the ephemeral pod.",
    )
    ssh_private_key_file: Path = Field(
        description="Controller private key used for the pod; never reported.",
    )
    image_name: str = Field(
        description="Neutral CUDA plus Node base image; never a Skulk image.",
    )
    gpu_type_ids: list[str] = Field(
        min_length=1,
        description="Acceptable RunPod GPU type identifiers.",
    )
    cloud_type: Literal["SECURE", "COMMUNITY"] = "SECURE"
    container_disk_gb: int = Field(default=80, ge=40)
    maximum_hourly_cost_usd: float = Field(default=4.0, gt=0)
    maximum_runtime_s: float = Field(default=10800.0, gt=0)
    poll_interval_s: float = Field(default=5.0, gt=0)
    readiness_timeout_s: float = Field(default=900.0, gt=0)
    require_no_network_volume: bool = True

    @model_validator(mode="after")
    def _reject_product_image(self) -> "RunPodFreshInstallConfig":
        """Keep qualification on a neutral base image, never a Skulk image."""

        if "skulk" in self.image_name.lower():
            raise ValueError("RunPod fresh qualification cannot use a Skulk image")
        return self


class FreshInstallConfig(HarnessBaseModel):
    """Fresh-install qualification lifecycle and inventory."""

    required_platforms: list[FreshInstallPlatform] = Field(
        default_factory=lambda: ["apple", "amd", "nvidia"],
        min_length=1,
        description=(
            "Platforms that must be represented when qualifying the complete "
            "candidate or shipping release matrix."
        ),
    )
    targets: dict[str, FreshInstallTarget] = Field(
        default_factory=dict,
        description="Named inventory. Selection considers only eligible entries.",
    )
    physical_fleets: dict[str, FreshInstallPhysicalFleet] = Field(
        default_factory=dict,
        description=(
            "Named physical topologies installed and qualified as complete fleets."
        ),
    )
    snapshot_root: Path = Field(
        default=Path("fresh-install-snapshots"),
        description="Controller-side private recovery archive root.",
    )
    snapshot_retention_days: int = Field(default=30, ge=1)
    lease_ttl_s: float = Field(default=3600.0, gt=0)
    lease_heartbeat_s: float | None = Field(
        default=None,
        gt=0,
        description="Defaults to one third of lease_ttl_s.",
    )
    emergency_lease_ttl_s: float = Field(default=21600.0, gt=0)
    installer_url: str = Field(
        default=(
            "https://raw.githubusercontent.com/"
            "Foxlight-Foundation/Skulk/{ref}/install.sh"
        ),
        description="Installer URL template. Candidate replaces ref with the SHA.",
    )
    shipping_installer_ref: str = "main"
    remote_port: int = Field(default=52415, ge=1, le=65535)
    readiness_timeout_s: float = Field(default=600.0, gt=0)
    runtime_contract_stability_s: float = Field(
        default=30.0,
        gt=0,
        description=(
            "Continuous duration for which the fresh runtime must retain its "
            "declared topology and shipped backend, transport, commit, and "
            "dashboard contract before model qualification begins."
        ),
    )
    model_ready_timeout_s: float = Field(default=7200.0, gt=0)
    poll_interval_s: float = Field(default=2.0, gt=0)
    runpod: RunPodFreshInstallConfig | None = None

    @model_validator(mode="after")
    def _validate_heartbeat(self) -> "FreshInstallConfig":
        """Keep the configured heartbeat inside the one-third-TTL safety bound."""

        heartbeat = self.lease_heartbeat_s or self.lease_ttl_s / 3
        if heartbeat > self.lease_ttl_s / 3:
            raise ValueError(
                "lease_heartbeat_s must not exceed one third of lease_ttl_s"
            )
        for fleet_name, fleet in self.physical_fleets.items():
            unknown = set(fleet.member_targets) - self.targets.keys()
            if unknown:
                raise ValueError(
                    f"physical fleet {fleet_name!r} references unknown target(s): "
                    f"{sorted(unknown)}"
                )
            for target_name in fleet.member_targets:
                target = self.targets[target_name]
                if target.kind != "physical":
                    raise ValueError(
                        f"physical fleet {fleet_name!r} member {target_name!r} "
                        "is not physical"
                    )
                if fleet.eligible and not target.eligible:
                    raise ValueError(
                        f"physical fleet {fleet_name!r} member {target_name!r} "
                        "is not eligible"
                    )
                if not target.whole_fleet_member:
                    raise ValueError(
                        f"physical fleet {fleet_name!r} member {target_name!r} "
                        "must declare whole_fleet_member=true"
                    )
        return self

    @property
    def resolved_lease_heartbeat_s(self) -> float:
        """Return the explicit heartbeat or the one-third-TTL default."""

        return self.lease_heartbeat_s or self.lease_ttl_s / 3

    def eligible_targets(
        self, requested: list[str] | None = None
    ) -> list[tuple[str, FreshInstallTarget]]:
        """Select only explicitly eligible targets, preserving inventory order."""

        requested_names = set(requested or ())
        unknown = requested_names - self.targets.keys()
        if unknown:
            raise ValueError(f"unknown fresh-install target(s): {sorted(unknown)}")
        selected: list[tuple[str, FreshInstallTarget]] = []
        for name, target in self.targets.items():
            if requested_names and name not in requested_names:
                continue
            if target.eligible:
                selected.append((name, target))
        if requested_names and len(selected) != len(requested_names):
            excluded = sorted(requested_names - {name for name, _ in selected})
            raise ValueError(f"fresh-install target(s) are not eligible: {excluded}")
        return selected

    def eligible_physical_fleets(
        self, requested: list[str] | None = None
    ) -> list[tuple[str, FreshInstallPhysicalFleet]]:
        """Select explicitly eligible physical topologies in inventory order."""

        requested_names = set(requested or ())
        unknown = requested_names - self.physical_fleets.keys()
        if unknown:
            raise ValueError(
                f"unknown fresh-install physical fleet(s): {sorted(unknown)}"
            )
        selected: list[tuple[str, FreshInstallPhysicalFleet]] = []
        for name, fleet in self.physical_fleets.items():
            if requested_names and name not in requested_names:
                continue
            if fleet.eligible:
                selected.append((name, fleet))
        if requested_names and len(selected) != len(requested_names):
            excluded = sorted(requested_names - {name for name, _ in selected})
            raise ValueError(
                f"fresh-install physical fleet(s) are not eligible: {excluded}"
            )
        return selected

    def physical_fleet_targets(
        self, fleet: FreshInstallPhysicalFleet
    ) -> list[tuple[str, FreshInstallTarget]]:
        """Resolve a validated physical fleet to its ordered target inventory."""

        return [(name, self.targets[name]) for name in fleet.member_targets]

    def physical_fleet_contract_targets(
        self, fleet: FreshInstallPhysicalFleet
    ) -> list[tuple[str, FreshInstallTarget]]:
        """Resolve the member contracts exercised by a physical fleet."""

        return [(name, self.targets[name]) for name in fleet.qualification_targets]

    def assert_complete_release_matrix(
        self,
        selected: list[tuple[str, FreshInstallTarget]],
        physical_fleets: list[tuple[str, FreshInstallPhysicalFleet]] | None = None,
    ) -> None:
        """Require every configured release-blocking platform."""

        selected_platforms = {target.platform for _name, target in selected}
        for _fleet_name, fleet in physical_fleets or []:
            selected_platforms.update(
                self.targets[target_name].platform
                for target_name in fleet.qualification_targets
            )
        missing = sorted(set(self.required_platforms) - selected_platforms)
        if missing:
            raise ValueError(
                f"release matrix is missing eligible platform(s): {missing}"
            )


class HarnessConfig(HarnessBaseModel):
    """Top-level local coordinator settings."""

    api_base_url: str = "http://localhost:52415"
    request_timeout_s: float = 30.0
    generation_timeout_s: float = 1800.0
    stream_read_timeout_s: float = Field(
        default=120.0,
        gt=0,
        description=(
            "Maximum seconds to wait for the next streaming response byte before "
            "treating the request as stalled. This is intentionally separate "
            "from generation_timeout_s, which bounds long healthy generations."
        ),
    )
    placement_ready_timeout_s: float = 1800.0
    placement_ready_total_timeout_s: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Hard wall-clock ceiling on one model's ENTIRE readiness wait, "
            "counted from the first placement appearing and spanning every "
            "re-anchored replacement instance. Each replacement still gets a "
            "fresh placement_ready_timeout_s allowance, but placement churn "
            "(the cluster re-placing over and over) would otherwise extend the "
            "wait without bound. Unset (the default) derives the ceiling as "
            "2 * placement_ready_timeout_s + placement_appearance_timeout_s: "
            "a full allowance for the original placement, a full allowance for "
            "one replacement, and one appearance window for the gap between "
            "them. Hitting the ceiling fails the wait loudly with "
            "unavailable_reason 'churn'."
        ),
    )
    placement_appearance_timeout_s: float = Field(
        default=300.0,
        gt=0,
        description=(
            "Maximum seconds to wait for a newly requested placement to appear "
            "in cluster state. Runner readiness can still take "
            "placement_ready_timeout_s, but a placement that never appears is a "
            "refusal/give-up signal. Keep this long enough for large cached "
            "models to surface under placement/teardown contention."
        ),
    )
    store_download_timeout_s: float = 14400.0
    store_delete_timeout_s: float = Field(
        default=30.0,
        gt=0,
        description=(
            "Maximum seconds to spend on best-effort staged-model eviction. "
            "Eviction is hygiene, not correctness, so it must not wedge a run."
        ),
    )
    poll_interval_s: float = 2.0
    preview_settle_attempts: int = Field(
        default=8,
        ge=1,
        description=(
            "How many times to re-request placement previews when none are yet "
            "viable, polling at poll_interval_s. Bridges the transient where a "
            "just-torn-down instance's freed memory has not yet reflected in "
            "gossiped telemetry (the tear-down-then-place matrix loop), which the "
            "cluster clears within a few seconds."
        ),
    )
    output_dir: Path = Path("runs")
    fresh_install_report_path: Path | None = Field(
        default=None,
        description=(
            "Private active fresh-install lifecycle report used to stamp E2E "
            "fingerprints. Only the qualification orchestrator should set it."
        ),
    )
    model_sets_path: Path = Path("configs/model_sets.yaml")
    test_sets_path: Path = Path("configs/test_sets.yaml")
    required_data_transport: Literal["zenoh", "gossipsub"] | None = Field(
        default=None,
        description=(
            "Optional fleet qualification invariant. Before an executed run, "
            "require every eligible node (or every live node when no eligibility "
            "allowlist is configured) to advertise this resolved DATA transport. "
            "Foxlight's production E2E profile pins this to the transport Skulk "
            "ships by default; generic/community profiles leave it unset."
        ),
    )
    eligible_fleet_nodes: list[str] = Field(
        default_factory=list,
        description=(
            "Optional allowlist of stable friendly node names for configured-fleet "
            "runs. Every listed node must be present, placement previews and live "
            "instances must use only those nodes, and incidental fabric members "
            "are ignored. Empty preserves generic/community behavior."
        ),
    )
    cluster_nodes: dict[str, ClusterNode] = Field(
        default_factory=dict,
        description=(
            "Map of friendly node name to its SSH control surface. Required for "
            "the failover and churn stability suites; keyed by the friendly name "
            "reported in cluster state (nodeIdentities[<nodeId>].friendlyName)."
        ),
    )
    fleet_lock: FleetLock | None = Field(
        default=None,
        description=(
            "Optional git-backed fleet lease for coordinating exclusive access "
            "to a shared test fleet across multiple agents. Disabled (no-op) when "
            "absent, so single-operator use is unaffected."
        ),
    )
    fresh_install: FreshInstallConfig | None = Field(
        default=None,
        description="Opt-in clean-install release qualification configuration.",
    )


class HuggingFaceSeed(HarnessBaseModel):
    """Optional seed that can add a model card from Hugging Face."""

    model_id: str
    reason: str = ""
    require_mlx_community: bool = True


class ModelSelector(HarnessBaseModel):
    """Catalog selector used to expand a model set from Skulk's model list."""

    source: Literal["catalog", "store", "both"] = "catalog"
    family: str | None = None
    id_contains: str | None = None
    id_regex: str | None = None
    tags_any: list[str] = Field(default_factory=list)
    tasks_any: list[str] = Field(default_factory=list)
    capabilities_any: list[str] = Field(default_factory=list)
    served_spec_types_any: list[str] = Field(
        default_factory=list,
        description=(
            "Optional runtime.served_spec_type values to match, such as "
            "draft_mtp, draft_simple, or draft_eagle3."
        ),
    )
    require_audio_streaming: bool = Field(
        default=False,
        description=(
            "When true, select only catalog/store entries whose audio metadata "
            "declares supports_streaming=true."
        ),
    )
    require_audio_realtime: bool = Field(
        default=False,
        description=(
            "When true, select only catalog/store entries whose audio metadata "
            "declares both supports_streaming=true and supports_realtime=true."
        ),
    )
    max_models: int | None = Field(default=None, ge=1)


class ModelSet(HarnessBaseModel):
    """Named collection of explicit model IDs and/or catalog selectors."""

    name: str
    description: str = ""
    models: list[str] = Field(default_factory=list)
    selectors: list[ModelSelector] = Field(default_factory=list)
    huggingface_seeds: list[HuggingFaceSeed] = Field(default_factory=list)


class ModelSetFile(HarnessBaseModel):
    """YAML file containing named model sets."""

    model_sets: dict[str, ModelSet]

    @field_validator("model_sets")
    @classmethod
    def _names_match_keys(cls, value: dict[str, ModelSet]) -> dict[str, ModelSet]:
        for key, model_set in value.items():
            if model_set.name != key:
                raise ValueError(f"model set key {key!r} must match name field")
        return value


class SuccessCriteria(HarnessBaseModel):
    """Heuristic output checks for one prompt-style test."""

    min_chars: int = Field(default=1, ge=0)
    min_code_block_chars: int = Field(default=0, ge=0)
    min_list_items: int = Field(
        default=0,
        ge=0,
        description=(
            "When > 0, require at least this many structured list items. "
            "Accepts Markdown bullets, common unicode bullets/dashes, and "
            "numbered/lettered list markers so the test checks structure instead "
            "of one exact glyph."
        ),
    )
    min_generated_chars: int = Field(
        default=0,
        ge=0,
        description=(
            "When > 0, require at least this many characters across visible "
            "content plus separated reasoning. Use for reasoning-model gates "
            "where a healthy response may be entirely in reasoning_content."
        ),
    )
    min_tool_calls: int = Field(default=0, ge=0)
    in_order_integers: int = Field(
        default=0,
        ge=0,
        description=(
            "When > 0, assert the integers 1..N this size that appear in the "
            "output arrive in strictly ascending emission order. Catches "
            "token/sub-word transposition (e.g. a data-plane delivery reorder) "
            "that presence-only checks are blind to."
        ),
    )
    required_substrings: list[str] = Field(default_factory=list)
    forbidden_substrings: list[str] = Field(default_factory=list)
    required_regexes: list[str] = Field(default_factory=list)
    expected_tool_calls: list["ExpectedToolCall"] = Field(default_factory=list)
    require_html_artifact: bool = False
    complete_integers: int = Field(
        default=0,
        ge=0,
        description=(
            "When > 0, the integers in the reply must be exactly 1..N, each once "
            "and in order. Stricter than in_order_integers, which cannot see a "
            "number that was skipped or lost on the way."
        ),
    )
    min_code_blocks: int = Field(
        default=0,
        ge=0,
        description=(
            "Minimum number of fenced code blocks. Also requires every block that "
            "was opened to be closed, so a program cut off midway fails."
        ),
    )
    valid_code_languages: list[Literal["python", "json"]] = Field(
        default_factory=list,
        description=(
            "For each language, require at least one fenced block marked with it, "
            "and require all such blocks to parse. The code is never run."
        ),
    )
    python_definitions: list[str] = Field(
        default_factory=list,
        description=(
            "Functions or classes, by name, that the reply's Python blocks must "
            "define between them."
        ),
    )
    required_finish_reasons: list[str] = Field(
        default_factory=list,
        description=(
            "For chat tests, the finish reasons every reply may end with. Use "
            "['stop'] to require a reply that finished on its own: a reply cut "
            "off by an output limit ends with 'length' and fails, and so does a "
            "stream that ends without saying why."
        ),
    )
    min_completion_tokens: int = Field(
        default=0,
        ge=0,
        description=(
            "When > 0, require Skulk to report at least this many generated "
            "tokens for the scored reply. Set it above a suspected output cap to "
            "prove that a long reply really passed it."
        ),
    )
    max_text_gap_s: float | None = Field(
        default=None,
        gt=0,
        description=(
            "For chat tests, the longest allowed pause between two pieces of "
            "streamed text after the first. Catches replies that freeze midway."
        ),
    )
    forbid_repetition_loop: bool = Field(
        default=False,
        description=(
            "For chat tests, fail a reply that gets stuck repeating the same "
            "passage. Leave off for prompts that ask for repetition."
        ),
    )
    require_logprobs: bool = Field(
        default=False,
        description=(
            "When true, assert the stream returned per-token logprobs (i.e. the "
            "test must also set top_logprobs). Verifies the logprobs capability "
            "end-to-end through the API and the serving runner -- the key check "
            "for llama.cpp logprob parity, where a build that cannot serve "
            "logprobs would yield none."
        ),
    )
    min_reasoning_chars: int = Field(
        default=0,
        ge=0,
        description=(
            "When > 0, assert the model emitted at least this many characters of "
            "SEPARATED reasoning (the reasoning_content channel), not just visible "
            "content. Verifies a reasoning model's thinking was parsed into its "
            "own channel rather than swallowed into content or dropped -- the key "
            "check for the Gemma 4 served channel parser, where a regression would "
            "either lose the split or leak the thought text into content."
        ),
    )
    forbid_in_reasoning: bool = Field(
        default=True,
        description=(
            "Also apply forbidden_substrings to the reasoning channel, not only "
            "the visible content. On by default so a forbidden marker that leaks "
            "into reasoning is caught too; the Gemma channel-marker check "
            "(forbidden '<|channel>' / '<channel|>') relies on this to catch a "
            "leak in either channel."
        ),
    )
    min_wall_tps: float | None = Field(
        default=None,
        ge=0,
        description=(
            "When set, assert steady-state decode throughput (wall_tps, tokens / "
            "decode time excluding TTFT) is at least this value. The token "
            "estimate includes visible content and separated reasoning so "
            "reasoning-only generations do not read as zero throughput. A floor "
            "calibrated ABOVE the model's non-speculative decode rate makes a "
            "SILENT speculative/MTP fallback visible. Hardware- and model-specific; "
            "set per benchmark cell for the target node, and keep it conservative."
        ),
    )
    min_audio_bytes: int = Field(
        default=0,
        ge=0,
        description=(
            "For speech synthesis tests, require at least this many encoded "
            "audio bytes. Use this instead of min_chars for binary audio output."
        ),
    )
    max_word_error_rate: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "For speech roundtrip tests, require the STT transcript's word error "
            "rate against the synthesized prompt to be no greater than this value."
        ),
    )
    min_stream_chunks: int = Field(
        default=0,
        ge=0,
        description=(
            "For streaming tests, require at least this many response chunks. "
            "For TTS streaming this is measured from HTTP audio byte chunks."
        ),
    )
    max_first_byte_s: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Optional maximum time to first streamed byte/token in seconds. "
            "Leave unset for cold-load speech tests where model startup dominates."
        ),
    )
    min_stream_span_s: float = Field(
        default=0.0,
        ge=0,
        description=(
            "For streaming tests, require at least this many seconds between the "
            "first and last streamed response chunk. This distinguishes genuine "
            "incremental delivery from a finished response that was merely split "
            "into multiple HTTP chunks."
        ),
    )
    min_transcript_deltas: int = Field(
        default=0,
        ge=0,
        description=(
            "For realtime transcription tests, require at least this many "
            "incremental transcript delta events before the final transcript."
        ),
    )


class ExpectedToolCall(HarnessBaseModel):
    """Tool-call expectation used to score model-emitted function calls."""

    name: str
    required_arguments: list[str] = Field(default_factory=list)
    arguments_contains: dict[str, object] = Field(default_factory=dict)
    argument_substrings: dict[str, str] = Field(default_factory=dict)


class ToolMock(HarnessBaseModel):
    """Static tool result returned by the harness during tool-call round trips."""

    name: str
    content: str


class PromptImage(HarnessBaseModel):
    """OpenAI-style image input attached to a chat prompt."""

    url: str | None = Field(
        default=None,
        description=(
            "Image URL or data URL sent as an OpenAI `image_url` content part."
        ),
    )
    input_path: Path | None = Field(
        default=None,
        description=(
            "Local image fixture encoded as a data URL before the request. "
            "Relative paths resolve from the harness working directory."
        ),
    )
    media_type: str | None = Field(
        default=None,
        description=(
            "Optional MIME type for `input_path`; inferred from its extension "
            "when omitted."
        ),
    )
    detail: Literal["auto", "low", "high"] | None = None

    @model_validator(mode="after")
    def _exactly_one_image_source(self) -> "PromptImage":
        if (self.url is None) == (self.input_path is None):
            raise ValueError("PromptImage requires exactly one of url or input_path")
        if self.media_type is not None and self.input_path is None:
            raise ValueError("PromptImage.media_type requires input_path")
        return self


class PromptTest(HarnessBaseModel):
    """One prompt-style test case."""

    name: str
    kind: TestKind = "chat"
    description: str = ""
    model_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Optional exact model IDs this test applies to. An empty list runs "
            "the test against every model in the selected model set."
        ),
    )
    system: str | None = None
    prompt: str
    max_tokens: int = Field(default=512, ge=1)
    omit_max_tokens: bool = Field(
        default=False,
        description=(
            "Send no output limit at all, so Skulk's own default applies, as it "
            "does for a person using the built-in chat. max_tokens is ignored. "
            "Only for ordinary text tests (chat, code, artifact, tool)."
        ),
    )
    conversation: list[str] = Field(
        default_factory=list,
        description=(
            "Further user messages, sent one at a time after prompt with the "
            "whole conversation so far. Finish reason, first-text, pause and "
            "repetition checks apply to every reply; the other checks apply to "
            "the last one. Only for ordinary text tests without tools."
        ),
    )
    temperature: float | None = Field(default=0.2, ge=0)
    top_p: float | None = Field(default=None, ge=0, le=1)
    enable_thinking: bool | None = None
    reasoning_effort: Literal["none", "low", "medium", "high"] | None = None
    prompt_repetitions: int = Field(
        default=1,
        ge=1,
        description=(
            "Repeat the prompt text before sending it. Used by admission tests "
            "to build oversized requests without embedding huge YAML blobs."
        ),
    )
    images: list[PromptImage] = Field(default_factory=list)
    tools: list[dict[str, object]] = Field(default_factory=list)
    tool_choice: str | dict[str, object] | None = None
    parallel_tool_calls: bool | None = None
    tool_mocks: list[ToolMock] = Field(default_factory=list)
    cancel_after_chunks: int = Field(
        default=0,
        ge=0,
        description=(
            "For `kind: cancel`, close the stream after this many content or "
            "reasoning chunks, then verify a follow-up request still succeeds."
        ),
    )
    concurrency: int = Field(
        default=1,
        ge=1,
        le=256,
        description=(
            "For `kind: concurrent`, the number of simultaneous in-flight "
            "requests (worker threads, each with its own client and connection "
            "pool). This is the batch pressure the placed model sees at once."
        ),
    )
    concurrent_requests_per_worker: int = Field(
        default=1,
        ge=1,
        le=1000,
        description=(
            "For `kind: concurrent`, requests each worker issues sequentially. "
            "Total requests = `concurrency * concurrent_requests_per_worker`; "
            "raising this sustains the load past a single wave so the engine "
            "reaches steady-state batching instead of a transient burst."
        ),
    )
    require_batched_serving: bool = Field(
        default=False,
        description=(
            "For `kind: concurrent`, require every successful request to report "
            "runner-ground-truth `serving_batches=true`; widths above one must "
            "also observe in-flight-at-admission above one. These cells use "
            "Skulk's non-streaming benchmark endpoint, so TTFT is unavailable."
        ),
    )
    throughput_baseline_test: str | None = Field(
        default=None,
        description=(
            "Earlier concurrent test name for same-run aggregate-throughput "
            "comparison. The baseline must precede this test in the test set."
        ),
    )
    min_aggregate_tps_multiplier: float | None = Field(
        default=None,
        ge=1,
        description=(
            "Minimum aggregate tok/s multiplier over `throughput_baseline_test`. "
            "Fails flat-throughput serialization even when every request completes."
        ),
    )
    followup_prompt: str | None = Field(
        default=None,
        description=(
            "Optional health-check prompt for cancellation and expected-error tests."
        ),
    )
    expected_error_statuses: list[int] = Field(
        default_factory=list,
        description=(
            "For `kind: error`, acceptable HTTP status codes. Empty means any "
            "SkulkApiError is acceptable."
        ),
    )
    expected_error_substrings: list[str] = Field(
        default_factory=list,
        description="For `kind: error`, substrings that must appear in the error body.",
    )
    embedding_input: str | list[str] | None = Field(
        default=None,
        description=(
            "For `kind: embedding`, request input. Defaults to `prompt` when unset."
        ),
    )
    expected_embedding_dimensions: int | None = Field(
        default=None,
        ge=1,
        description="For `kind: embedding`, expected vector dimensionality.",
    )
    min_embedding_norm: float = Field(
        default=0.0,
        ge=0,
        description="For `kind: embedding`, minimum L2 norm for every vector.",
    )
    image_size: str = Field(
        default="512x512",
        pattern=r"^[1-9][0-9]{1,4}x[1-9][0-9]{1,4}$",
        description=(
            "For `kind: image_generation` and `image_edit`, the requested "
            "`size`. Generated images must come back at exactly this size."
        ),
    )
    image_count: int = Field(
        default=1,
        ge=1,
        le=4,
        description="For image tests, the number of images requested (`n`).",
    )
    image_advanced_params: dict[str, object] = Field(
        default_factory=dict,
        description=(
            "For image tests, optional `advanced_params` such as `seed`, "
            "`num_inference_steps` and `guidance`."
        ),
    )
    audio_response_format: AudioResponseFormat = Field(
        default="wav",
        description="For speech tests, encoded audio format requested from TTS.",
    )
    speech_voice: str | None = Field(
        default=None,
        description="Optional TTS voice name passed to `/v1/audio/speech`.",
    )
    speech_lang_code: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Optional model-language name or code passed as `lang_code` to "
            "`/v1/audio/speech`."
        ),
    )
    speech_speed: float | None = Field(
        default=None,
        gt=0,
        description="Optional TTS speed multiplier passed to `/v1/audio/speech`.",
    )
    speech_seed: int | None = Field(
        default=42,
        ge=0,
        le=(2**32) - 1,
        description=(
            "Optional unsigned 32-bit TTS sampling seed. Defaults to the "
            "dashboard's shipped seed so speech cells exercise user-facing "
            "sampling behavior; set null to test the API's advancing RNG path."
        ),
    )
    reference_model_id: str | None = Field(
        default=None,
        description=(
            "Donor TTS model used to synthesize the conditioning clip for "
            "`kind: speech_reference_roundtrip`."
        ),
    )
    reference_text: str | None = Field(
        default=None,
        description=(
            "Transcript spoken by the donor model for reference conditioning; "
            "defaults to the test prompt."
        ),
    )
    expected_voice_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Voice identifiers required from `GET /v1/audio/voices` for "
            "`kind: audio_voices`."
        ),
    )
    require_exact_voice_ids: bool = Field(
        default=False,
        description=(
            "For `kind: audio_voices`, reject unlisted voice identifiers in "
            "addition to requiring every expected identifier."
        ),
    )
    expected_voice_kind: Literal["builtin", "reference"] | None = Field(
        default=None,
        description=("For `kind: audio_voices`, required source kind for every voice."),
    )
    expected_voice_language: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "For `kind: audio_voices`, language tag required in every voice's "
            "preferred language inventory."
        ),
    )
    speech_streaming_interval: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Optional streaming_interval hint passed to `/v1/audio/speech` for "
            "`kind: audio_speech_streaming`."
        ),
    )
    speech_concurrency: int = Field(
        default=4,
        ge=1,
        le=64,
        description="Concurrent workers for `kind: audio_speech_pressure`.",
    )
    speech_requests_per_worker: int = Field(
        default=1,
        ge=1,
        le=100,
        description="Streaming TTS requests issued sequentially by each worker.",
    )
    speech_owner_count: int = Field(
        default=1,
        ge=1,
        description=(
            "Distinct reachable API owners used by a pressure test. Owners are "
            "discovered from cluster diagnostics and assigned round-robin."
        ),
    )
    speech_owner_topology: SpeechOwnerTopology = Field(
        default="any",
        description=(
            "Owner selection policy for speech pressure. `local_remote` chooses "
            "one API owner on the TTS serving node and the remaining owners away "
            "from it, proving both DATA routing paths deterministically."
        ),
    )
    speech_assert_data_plane_diagnostics: bool = Field(
        default=False,
        description=(
            "Capture DATA diagnostics before and after pressure, require drained "
            "stream/egress gauges, reject new anomaly counters, and persist a "
            "sanitized diagnostics sidecar."
        ),
    )
    speech_chat_model_id: str | None = Field(
        default=None,
        description=(
            "Optional secondary text-generation model mounted for concurrent "
            "chat-plus-TTS DATA pressure."
        ),
    )
    speech_chat_concurrency: int = Field(
        default=0,
        ge=0,
        le=32,
        description=(
            "Concurrent streaming chat workers run beside TTS pressure. Zero "
            "keeps the pressure test speech-only."
        ),
    )
    speech_chat_prompt: str | None = Field(
        default=None,
        description="Prompt used by concurrent chat workers in mixed pressure tests.",
    )
    speech_slow_workers: int = Field(
        default=0,
        ge=0,
        description="Leading pressure workers that intentionally read audio slowly.",
    )
    speech_slow_reader_delay_s: float = Field(
        default=0.0,
        ge=0,
        description="Delay after each received audio chunk for slow workers.",
    )
    input_audio_path: Path | None = Field(
        default=None,
        description=(
            "For transcription, translation, realtime, and Fabric speech-chain "
            "tests, path to a deterministic audio fixture. Relative paths resolve "
            "from the current harness working directory."
        ),
    )
    input_audio_mime_type: str | None = Field(
        default=None,
        description=(
            "Optional MIME type sent for `input_audio_path` multipart uploads. "
            "When omitted, the harness infers it from the fixture extension."
        ),
    )
    transcription_model_id: str | None = Field(
        default=None,
        description=(
            "For speech transcription/translation roundtrips, optional explicit "
            "STT model. When "
            "unset, the harness selects the first live catalog model advertising "
            "STT support."
        ),
    )
    speech_synthesis_model_id: str | None = Field(
        default=None,
        description=(
            "For realtime tests without `input_audio_path`, optional TTS model "
            "used to generate the semantic PCM16 fixture. When unset, the "
            "harness selects the first live catalog model advertising TTS support."
        ),
    )
    realtime_response_model_id: str | None = Field(
        default=None,
        description=(
            "For conversational realtime or Fabric-chain tests, mounted chat "
            "participant that receives each final transcript."
        ),
    )
    realtime_response_tts_model_id: str | None = Field(
        default=None,
        description=(
            "For conversational realtime or Fabric-chain tests, mounted TTS "
            "participant that speaks assistant responses."
        ),
    )
    realtime_frame_duration_ms: int = Field(
        default=100,
        ge=20,
        le=1000,
        description=(
            "PCM16 frame duration sent to `/v1/realtime`. The dashboard uses "
            "100 ms frames."
        ),
    )
    realtime_pace_audio: bool = Field(
        default=True,
        description=(
            "Send realtime PCM frames at their media cadence instead of as a burst."
        ),
    )
    realtime_cancel_after_frames: int = Field(
        default=0,
        ge=0,
        description=(
            "When positive, run a disconnect probe after this many PCM frames "
            "before the successful realtime transcription requests."
        ),
    )
    realtime_assert_provider_diagnostics: bool = Field(
        default=False,
        description=(
            "Require stt.realtime provider lifecycle/media counters to cover "
            "successful and cancelled sessions and drain active gauges to zero."
        ),
    )
    realtime_turn_count: int = Field(
        default=1,
        ge=1,
        le=4,
        description=(
            "Number of server-VAD utterances sent over one persistent realtime "
            "conversation socket."
        ),
    )
    realtime_server_vad: bool = Field(
        default=False,
        description=(
            "Enable server-owned VAD and automatic input commit for realtime "
            "conversation tests."
        ),
    )
    realtime_barge_in: bool = Field(
        default=False,
        description=(
            "Send the next utterance after response audio begins and require the "
            "superseded response to cancel. Requires at least two turns."
        ),
    )
    transcription_response_format: TranscriptionResponseFormat = Field(
        default="json",
        description="Response format requested from `/v1/audio/transcriptions`.",
    )
    transcription_language: str | None = Field(
        default=None,
        description="Optional language hint for transcription requests.",
    )
    transcription_cancel_after_deltas: int = Field(
        default=1,
        ge=0,
        description=(
            "For streaming audio transcription, close a secondary probe after "
            "this many transcript deltas. Zero disables the cancellation probe."
        ),
    )
    top_logprobs: int | None = Field(
        default=None,
        ge=0,
        le=20,
        description=(
            "Request this many ranked logprob alternatives per token (sets "
            "logprobs=true on the request). Pair with success.require_logprobs."
        ),
    )
    repetitions: int = Field(default=1, ge=1)
    success: SuccessCriteria = Field(default_factory=SuccessCriteria)

    @field_validator("model_ids")
    @classmethod
    def _model_ids_are_non_empty_and_unique(cls, value: list[str]) -> list[str]:
        """Reject ambiguous empty or duplicate exact-model scopes."""

        if any(not model_id.strip() for model_id in value):
            raise ValueError("PromptTest.model_ids entries must be non-empty")
        if len(value) != len(set(value)):
            raise ValueError("PromptTest.model_ids entries must be unique")
        return value

    @model_validator(mode="after")
    def _validate_image_edit_input(self) -> "PromptTest":
        """An image edit needs exactly one local input image to send."""

        if self.kind == "image_edit" and (
            len(self.images) != 1 or self.images[0].input_path is None
        ):
            raise ValueError(
                "kind='image_edit' requires exactly one image with input_path"
            )
        return self

    @model_validator(mode="after")
    def _validate_ordinary_chat_options(self) -> "PromptTest":
        """Refuse chat-only options on kinds whose runners would ignore them."""

        ordinary = self.kind in ORDINARY_TEXT_KINDS
        if (self.omit_max_tokens or self.conversation) and not ordinary:
            raise ValueError(
                "omit_max_tokens and conversation require an ordinary text test "
                f"kind ({', '.join(sorted(ORDINARY_TEXT_KINDS))})"
            )
        if self.conversation and (self.tools or self.tool_mocks):
            raise ValueError("conversation cannot be combined with tools")
        criteria = self.success
        if not ordinary and (
            criteria.required_finish_reasons
            or criteria.min_completion_tokens
            or criteria.max_text_gap_s is not None
            or criteria.forbid_repetition_loop
        ):
            raise ValueError(
                "finish reason, completion token, text gap and repetition checks "
                "require an ordinary text test kind"
            )
        return self

    @model_validator(mode="after")
    def _validate_concurrency_contract(self) -> "PromptTest":
        """Require complete, concurrent-only throughput comparison settings."""

        comparison_configured = (
            self.throughput_baseline_test is not None
            or self.min_aggregate_tps_multiplier is not None
        )
        if (
            comparison_configured or self.require_batched_serving
        ) and self.kind != "concurrent":
            raise ValueError(
                "batching and throughput contracts require kind='concurrent'"
            )
        if (self.throughput_baseline_test is None) != (
            self.min_aggregate_tps_multiplier is None
        ):
            raise ValueError(
                "throughput_baseline_test and min_aggregate_tps_multiplier "
                "must be configured together"
            )
        if self.throughput_baseline_test == self.name:
            raise ValueError("a concurrent test cannot use itself as its baseline")
        return self


class TestSet(HarnessBaseModel):
    """Named set of tests that can be run against any compatible model set."""

    name: str
    description: str = ""
    tests: list[PromptTest]


class TestSetFile(HarnessBaseModel):
    """YAML file containing named test sets."""

    test_sets: dict[str, TestSet]

    @field_validator("test_sets")
    @classmethod
    def _names_match_keys(cls, value: dict[str, TestSet]) -> dict[str, TestSet]:
        for key, test_set in value.items():
            if test_set.name != key:
                raise ValueError(f"test set key {key!r} must match name field")
        return value


class PlacementPolicy(HarnessBaseModel):
    """How the harness should place each model before running tests."""

    strategy: PlacementStrategy = "minimum"
    sharding: ShardingMode = "Pipeline"
    instance_meta: InstanceMeta = "MlxRing"
    min_nodes: int | None = Field(
        default=None,
        ge=1,
        description="Hard lower bound on the number of nodes in the placement.",
    )
    max_nodes: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Hard upper bound on the number of nodes in the placement. Use this "
            "to prevent a qualification cell from silently widening under "
            "transient memory pressure."
        ),
    )
    excluded_nodes: list[str] = Field(default_factory=list)
    eligible_nodes: list[str] = Field(
        default_factory=list,
        description=(
            "Resolved live node IDs allowed to serve this run. Empty allows any "
            "node not explicitly excluded."
        ),
    )

    @model_validator(mode="after")
    def validate_node_width(self) -> PlacementPolicy:
        """Require a satisfiable inclusive node-count range."""

        if (
            self.min_nodes is not None
            and self.max_nodes is not None
            and self.min_nodes > self.max_nodes
        ):
            raise ValueError("min_nodes cannot be greater than max_nodes")
        return self


class RunSpec(HarnessBaseModel):
    """Concrete run request produced by CLI flags or a natural-language goal."""

    model_set: str
    test_set: str
    mode: RunMode = "plan"
    placement: PlacementPolicy = Field(default_factory=PlacementPolicy)
    ensure_model_cards: bool = True
    ensure_store_downloads: bool = False
    reuse_existing_instances: bool = True
    retain_instances: bool = True
    delete_staged_models: bool = False
    """Evict each model's staged weights from the store after its run (after
    instance teardown). Off by default so normal runs keep the store warm; set
    for benchmark batteries so test models do not accumulate on disk."""
    keep_downloaded_models: bool = False
    """Keep models this run downloaded into the store. Off by default: with
    ``ensure_store_downloads`` the harness remembers which models were not
    already in the store (or downloading) when it requested them, and deletes
    exactly those after their instances are torn down, so a battery frees the
    space it used as it goes. Models already in the store before the run are
    never deleted by this path."""
    run_name: str | None = None


class ModelRef(HarnessBaseModel):
    """Resolved model selected for a run."""

    model_id: str
    source: Literal["explicit", "selector", "huggingface_seed"]
    detail: str = ""


class Issue(HarnessBaseModel):
    """Problem or notable condition discovered by the harness."""

    severity: IssueSeverity
    message: str
    model_id: str | None = None
    test_name: str | None = None
    evidence: dict[str, object] = Field(default_factory=dict)


class PlacementResult(HarnessBaseModel):
    """Placement selected or reused for one model."""

    model_id: str
    instance_id: str | None = None
    node_ids: list[str] = Field(default_factory=list)
    runner_ids: list[str] = Field(default_factory=list)
    sharding: str | None = None
    instance_meta: str | None = None
    reused_existing: bool = False
    created_by_harness: bool = False
    ready: bool = False
    terminal_failure: bool = Field(
        default=False,
        description=(
            "Whether at least one assigned runner entered a terminal failed state."
        ),
    )
    runner_failure_messages: list[str] = Field(
        default_factory=list,
        description="Runner failure messages observed while waiting for readiness.",
    )
    unavailable_reason: str | None = Field(
        default=None,
        description=(
            "Why the model has no ready instance, when ``ready`` is False: "
            "``never_appeared`` (the requested placement never surfaced in "
            "cluster state), ``disappeared_without_replacement`` (an instance was "
            "seen and then torn down with no re-placement), or ``ready_timeout`` "
            "(an instance was present the whole time but never reached a "
            "dispatchable runner). ``None`` when ``ready`` is True. Lets the "
            "caller report a precise cause instead of a generic 'never became "
            "ready', and distinguishes a re-placeable give-up from a hard load "
            "failure."
        ),
    )
    readiness_transitions: list[dict[str, object]] = Field(
        default_factory=list,
        description=(
            "Ordered record of every observed change in the model's placement "
            "while waiting for readiness: each entry has the elapsed seconds and "
            "the instances then serving the model (id, ready, terminal_failure). "
            "A ready wait that silently burns its full timeout is diagnosable "
            "from this history alone, without re-deriving it from master logs."
        ),
    )
    protected_instance_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Instance ids that existed for the model BEFORE a forced placement "
            "(reuse_existing_instances=False). They are operator-owned, never "
            "adopted by the readiness wait and never deleted by teardown, so a "
            "harness cell for a model the operator is already running cannot tear "
            "down that live instance."
        ),
    )


class GenerationMetrics(HarnessBaseModel):
    """Wall-clock and Skulk-reported generation metrics."""

    elapsed_s: float
    ttft_s: float | None = None
    output_chars: int = 0
    generated_chars: int = 0
    chunks: int = 0
    approx_output_tokens: int | None = None
    wall_tps: float | None = None
    skulk_prompt_tps: float | None = None
    skulk_generation_tps: float | None = None
    skulk_prompt_tokens: int | None = None
    skulk_generation_tokens: int | None = None
    finish_reason: str | None = Field(
        default=None,
        description="Why the streamed chat reply ended, as reported by Skulk.",
    )
    max_text_gap_s: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Longest pause between two pieces of streamed chat text, excluding "
            "the wait for the first."
        ),
    )
    serving_batches: bool | None = Field(
        default=None,
        description=(
            "Runner-ground-truth concurrent-decode mode from Skulk generation stats."
        ),
    )
    in_flight_at_admission: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Runner-ground-truth active request count when this request was admitted."
        ),
    )
    word_error_rate: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Levenshtein word error rate between the source prompt and the STT "
            "transcript for a non-translation speech roundtrip."
        ),
    )
    # Concurrency-benchmark aggregates (populated only for `kind: concurrent`;
    # None everywhere else, so single-request reports and the ledger are
    # unaffected). For a concurrent run `skulk_generation_tps` above carries the
    # aggregate throughput so existing readers still see one headline number.
    concurrency: int | None = Field(
        default=None,
        description="Simultaneous in-flight requests driven for a concurrent test.",
    )
    concurrent_total_requests: int | None = Field(
        default=None,
        description="Total requests issued across all workers in a concurrent test.",
    )
    concurrent_succeeded: int | None = Field(
        default=None,
        description="Requests that succeeded and met the success criteria under load.",
    )
    concurrent_failed: int | None = Field(
        default=None,
        description="Requests that errored or failed scoring under load.",
    )
    aggregate_generation_tps: float | None = Field(
        default=None,
        description=(
            "Total generated tokens across all concurrent requests divided by "
            "the wall span from first request start to last request end. The "
            "headline concurrency number: where a batching engine on a large "
            "GPU pulls away from its single-stream decode rate."
        ),
    )
    concurrent_batching_reported: int | None = Field(
        default=None,
        description="Concurrent requests that returned batching provenance.",
    )
    concurrent_batched_requests: int | None = Field(
        default=None,
        description="Concurrent requests reporting `serving_batches=true`.",
    )
    max_in_flight_at_admission: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Maximum runner-reported in-flight-at-admission across the load test."
        ),
    )
    aggregate_tps_multiplier_vs_baseline: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Aggregate throughput divided by the configured same-run baseline."
        ),
    )
    per_request_generation_tps_mean: float | None = Field(
        default=None,
        description="Mean per-request decode tok/s across successful concurrent requests.",
    )
    per_request_generation_tps_p50: float | None = Field(
        default=None,
        description="Median per-request decode tok/s under concurrent load.",
    )
    per_request_generation_tps_p90: float | None = Field(
        default=None,
        description="90th-percentile per-request decode tok/s under concurrent load.",
    )
    ttft_p50_s: float | None = Field(
        default=None,
        description="Median time-to-first-token across concurrent requests.",
    )
    ttft_p90_s: float | None = Field(
        default=None,
        description="90th-percentile time-to-first-token across concurrent requests.",
    )
    wall_span_s: float | None = Field(
        default=None,
        description=(
            "Wall-clock seconds from the first concurrent request starting to "
            "the last one finishing (the denominator for aggregate throughput)."
        ),
    )


class ToolCallRecord(HarnessBaseModel):
    """Normalized function-call payload emitted by Skulk."""

    id: str
    name: str
    arguments_text: str
    arguments: dict[str, object] | None = None
    index: int | None = None


class TestResult(HarnessBaseModel):
    """Result for one test execution against one model."""

    model_id: str
    test_name: str
    kind: TestKind = Field(
        default="chat",
        description=(
            "The test's kind (chat, code, tool, audio_speech, ...), copied from "
            "its PromptTest so a report is self-describing: a downstream reader "
            "(the results ledger) can explain what a suite measures without the "
            "harness config. Defaults to 'chat' for reports predating this field."
        ),
    )
    description: str = Field(
        default="",
        description=(
            "Human explanation of what this test checks, copied from its "
            "PromptTest. Empty when the test declares none."
        ),
    )
    repetition: int
    passed: bool
    output_text: str
    reasoning_text: str = ""
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    metrics: GenerationMetrics
    issues: list[Issue] = Field(default_factory=list)
    artifact_path: Path | None = None


class RepoRef(HarnessBaseModel):
    """Git provenance for one repository involved in a run."""

    name: str
    path: str | None = None
    branch: str | None = None
    commit: str | None = None
    dirty: bool | None = None


class SourceContext(HarnessBaseModel):
    """Why the run happened and from which code."""

    run_reason: str = "unspecified"
    visibility: Literal["private", "public"] = "private"
    operator_note: str | None = None
    repositories: list[RepoRef] = Field(default_factory=list)


class RuntimeFingerprint(HarnessBaseModel):
    """The harness process's own runtime, plus the cluster's Skulk version.

    Package versions here are the HARNESS process's (it is an HTTP client, so
    mlx / skulk run on the nodes). ``skulk_version`` / ``skulk_commit`` are
    read from the API node's diagnostics. Any probe that fails is recorded as
    ``"unknown"`` (with an issue), never a report-write failure.
    """

    python: str | None = None
    platform: str | None = None
    harness_packages: dict[str, str] = Field(default_factory=dict)
    skulk_version: str | None = None
    skulk_commit: str | None = None


class ClusterNodeFingerprint(HarnessBaseModel):
    """One node as seen in ``/state`` at run time."""

    node_id: str
    friendly_name: str | None = None
    ram_total_bytes: int | None = None
    # Accelerator vendor ("apple", "amd", ...) from nodeSystem telemetry. This
    # is the only per-node heterogeneity marker an HTTP client can observe:
    # nodeResources (participation backends) is deliberately NOT merged into
    # /state, so vendor is our proxy for "MLX node vs llama.cpp node".
    accelerator_vendor: str | None = None
    # Accelerator marketing name from nodeSystem telemetry ("M4", "Radeon
    # 8060S", ...). Feeds chip-level hardware classes in the results ledger;
    # None when the node's telemetry has not landed or predates the field.
    accelerator_name: str | None = None
    # Accelerator VRAM and GTT aperture from nodeSystem telemetry, in bytes.
    # For a discrete GPU vram is separate device memory; for a unified-memory
    # APU (e.g. AMD Strix Halo) vram is the BIOS carve-out of the SAME physical
    # DIMMs, and gtt is the host RAM the GPU can additionally map. ram_total_bytes
    # is only the OS-visible slice after that carve, so the node's true unified
    # capacity is ram_total + vram_total -- the ledger needs vram to tier such a
    # node correctly (a 128GB Strix with a 64GB carve reports ~61GiB of RAM).
    # None on nodes whose telemetry has not landed or predates the field.
    vram_total_bytes: int | None = None
    gtt_total_bytes: int | None = None
    skulk_version: str | None = None
    system_telemetry_present: bool = False
    memory_telemetry_present: bool = False


class ClusterFingerprint(HarnessBaseModel):
    """The cluster the run executed against."""

    api_base_url: str | None = None
    api_node_id: str | None = None
    master_node_id: str | None = None
    node_count: int = 0
    nodes: list[ClusterNodeFingerprint] = Field(default_factory=list)
    topology_label: str | None = None


class CacheState(HarnessBaseModel):
    """Store/instance cache conditions, from the run spec's own flags.

    Approximate by nature: distinguishes what the spec REQUESTED from any
    claim of controlled warm/cold conditions.
    """

    ensure_store_downloads: bool = False
    reuse_existing_instances: bool = True
    retain_instances: bool = True
    delete_staged_models: bool = False
    classification: Literal["unknown", "cold", "warm", "mixed"] = "unknown"


class InstallProvenance(HarnessBaseModel):
    """Safe, additive provenance for attached or fresh-install runs.

    This object deliberately contains no credentials, raw private paths, node
    names, or fixture bytes, so it can be copied into publishable ledgers.
    """

    mode: Literal["attached", "fresh_install"] = "attached"
    environment: Literal["configured_fleet", "fresh_install"] = "configured_fleet"
    profile: FreshInstallProfile | None = None
    platform: FreshInstallPlatform | None = None
    hardware_class: str | None = None
    installer_url: str | None = None
    installer_sha256: str | None = None
    requested_ref: str | None = None
    expected_commit: str | None = None
    resolved_commit: str | None = None
    generated_config_sha256: str | None = None
    environment_override_names: list[str] = Field(default_factory=list)
    detected_backends: list[str] = Field(default_factory=list)
    data_transport: DataTransport | None = None
    node_count: int | None = None
    dashboard_build_present: bool | None = None


class ReportFingerprint(HarnessBaseModel):
    """Durable self-description of a run (results-ledger schema 2.0)."""

    # 2.3 adds install provenance and distinguishes attached/configured-fleet
    # runs from fresh-install release qualification. 2.2 added per-node
    # accelerator vram_total_bytes / gtt_total_bytes (the
    # unified-APU carve, so a consumer can report true capacity). 2.1 added
    # accelerator_name. Bump on any additive durable fingerprint field so
    # downstream consumers can select parsing/compatibility by version.
    schema_version: str = "2.3"
    source_context: SourceContext = Field(default_factory=SourceContext)
    runtime: RuntimeFingerprint = Field(default_factory=RuntimeFingerprint)
    cluster: ClusterFingerprint = Field(default_factory=ClusterFingerprint)
    cache_state: CacheState = Field(default_factory=CacheState)
    install: InstallProvenance = Field(default_factory=InstallProvenance)


class RunReport(HarnessBaseModel):
    """Complete machine-readable report for one harness run."""

    run_id: str
    started_at: datetime
    finished_at: datetime | None = None
    spec: RunSpec
    test_set_description: str = Field(
        default="",
        description=(
            "Human explanation of what the run's test set measures, resolved "
            "from the loaded TestSet. Lets a report describe its own suite "
            "instead of relying on a name lookup. Empty for older reports or a "
            "test set that declares no description."
        ),
    )
    models: list[ModelRef] = Field(default_factory=list)
    placements: list[PlacementResult] = Field(default_factory=list)
    results: list[TestResult] = Field(default_factory=list)
    issues: list[Issue] = Field(default_factory=list)
    fingerprint: ReportFingerprint | None = None

    @classmethod
    def start(cls, run_id: str, spec: RunSpec, models: list[ModelRef]) -> "RunReport":
        """Create a report with the current UTC start time."""

        return cls(
            run_id=run_id,
            started_at=datetime.now(tz=UTC),
            spec=spec,
            models=models,
        )

    def finish(self) -> "RunReport":
        """Return a copy marked with the current UTC finish time."""

        return self.model_copy(update={"finished_at": datetime.now(tz=UTC)})


class FreshInstallLifecycleStage(HarnessBaseModel):
    """One durable stage in a fresh-install lifecycle journal."""

    name: str
    status: FreshInstallStageStatus = "pending"
    started_at: datetime | None = None
    finished_at: datetime | None = None
    message: str | None = None


class VisionFixtureEvidence(HarnessBaseModel):
    """Secret-free evidence for one exact image-understanding assertion."""

    channel: Literal["api", "dashboard"]
    fixture_sha256: str
    code_sha256: str
    expected_shape: str
    expected_color: str
    response_matched_code: bool
    response_matched_attribute: bool
    response_matched_color: bool | None = None
    response_matched_shape: bool | None = None
    response_matched_format: bool | None = None
    response_excerpt: str | None = None
    request_image_sha256: str | None = None
    thumbnail_visible_before_submit: bool | None = None
    attachment_retained_after_submit: bool | None = None
    passed: bool


class DashboardJourneyOutcome(HarnessBaseModel):
    """Browser-visible results for one model journey."""

    model_id: str
    found: bool = False
    download_started: bool = False
    launched: bool = False
    selected: bool = False
    text_chat_passed: bool = False
    vision: VisionFixtureEvidence | None = None
    false_vision_path_offered: bool | None = None
    # Whether the shipped first-run telemetry consent dialog appeared and was
    # answered with "Not now". A clean machine sees it and a long-lived
    # operator browser does not, so recording it keeps the difference visible
    # in the report instead of only surfacing as an unexplained click failure.
    first_run_consent_prompted: bool = False
    conversation_persisted_after_reload: bool = False
    attachment_persisted_after_reload: bool | None = None
    passed: bool = False
    message: str | None = None


class ChatPageLoadEvidence(HarnessBaseModel):
    """How the built-in chat page coped with one fixed, very long reply."""

    model_id: str
    duration_s: float = Field(ge=0)
    #: Share of the reply during which the page could not respond at all.
    blocked_share: float = Field(ge=0)
    longest_block_ms: float = Field(ge=0)
    typing_median_ms: float | None = None
    typing_worst_ms: float | None = None
    reply_complete: bool = False
    #: Whether the page sent ``max_tokens`` with an ordinary message.
    sent_output_limit: bool | None = None
    passed: bool = False
    message: str | None = None


class DashboardExperienceEvidence(HarnessBaseModel):
    """Browser evidence for critical dashboard surfaces outside one model turn."""

    model_id: str
    settings_opened: bool = False
    settings_saved: bool = False
    topology_expected_nodes: int = Field(ge=1)
    topology_visible_nodes: int = Field(default=0, ge=0)
    request_failure_visible: bool = False
    request_retry_passed: bool = False
    webkit_loaded: bool = False
    webkit_text_chat_passed: bool = False
    #: Absent in reports written before this check existed.
    chat_page_load: ChatPageLoadEvidence | None = None
    passed: bool = False
    message: str | None = None


class DashboardAudioEvidence(HarnessBaseModel):
    """Secret-free evidence for real dashboard TTS and browser-recording STT."""

    speech_synthesis_model: str
    transcription_model: str
    synthesis_found: bool = False
    synthesis_downloaded: bool = False
    synthesis_launched: bool = False
    transcription_found: bool = False
    transcription_downloaded: bool = False
    transcription_launched: bool = False
    synthesis_request_observed: bool = False
    synthesis_request_model: str | None = None
    synthesis_request_voice: str | None = None
    synthesis_request_language: str | None = None
    multi_sentence_request_count: int = Field(default=0, ge=0)
    multi_sentence_voice_pinned: bool = False
    multi_sentence_language_matched: bool = False
    replay_request_count: int = Field(default=0, ge=0)
    replay_voice_pinned: bool = False
    replay_language_matched: bool = False
    replay_inputs_matched: bool = False
    synthesis_media_type: str | None = None
    synthesis_sample_rate: int | None = Field(default=None, ge=1)
    synthesis_audio_bytes: int = Field(default=0, ge=0)
    synthesis_audio_sha256: str | None = None
    synthesis_duration_s: float | None = Field(default=None, ge=0)
    synthesis_rms: float | None = Field(default=None, ge=0)
    transcription_request_observed: bool = False
    transcription_response_text: str | None = None
    transcription_composer_text: str | None = None
    transcript_matched: bool = False
    passed: bool = False
    message: str | None = None


class ServedEngineEvidence(HarnessBaseModel):
    """Secret-free evidence that a fresh served engine is actually concurrent."""

    model_id: str
    backend: str
    expected_parallel: int
    observed_parallel: int
    kv_unified_required: bool
    kv_unified_observed: bool
    probe_concurrency: int
    maximum_observed_active: int
    batching_reported: bool
    runner_survived: bool
    passed: bool


class FreshInstallMemberEvidence(HarnessBaseModel):
    """Publishable install evidence for one anonymous physical-fleet member."""

    ordinal: int = Field(ge=1)
    platform: FreshInstallPlatform
    hardware_class: str
    requested_ref: str | None = None
    resolved_commit: str | None = None
    generated_config_sha256: str | None = None
    expected_backends: list[str] = Field(default_factory=list)
    detected_backends: list[str] = Field(default_factory=list)
    data_transport: DataTransport | None = None
    dashboard_build_present: bool | None = None
    snapshot_target_sha256: str | None = None
    snapshot_controller_sha256: str | None = None
    restored: bool | None = None


class FreshInstallE2EBatteryEvidence(HarnessBaseModel):
    """Summary proving the complete E2E battery ran on the active fresh fleet."""

    script_sha256: str
    cell_count: int = Field(ge=0)
    completed_cell_count: int = Field(ge=0)
    report_count: int = Field(ge=0)
    result_count: int = Field(ge=0)
    passed_result_count: int = Field(ge=0)
    failed_result_count: int = Field(ge=0)
    issue_count: int = Field(ge=0)
    fresh_provenance_report_count: int = Field(ge=0)
    expected_commit_report_count: int = Field(ge=0)
    live_commit_report_count: int = Field(ge=0)
    exact_topology_report_count: int = Field(ge=0)
    passed: bool


class FreshInstallE2EResumptionEvidence(HarnessBaseModel):
    """Provenance for reusing completed green cells after a harness-only failure."""

    predecessor_qualification_id: str
    predecessor_expected_commit: str
    predecessor_harness_commit: str
    predecessor_harness_tree: str
    current_harness_commit: str
    current_harness_tree: str
    fleet_contract_sha256: str
    battery_config_sha256: str
    completed_cell_manifest_sha256: str
    completed_cell_count: int = Field(ge=1)
    passed_result_count: int = Field(ge=1)
    resumed_stage: Literal["complete_e2e_provenance_gate"] = (
        "complete_e2e_provenance_gate"
    )
    passed: bool


class FreshInstallCellResumptionEvidence(HarnessBaseModel):
    """Provenance for reusing green model cells after a product fix.

    The replacement run is still a normal fresh install. Only model journeys
    completed by the restored predecessor may be reused, while the primary
    model prerequisite, fresh topology contract, failed dashboard cell, full
    E2E battery, and remaining release legs run against the new candidate.
    """

    predecessor_qualification_id: str
    predecessor_expected_commit: str
    predecessor_resolved_commit: str
    current_expected_commit: str
    reused_model_ids: list[str]
    rerun_model_ids: list[str]
    completed_stage_manifest_sha256: str
    completed_stage_count: int = Field(ge=1)
    resumed_stage: Literal["dashboard_release_experience"] = (
        "dashboard_release_experience"
    )
    passed: bool


class FreshInstallQualificationReport(HarnessBaseModel):
    """Complete private report for one clean-install target leg."""

    schema_version: str = "1.5"
    qualification_id: str
    profile: FreshInstallProfile
    platform: FreshInstallPlatform
    hardware_class: str
    started_at: datetime
    finished_at: datetime | None = None
    passed: bool = False
    critical_recovery_required: bool = False
    install: InstallProvenance
    lifecycle: list[FreshInstallLifecycleStage] = Field(default_factory=list)
    api_vision: list[VisionFixtureEvidence] = Field(default_factory=list)
    browser: list[DashboardJourneyOutcome] = Field(default_factory=list)
    dashboard_experience: DashboardExperienceEvidence | None = None
    dashboard_audio: DashboardAudioEvidence | None = None
    served_engines: list[ServedEngineEvidence] = Field(default_factory=list)
    e2e_battery: FreshInstallE2EBatteryEvidence | None = None
    e2e_resumption: FreshInstallE2EResumptionEvidence | None = None
    cell_resumption: FreshInstallCellResumptionEvidence | None = None
    members: list[FreshInstallMemberEvidence] = Field(default_factory=list)
    snapshot_target_sha256: str | None = None
    snapshot_controller_sha256: str | None = None
    lease_renewal_expiries: list[datetime] = Field(default_factory=list)
    restoration_succeeded: bool | None = None
    teardown_succeeded: bool | None = None
    artifact_directory: Path | None = Field(
        default=None,
        description="Private report-only path; stripped from publishable summaries.",
    )
    issues: list[Issue] = Field(default_factory=list)

    def finish(self, *, passed: bool) -> "FreshInstallQualificationReport":
        """Return a copy marked complete at the current UTC time."""

        return self.model_copy(
            update={"finished_at": datetime.now(tz=UTC), "passed": passed}
        )


class ReleaseQualificationLegEvidence(HarnessBaseModel):
    """One mandatory leg included in a composite release qualification."""

    qualification_id: str
    platform: FreshInstallPlatform
    covered_platforms: list[FreshInstallPlatform]
    hardware_class: str
    passed: bool
    critical_recovery_required: bool
    complete_e2e_passed: bool | None = None
    e2e_resumption: FreshInstallE2EResumptionEvidence | None = None
    cell_resumption: FreshInstallCellResumptionEvidence | None = None


class ReleaseQualificationReport(HarnessBaseModel):
    """Atomic release verdict spanning fresh physical E2E and RunPod NVIDIA."""

    schema_version: str = "1.2"
    qualification_id: str
    profile: FreshInstallProfile
    expected_commit: str
    required_platforms: list[FreshInstallPlatform]
    started_at: datetime
    finished_at: datetime | None = None
    passed: bool = False
    lease_released: bool = False
    critical_recovery_required: bool = False
    legs: list[ReleaseQualificationLegEvidence] = Field(default_factory=list)
    lease_renewal_expiries: list[datetime] = Field(default_factory=list)
    issues: list[Issue] = Field(default_factory=list)

    def finish(
        self, *, passed: bool, lease_released: bool
    ) -> "ReleaseQualificationReport":
        """Return a completed composite release verdict."""

        return self.model_copy(
            update={
                "finished_at": datetime.now(tz=UTC),
                "passed": passed,
                "lease_released": lease_released,
            }
        )


ComparisonGuardKind = Literal[
    "node_set_mismatch",
    "cache_mismatch",
    "low_sample",
    "short_output_dominant",
    "issue_marked",
    "decode_tps_unavailable",
    "missing_fingerprint",
    "model_only_one_side",
]


class MetricAggregate(HarnessBaseModel):
    """One metric aggregated over a population of like results for a model.

    Median is the headline (robust to the short-output outliers that make raw
    wall throughput meaningless). ``sample_count`` counts the substantive
    samples the median is built from; ``short_sample_count`` counts the
    outputs excluded as too short to time honestly. Both travel with the number
    so a reader can never mistake a 1-sample median for a measured result.
    """

    metric: str
    unit: str
    median: float | None = None
    minimum: float | None = None
    maximum: float | None = None
    sample_count: int = 0
    short_sample_count: int = 0


class ModelMetricSummary(HarnessBaseModel):
    """All headline metrics for one model within one run set."""

    model_id: str
    run_ids: list[str] = Field(default_factory=list)
    pass_count: int = 0
    fail_count: int = 0
    issue_count: int = 0
    node_count_observed: list[int] = Field(default_factory=list)
    topology_labels: list[str] = Field(default_factory=list)
    metrics: dict[str, MetricAggregate] = Field(default_factory=dict)


class MetricDelta(HarnessBaseModel):
    """Candidate-vs-baseline change for one metric of one model."""

    metric: str
    unit: str
    baseline: float | None = None
    candidate: float | None = None
    absolute_delta: float | None = None
    percent_delta: float | None = None
    higher_is_better: bool = True


class ModelComparison(HarnessBaseModel):
    """Like-for-like comparison of one model across two run sets."""

    model_id: str
    deltas: list[MetricDelta] = Field(default_factory=list)
    guards: list[ComparisonGuardKind] = Field(default_factory=list)
    baseline_summary: ModelMetricSummary | None = None
    candidate_summary: ModelMetricSummary | None = None


class ComparisonRecord(HarnessBaseModel):
    """A full baseline-vs-candidate comparison over matched run sets.

    Deliberately records the guards that make a comparison NOT like-for-like
    (differing node set, cache warmth, low sample count, short-output noise,
    issue-marked runs) rather than hiding them. A downstream reader or the
    results site must be able to see why a delta may not be trustworthy.
    """

    schema_version: str = "1.0"
    baseline_label: str
    candidate_label: str
    baseline_run_ids: list[str] = Field(default_factory=list)
    candidate_run_ids: list[str] = Field(default_factory=list)
    models: list[ModelComparison] = Field(default_factory=list)
    guards: list[ComparisonGuardKind] = Field(default_factory=list)


StabilitySuite = Literal["failover", "churn", "soak", "refusal"]


class LatencySummary(HarnessBaseModel):
    """Aggregate latency statistics over a population of completions."""

    count: int = 0
    failures: int = 0
    p50_s: float | None = None
    p95_s: float | None = None
    max_s: float | None = None
    min_s: float | None = None
    mean_s: float | None = None


class StabilityReport(HarnessBaseModel):
    """Machine-readable result of one stability suite run.

    Unlike :class:`RunReport`, stability suites assert cluster *properties*
    (master election, instance continuity, refusal behavior) rather than scoring
    model output, so they carry a free-form ``observations`` map alongside the
    shared :class:`Issue` list. ``passed`` is true only when no error-severity
    issue was recorded.
    """

    run_id: str
    suite: StabilitySuite
    model_id: str
    started_at: datetime
    finished_at: datetime | None = None
    passed: bool = True
    issues: list[Issue] = Field(default_factory=list)
    latency: LatencySummary | None = None
    observations: dict[str, object] = Field(default_factory=dict)

    @classmethod
    def start(
        cls, run_id: str, suite: StabilitySuite, model_id: str
    ) -> "StabilityReport":
        """Create a stability report stamped with the current UTC start time."""

        return cls(
            run_id=run_id,
            suite=suite,
            model_id=model_id,
            started_at=datetime.now(tz=UTC),
        )

    def add_issue(self, issue: Issue) -> None:
        """Record an issue and clear ``passed`` on any error severity."""

        self.issues.append(issue)
        if issue.severity == "error":
            self.passed = False

    def finish(self) -> "StabilityReport":
        """Return a copy marked with the current UTC finish time."""

        return self.model_copy(update={"finished_at": datetime.now(tz=UTC)})
