from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import platform
import shutil
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Final

from microtensor_subnet.artifact.params import ParameterError, kv_cache_bytes, model_parameters
from microtensor_subnet.artifact.validate import (
    Manifest,
    ManifestError,
    SlmPin,
    load_manifest,
    weights_sha256,
)
from microtensor_subnet.chain.client import ChainError
from microtensor_subnet.chain.commitment import CommitmentError, SubmissionCommitment
from microtensor_subnet.chain.epochs import Epoch, epoch_seed
from microtensor_subnet.chain.wallet import hotkey_address
from microtensor_subnet.chain.weights import quantise_weights, restrict_to_metagraph
from microtensor_subnet.core.constants import RELEASE_VERSION
from microtensor_subnet.core.reports import PoolScore
from microtensor_subnet.scoring import conditions as arena_conditions
from microtensor_subnet.scoring import pools
from microtensor_subnet.scoring.metrics import Evidence, Results
from microtensor_subnet.scoring.stats import percentile
from microtensor_subnet.serving.probes import sets as probe_sets
from microtensor_subnet.validator import (
    checks,
    collect,
    compress,
    duplicates,
    items,
    penalties,
    progress,
    provenance,
    report,
    score,
    spotcheck,
    template_files,
    transcripts,
)
from microtensor_subnet.validator import replay as replaying
from microtensor_subnet.validator.client import AccessRefused, ServerClient, ServerError
from microtensor_subnet.validator.config import CPU_PROFILE, EpochConfig
from microtensor_subnet.validator.context import (
    ESCALATION,
    ROUTER,
    SLM,
    SYSTEM,
    Artifact,
    EpochContext,
)
from microtensor_subnet.validator.rerun import calls as sampling
from microtensor_subnet.validator.rerun import own as own_checks
from microtensor_subnet.validator.results import ArtifactOutcome, SlmRun
from microtensor_subnet.validator.sandbox import Limits, SandboxHost, host_ip
from microtensor_subnet.validator.sandbox import judge as probe_judge
from microtensor_subnet.validator.sandbox.docker import (
    Docker,
    DockerError,
    own_container,
    pinned,
)

log = logging.getLogger("microtensor_subnet.validator.epoch")
DEFAULT_CONTEXT = 8192
RECORDS_DIR: Final[str] = "records"
ROUTERS_DIR: Final[str] = "routers"
REPORT_FILE: Final[str] = "report.json"
WEIGHTS_FILE: Final[str] = "weights.json"
PENDING_FILE: Final[str] = "pending_weights.json"
BURN_ROUNDS: Final[str] = "burn_rounds"
LEGACY_CHAIN: Final[tuple[str, int]] = ("test", 576)
WEIGHTS_GAP_BLOCKS: Final[int] = 100
WEIGHTS_REFRESH_BLOCKS: Final[int] = 300
WEIGHTS_LOCK: Final[threading.Lock] = threading.Lock()
KEPT_AT_CLOSE: Final[frozenset[str]] = frozenset({REPORT_FILE, probe_sets.PROBE_DIR})
COORDINATOR_WAIT_SECONDS: Final[int] = 5 * 3600
SPEC_DOCUMENT: Final[str] = "spec"
NEEDS_UPDATE: Final[str] = "needs_update"
REFERENCE_POOLS: Final[tuple[str, ...]] = (SLM, SYSTEM)
GRADED_REFERENCE_POOLS: Final[tuple[str, ...]] = (SYSTEM,)


class EpochError(RuntimeError):
    pass


@dataclass(slots=True)
class Outcome:
    scores: dict[str, list[PoolScore]] = field(default_factory=dict)
    failures: dict[str, str] = field(default_factory=dict)
    receipts: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    weights: dict[str, float] = field(default_factory=dict)
    burned: dict[str, float] = field(default_factory=dict)
    report: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class MinerRecord:
    hotkey: str
    coldkey: str
    artifact_sha: str
    commit_block: int
    artifact: Artifact | None = None
    weights_digest: str = ""
    scores: list[PoolScore] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)
    failure: str = ""
    drafts: dict[str, tuple[str, bool]] | None = None
    router_dir: Path | None = None
    posted: bool = False
    claim: str | None = None
    checks: list[dict[str, Any]] = field(default_factory=list)
    cleared: bool = False
    shared: set[str] = field(default_factory=set)
    duplicates: dict[str, str] = field(default_factory=dict)
    shared_harness: list[str] = field(default_factory=list)
    over_limits: dict[str, str] = field(default_factory=dict)
    file_issue: str = ""
    memory_bytes: int = 0
    conditions: list[arena_conditions.Check] = field(default_factory=list)

    def wire(self) -> dict[str, Any]:
        return {
            "hotkey": self.hotkey,
            "coldkey": self.coldkey,
            "artifact_sha": self.artifact_sha,
            "manifest_sha": self.artifact.manifest_sha if self.artifact else "",
            "weights_digest": self.weights_digest,
            "commit_block": self.commit_block,
            "scores": [s.to_dict() for s in self.scores],
            "provenance": dict(self.provenance),
            "failure": self.failure,
            "drafts": {i: [text, ok] for i, (text, ok) in (self.drafts or {}).items()},
            "posted": self.posted,
            "duplicates": dict(self.duplicates),
            "over_limits": dict(self.over_limits),
            "conditions": [check.to_dict() for check in self.conditions],
        }


def _window(arena: Mapping[str, Any], index: int) -> Epoch:
    timing = dict(arena.get("timing") or {})
    segments = [dict(s) for s in timing.get("segments") or []] or [
        {
            "from_epoch": 0,
            "start_block": timing["genesis_block"],
            "epoch_blocks": timing["epoch_blocks"],
            "commit_blocks": timing["commit_blocks"],
            "settle_margin": timing["settle_margin"],
        }
    ]
    seg = [s for s in segments if int(s["from_epoch"]) <= index][-1]
    length = int(seg["epoch_blocks"])
    return Epoch(
        index=index,
        start_block=int(seg["start_block"]) + (index - int(seg["from_epoch"])) * length,
        length=length,
        commit_blocks=int(seg["commit_blocks"]),
        settle_margin=int(seg["settle_margin"]),
    )


def load_context(
    config: EpochConfig,
    client: ServerClient,
    chain: Any,
    *,
    epoch_index: int,
    hotkey: str,
    files_out: dict[str, bytes] | None = None,
) -> EpochContext:
    arena = client.arena(config.arena_id)
    if arena is None:
        raise EpochError(f"the server has no arena {config.arena_id}")
    definition = dict(arena.get("definition") or {})
    window = _window(arena, epoch_index)
    key = items.server_key(client)
    manifest, bundle, digests = items.fetch_release(client, config.arena_id, epoch_index, key)
    open_hash = chain.block_hash(window.open_block)
    seed = epoch_seed(open_hash, config.arena_id)
    release_doc = client.document(config.arena_id, epoch_index, "release") or {}
    body = dict(release_doc.get("body") or {})
    if body.get("seed") and body["seed"] != seed:
        raise EpochError("the server's seed does not match the chain's open block hash")
    private = items.load_recipient_key(config.keys_dir)
    files = items.open_bundle(manifest, bundle, hotkey, private)
    if files_out is not None:
        files_out.update(files)
    work_dir = config.work_dir / str(epoch_index)
    epoch_items, trees = items.unpack(files, seed=seed, work_dir=work_dir, limit=config.item_limit)
    ref = items.reference_components(trees, definition, config.cache_dir, config.chain.network)
    snapshot = client.ledger_snapshot(config.arena_id, epoch_index)
    roster_doc = client.roster(config.arena_id, epoch_index)
    charged = dict(dict(dict(roster_doc or {}).get("body") or {}).get("fee") or {})
    if charged:
        definition = {
            **definition,
            "fee_tao": float(charged.get("tao") or 0.0),
            "fee_coldkey": str(charged.get("pay_to") or ""),
        }
    sample = next(iter(epoch_items.databases.values()), b"")
    sample_sha = str(definition.get("sample_database") or "")
    if sample_sha and sample_sha in epoch_items.databases:
        sample = epoch_items.databases[sample_sha]
    return EpochContext(
        arena_id=config.arena_id,
        epoch_index=epoch_index,
        definition=definition,
        seed=seed,
        open_block=window.open_block,
        open_block_hash=open_hash,
        bundle_sha256=manifest.bundle_sha256,
        release_digest=digests.get("release", ""),
        snapshot_digest=digests.get("snapshot", ""),
        roster_digest=digests.get("roster", ""),
        previous_best=items.snapshot_bests(snapshot),
        roster=items.roster_entries(roster_doc),
        items=epoch_items,
        reference=ref,
        work_dir=work_dir,
        sample_database=sample,
        r_class={str(k): float(v) for k, v in dict(definition.get("r_class") or {}).items()},
        floors=tuple(float(f) for f in definition.get("floors") or (0.8, 0.9, 0.95, 0.99)),
        epoch_blocks=window.length,
    )


def declared_bases(config: EpochConfig, context: EpochContext) -> set[str]:
    from huggingface_hub import hf_hub_download

    found: set[str] = set()
    for entry in (context.roster or {}).values():
        repo = str(entry.get("artifact_repo") or "")
        sha = str(entry.get("artifact_sha") or "")
        if not repo or not sha:
            continue
        try:
            manifest = json.loads(
                Path(
                    hf_hub_download(
                        repo,
                        "manifest.json",
                        revision=sha,
                        cache_dir=config.cache_dir / "manifests",
                    )
                ).read_text(encoding="utf-8")
            )
            pin = manifest.get("slm") or {}
            recipe = json.loads(
                Path(
                    hf_hub_download(
                        str(pin.get("repo") or ""),
                        "training/recipe.json",
                        revision=str(pin.get("revision") or "main"),
                        cache_dir=config.cache_dir / "manifests",
                    )
                ).read_text(encoding="utf-8")
            )
        except Exception as exc:
            log.warning("declared base of %s not read: %s", entry.get("hotkey"), exc)
            return set()
        base = str(recipe.get("base_model") or "")
        if base:
            found.add(base)
    return found


def cached_bases(config: EpochConfig, context: EpochContext) -> dict[str, Path]:
    found: dict[str, Path] = {}
    allowed = [str(b) for b in context.definition.get("allowed_bases") or []]
    references = dict(context.definition.get("references") or {})
    wanted = (
        declared_bases(config, context) & set(allowed) if config.chain.network == "test" else set()
    )
    if wanted:
        log.info(
            "testnet: only the declared bases are fetched and run: %s", ", ".join(sorted(wanted))
        )
        allowed = [b for b in allowed if b in wanted]
    for base in allowed:
        try:
            pinned_revision = base == references.get("slm") and references.get("slm_revision")
            found[base] = collect.download(base, str(pinned_revision or "main"), config.cache_dir)
        except Exception as exc:
            log.warning("base %s could not be fetched: %s", base, exc)
    return found


def _beats_base(pool_score: PoolScore) -> PoolScore:
    beats = pool_score.detail.get("beats_base_lb")
    if beats is not None and beats <= 0:
        return PoolScore(
            pool_score.pool,
            0.0,
            pool_score.lower_bound,
            pool_score.point,
            pool_score.n,
            False,
            {
                **pool_score.detail,
                "provenance": False,
                "reason": "does not beat its declared base",
            },
        )
    return pool_score


def withdrawn(record: MinerRecord) -> list[PoolScore]:
    reason = record.failure[: checks.TEXT_LIMIT]
    return [
        PoolScore(pool, 0.0, 0.0, 0.0, 0, False, {"reason": reason})
        for pool in pools.POOLS
        if pool in record.shared
    ]


def clear_work_folder(work_dir: Path) -> None:
    if not work_dir.is_dir():
        return
    for child in work_dir.iterdir():
        if child.name in KEPT_AT_CLOSE:
            continue
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
        else:
            child.unlink(missing_ok=True)


def _unchecked(record: MinerRecord) -> dict[str, Any]:
    if record.failure:
        return {"passed": False, "reason": "not checked, the miner failed before scoring"}
    return {"passed": False, "reason": "not checked, the artifact carries no slm"}


def _remove(path: Path | None) -> None:
    if path is None:
        return
    shutil.rmtree(path, ignore_errors=True)
    with contextlib.suppress(OSError):
        if path.parent.is_dir() and not any(path.parent.iterdir()):
            path.parent.rmdir()


def _check_host(definition: Mapping[str, Any]) -> None:
    envelope = definition.get("envelope") or {}
    reference = envelope.get("reference") if isinstance(envelope, Mapping) else None
    wanted = str((reference or {}).get("arch") or "")
    if not wanted:
        return
    machine = platform.machine().lower()
    host = (
        "arm64"
        if machine in ("arm64", "aarch64")
        else "x86_64"
        if machine
        in (
            "x86_64",
            "amd64",
        )
        else machine
    )
    if host != wanted:
        raise EpochError(f"this arena is measured on {wanted}; this host is {host}")


def _owner(chain: Any) -> str:
    reader = getattr(chain, "owner_hotkey", None)
    if not callable(reader):
        log.error("this chain client cannot name the subnet owner; empty pools are not burned")
        return ""
    try:
        return str(reader() or "")
    except Exception as exc:
        log.error("the subnet owner hotkey could not be read; empty pools are not burned: %s", exc)
        return ""


MIRRORED: Final[str] = "mirrored"
MINER_MODE: Final[str] = "miner"
WEIGHT_SUFFIXES: Final[tuple[str, ...]] = (".safetensors", ".gguf")
ARTIFACT_DIR: Final[str] = "artifact"
SLM_DIR: Final[str] = "slm"
RECEIPTS_KIND: Final[str] = "receipts"
MIRROR_KIND: Final[str] = "mirror"
RECEIPT_ROOT_TAG: Final[str] = "mtrc"
REPAIR_ROWS: Final[str] = "repair"
BASE_ROWS: Final[str] = "base"
BASELINE_ROWS: Final[str] = "baseline"
MIRROR_COMMIT_BLOCK_KEYS: Final[tuple[str, ...]] = ("commit_block", "block", "committed_at")


def unmirrored_records(
    context: EpochContext, body: Mapping[str, Any], coldkeys: Mapping[str, str]
) -> dict[str, MinerRecord]:
    miners = body.get("miners")
    listed: Mapping[str, Any] = miners if isinstance(miners, Mapping) else {}
    found: dict[str, MinerRecord] = {}
    for hotkey, row in context.roster.items():
        raw = listed.get(hotkey)
        entry: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
        state = str(entry.get("status") or "missing")
        if state == MIRRORED:
            continue
        record = MinerRecord(
            hotkey,
            str(row.get("coldkey") or coldkeys.get(hotkey, "")),
            str(entry.get("artifact_sha") or row.get("artifact_sha") or ""),
            _commit_block(row),
        )
        reason = str(entry.get("reason") or "not on the mirror document")
        record.failure = f"mirror: {state}: {reason}"
        found[hotkey] = record
    return found


def mirrored_miners(document: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    body = dict((document or {}).get("body") or {})
    found: dict[str, dict[str, Any]] = {}
    miners = body.get("miners") or {}
    for hotkey, entry in miners.items() if isinstance(miners, Mapping) else []:
        if isinstance(entry, Mapping) and str(entry.get("status", "")) == MIRRORED:
            found[str(hotkey)] = dict(entry)
    return found


def _files_of(entry: Mapping[str, Any], key: str) -> dict[str, str]:
    block = entry.get(key) or {}
    files = block.get("files") if isinstance(block, Mapping) else None
    if not isinstance(files, Mapping):
        return {}
    return {str(name): str(digest).lower() for name, digest in files.items()}


def _is_weight(name: str) -> bool:
    return name.endswith(WEIGHT_SUFFIXES)


def _safe_name(name: str) -> str:
    if name.startswith("/") or ".." in name.split("/") or not name.strip():
        raise EpochError(f"the mirror lists an unsafe file name {name!r}")
    return name


def materialise_tree(
    client: ServerClient, files: Mapping[str, str], into: Path, *, weights: bool
) -> Path:
    fetch = transcripts.client_method(client, "mirror_file")
    into.mkdir(parents=True, exist_ok=True)
    for name, digest in sorted(files.items()):
        if _is_weight(name) != weights:
            continue
        fetch(digest, into / _safe_name(name))
    if weights:
        (into / ".complete").write_text("ok", encoding="utf-8")
    return into


def _raw_manifest(artifact_dir: Path) -> dict[str, Any]:
    try:
        raw = json.loads((artifact_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise EpochError(f"manifest.json could not be read from the mirror: {exc}") from exc
    if not isinstance(raw, dict):
        raise EpochError("manifest.json is not an object")
    return raw


def manifest_of(artifact_dir: Path, entry: Mapping[str, Any]) -> Manifest:
    try:
        return load_manifest(artifact_dir)
    except ManifestError as exc:
        raw = _raw_manifest(artifact_dir)
        raw_pin = raw.get("slm")
        pin: Mapping[str, Any] = raw_pin if isinstance(raw_pin, Mapping) else {}
        raw_block = entry.get("slm")
        slm_block: Mapping[str, Any] = raw_block if isinstance(raw_block, Mapping) else {}
        components = tuple(str(c) for c in raw.get("components") or [])
        if not components:
            raise EpochError(f"manifest.json is unreadable: {exc}") from exc
        slm = (
            SlmPin(
                repo=str(pin.get("repo") or slm_block.get("repo") or ""),
                revision=str(pin.get("revision") or slm_block.get("revision") or ""),
                files={
                    str(k): str(v)
                    for k, v in ((pin or {}).get("files") or _files_of(entry, "slm")).items()
                },
            )
            if "slm" in components
            else None
        )
        return Manifest(
            arena=str(raw.get("arena") or ""),
            components=components,
            hardware_class=str(raw.get("hardware_class") or ""),
            files={str(k): str(v) for k, v in (raw.get("files") or {}).items()},
            slm=slm,
        )


def _artifact_config(artifact_dir: Path) -> dict[str, Any]:
    try:
        parsed = json.loads((artifact_dir / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _commit_block(row: Mapping[str, Any]) -> int:
    for key in MIRROR_COMMIT_BLOCK_KEYS:
        value = row.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return 0


def artifact_from_mirror(
    context: EpochContext,
    entry: Mapping[str, Any],
    *,
    hotkey: str,
    coldkey: str,
    artifact_dir: Path,
    slm_dir: Path | None,
) -> Artifact:
    roster_row = context.roster.get(hotkey) or {}
    raw_block = entry.get("slm")
    slm_block: Mapping[str, Any] = raw_block if isinstance(raw_block, Mapping) else {}
    hf_user = str(roster_row.get("hf_user") or "") or str(slm_block.get("repo", "")).split("/")[0]
    try:
        commitment = SubmissionCommitment(
            context.arena_id, hf_user, str(entry.get("artifact_sha", "")).lower(), 0, 0
        )
    except CommitmentError as exc:
        raise EpochError(f"the mirror entry cannot be read as a commitment: {exc}") from exc
    manifest = manifest_of(artifact_dir, entry)
    return Artifact(
        hotkey=hotkey,
        coldkey=coldkey,
        commitment=commitment,
        commit_block=_commit_block(roster_row) or _commit_block(entry),
        artifact_dir=artifact_dir,
        slm_dir=slm_dir,
        manifest=manifest,
        manifest_sha=str(entry.get("manifest_sha256") or ""),
        config=_artifact_config(artifact_dir),
    )


def signed_body(client: ServerClient, context: EpochContext, key: str, kind: str) -> dict[str, Any]:
    document = transcripts.client_method(client, kind)(context.arena_id, context.epoch_index)
    if document is None:
        raise EpochError(f"the epoch {kind} document has not been published")
    items.verify_document(document, key)
    return dict(document.get("body") or {})


def warn_on_chain_root(chain: Any, context: EpochContext, root: str) -> None:
    owner = _owner(chain)
    if not owner:
        return
    try:
        raw = str(chain.commitments([owner]).get(owner, "") or "")
    except Exception as exc:
        log.debug("owner commitment not read: %s", exc)
        return
    parts = raw.strip().split("|")
    if len(parts) != 4 or parts[0] != RECEIPT_ROOT_TAG:
        return
    if parts[1] != context.arena_id or parts[2] != str(context.epoch_index):
        return
    if parts[3].lower() != root.lower():
        log.warning(
            "the receipts root on chain %s differs from the signed document %s", parts[3], root
        )


def chain_coldkeys(chain: Any) -> dict[str, str]:
    try:
        snapshot = chain.snapshot(refresh=True)
        found = snapshot.coldkeys() if hasattr(snapshot, "coldkeys") else {}
    except Exception as exc:
        log.warning("coldkeys not read from the chain: %s", exc)
        return {}
    return {str(k): str(v) for k, v in dict(found).items()}


def banned_hotkeys(client: ServerClient, context: EpochContext) -> dict[str, str]:
    try:
        rows = transcripts.client_method(client, "bans")(context.arena_id)
    except Exception as exc:
        log.warning("bans not read: %s", exc)
        return {}
    found: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        since = int(row.get("from_epoch") or 0)
        until = int(row.get("until_epoch") or 0)
        if since <= context.epoch_index < until:
            found[str(row.get("hotkey", ""))] = str(row.get("coldkey") or "")
    found.pop("", None)
    return found


def coldkey_of(context: EpochContext, coldkeys: Mapping[str, str], hotkey: str) -> str:
    row = context.roster.get(hotkey) or {}
    return str(row.get("coldkey") or coldkeys.get(hotkey, ""))


def same_owner(flagged: Mapping[str, str], candidates: Mapping[str, str]) -> dict[str, str]:
    owners: dict[str, str] = {}
    for hotkey, coldkey in sorted(flagged.items()):
        if coldkey:
            owners.setdefault(coldkey, hotkey)
    return {
        hotkey: owners[coldkey]
        for hotkey, coldkey in candidates.items()
        if hotkey not in flagged and coldkey and coldkey in owners
    }


@dataclass(slots=True)
class MinerModeRunner:
    config: EpochConfig
    context: EpochContext
    client: ServerClient
    wallet: Any
    hotkey: str
    docker: Docker
    services: Any
    tap: replaying.PromptTap
    host: SandboxHost
    inputs: items.InputsBundle
    labels: items.LabelsBundle
    mirror: dict[str, dict[str, Any]]
    leaves: dict[str, str]
    receipt_root: str
    close_block_hash: str
    profile: str
    server_key: str
    reporter: progress.Reporter
    chain: Any = None
    coldkeys: dict[str, str] = field(default_factory=dict)
    agent: probe_judge.ProbeAgent | None = None
    base_dirs: dict[str, Path] = field(default_factory=dict)
    known_public: set[str] = field(default_factory=set)
    reference_slm: SlmRun | None = None
    base_slm: dict[str, SlmRun] = field(default_factory=dict)
    reference_timing: spotcheck.ReferenceTiming | None = None
    no_reference: dict[str, str] = field(default_factory=dict)
    records: dict[str, MinerRecord] = field(default_factory=dict)
    outcomes: dict[str, ArtifactOutcome] = field(default_factory=dict)
    miner_transcripts: dict[str, dict[str, Any]] = field(default_factory=dict)
    transcript_shas: dict[str, str] = field(default_factory=dict)
    replays: dict[str, replaying.ReplayResult] = field(default_factory=dict)
    spot_checks: dict[str, spotcheck.SpotCheck] = field(default_factory=dict)
    canaries: dict[str, dict[str, int]] = field(default_factory=dict)
    fraud: dict[str, str] = field(default_factory=dict)
    coordinated: spotcheck.Coordinated | None = None
    spot_failures: dict[str, str] = field(default_factory=dict)
    parts: dict[str, duplicates.Entry] = field(default_factory=dict)
    own: own_checks.OwnChecks | None = None
    spot_sources: dict[str, dict[str, str]] = field(default_factory=dict)
    disagreements: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    conditions: arena_conditions.Conditions | None = None
    spec_digest: str = ""
    baseline_slm: SlmRun | None = None
    baseline_loaded: bool = False
    baseline_weights: str | None = None
    reviews: dict[str, penalties.Review] = field(default_factory=dict)
    verdicts: dict[str, penalties.Verdict] = field(default_factory=dict)
    plain_systems: dict[str, Any] = field(default_factory=dict)
    unzeroed: dict[str, dict[str, PoolScore]] = field(default_factory=dict)

    @property
    def policy(self) -> penalties.Policy:
        return penalties.Policy.from_definition(self.context.definition)

    @property
    def evaluation(self) -> dict[str, Any]:
        block = self.context.definition.get("evaluation") or {}
        return dict(block) if isinstance(block, Mapping) else {}

    @property
    def limits(self) -> Limits:
        return Limits.from_definition(self.context.definition, self.context.max_model_len)

    @property
    def ban_epochs(self) -> int:
        return spotcheck.ban_epochs(self.context.definition)

    @property
    def relay_allowance(self) -> int:
        return int(self.evaluation.get("relay_allowance_micros") or 0)

    def miner_dir(self, hotkey: str) -> Path:
        return self.config.mirror_dir / hotkey

    def close(self) -> None:
        self.reporter.close()
        self.services.stop()
        self.tap.stop()
        if self.agent is not None:
            self.agent.stop()
        if self.own is not None:
            self.own.close()
        self.docker.sweep()


def names_probe(definition: Mapping[str, Any]) -> bool:
    block = definition.get("evaluation") or {}
    return isinstance(block, Mapping) and isinstance(block.get("probe"), Mapping)


def start_probe_agent(
    config: EpochConfig, context: EpochContext, engine: Docker
) -> probe_judge.ProbeAgent:
    spec = probe_judge.ProbeSpec.from_definition(context.definition)
    model_file = probe_judge.fetch_probe(spec, config.cache_dir)
    images = (context.definition.get("evaluation") or {}).get("images") or {}
    llama = images.get("llama") if isinstance(images, Mapping) else None
    image = config.llama_image
    if isinstance(llama, Mapping) and llama.get("image") and llama.get("digest"):
        image = pinned(str(llama["image"]), str(llama["digest"]))
    engine.ensure_image(image)
    threads = int(config.extra.get("probe_threads") or probe_judge.LLAMA_THREADS)
    agent = probe_judge.ProbeAgent(
        engine,
        image,
        model_file.parent,
        "",
        max_tokens=spec.max_tokens,
        max_model_len=spec.max_input_tokens,
        backend=probe_judge.LLAMA_BACKEND,
        model_file=model_file.name,
        threads=threads,
    )
    agent.start(config.slm_ready_seconds)
    return agent


def start_miner_mode_probe(
    config: EpochConfig, context: EpochContext, engine: Docker
) -> probe_judge.ProbeAgent | None:
    if context.grader != compress.GRADER:
        return None
    grading = context.grading
    agent = start_probe_agent(config, context, engine) if names_probe(context.definition) else None
    tokenizer = str(grading.get("tokenizer") or "")
    tokenizer_revision = str(grading.get("tokenizer_revision") or "main")
    tokenizer_dir = (
        collect.download(tokenizer, tokenizer_revision, config.cache_dir)
        if tokenizer
        else context.reference.slm_dir
    )
    context.judge = compress.Judge(
        count_tokens=probe_judge.token_counter(tokenizer_dir),
        answer=agent.answer if agent is not None else None,
        pass_threshold=float(grading.get("pass_threshold") or 0.6),
        min_output_tokens=int(grading.get("min_output_tokens") or 1000),
        max_output_share=float(grading.get("max_output_share") or 0.05),
        max_output_tokens=int(grading.get("max_output_tokens") or 3072),
        headings=tuple(str(h) for h in grading.get("headings") or compress.HEADINGS),
        encode=probe_judge.token_ids(tokenizer_dir),
    )
    return agent


def reference_memory(context: EpochContext) -> int:
    max_len = context.max_model_len or DEFAULT_CONTEXT
    try:
        kv = kv_cache_bytes(context.reference.slm_dir, max_len)
    except (OSError, ParameterError):
        kv = 0
    return transcripts.computed_memory(
        context.reference.slm_parameters,
        transcripts.weight_format(context.reference.slm_dir),
        kv,
        context.definition,
    )


def reference_figures_from_labels(runner: MinerModeRunner) -> None:
    context = runner.context
    labels = runner.labels
    rows = list(labels.rows(SLM).values())
    if rows:
        runner.reference_slm = transcripts.reference_slm_run(
            context,
            rows,
            parameters=context.reference.slm_parameters,
            memory_bytes=reference_memory(context),
        )
    else:
        runner.no_reference[pools.SLM] = "the labels bundle carries no reference slm answers"
    for name in runner.base_dirs:
        base_rows = [r for r in labels.rows(BASE_ROWS).values() if r.model == name]
        if base_rows:
            runner.base_slm[name] = transcripts.reference_slm_run(
                context, base_rows, parameters=0, memory_bytes=0
            )
    if not labels.rows(SYSTEM):
        reason = "the labels bundle carries no reference system answers"
        runner.no_reference[pools.SYSTEM] = reason


def set_up_miner_mode(
    config: EpochConfig,
    client: ServerClient,
    chain: Any,
    context: EpochContext,
    files: Mapping[str, bytes],
    engine: Docker,
    *,
    wallet: Any,
    hotkey: str,
    reporter: progress.Reporter,
    conditions: arena_conditions.Conditions | None = None,
) -> MinerModeRunner:
    key = items.server_key(client)
    profile = CPU_PROFILE
    inputs_body, inputs_blob = items.fetch_inputs(client, config.arena_id, context.epoch_index, key)
    inputs = items.unpack_inputs(
        inputs_body, inputs_blob, epoch_seed=context.seed, work_dir=context.work_dir
    )
    labels = items.unpack_labels(files)
    receipts = signed_body(client, context, key, RECEIPTS_KIND)
    root = str(receipts.get("merkle_root") or "")
    leaves = {str(h): str(s).lower() for h, s in (receipts.get("leaves") or {}).items() if h and s}
    if transcripts.merkle_root(leaves) != root.lower():
        raise EpochError("the receipts document's leaves do not hash to its merkle root")
    warn_on_chain_root(chain, context, root)
    mirror_body = signed_body(client, context, key, MIRROR_KIND)
    mirror = mirrored_miners({"body": mirror_body})
    coldkeys = chain_coldkeys(chain)
    close_block = int(receipts.get("close_block") or inputs.close_block or 0)
    close_hash = chain.block_hash(close_block) if close_block else context.open_block_hash
    try:
        _check_host(context.definition)
        engine.ensure_image(config.gateway_image)
        engine.ensure_image(config.replayer_image)
    except (DockerError, EpochError) as exc:
        raise EpochError(str(exc)) from exc
    base_dirs = cached_bases(config, context)
    address = host_ip()
    listen = "0.0.0.0" if own_container() else address  # noqa: S104
    services = replaying.services_class()(listen, config.host_services_port)
    services.start()
    loopback = "127.0.0.1" if listen == "0.0.0.0" else address  # noqa: S104
    tap = replaying.PromptTap(
        listen, config.host_services_port + 1, f"http://{loopback}:{services.port}"
    )
    tap.start()
    agent: probe_judge.ProbeAgent | None = None
    try:
        agent = start_miner_mode_probe(config, context, engine)
    except (DockerError, probe_judge.JudgeError, collect.CollectError) as exc:
        services.stop()
        tap.stop()
        raise EpochError(str(exc)) from exc
    except Exception:
        services.stop()
        tap.stop()
        raise
    runner = MinerModeRunner(
        config=config,
        context=context,
        client=client,
        wallet=wallet,
        hotkey=hotkey,
        docker=engine,
        services=services,
        tap=tap,
        host=SandboxHost(config, engine, services, address),
        inputs=inputs,
        labels=labels,
        mirror=mirror,
        leaves=leaves,
        receipt_root=root,
        close_block_hash=close_hash,
        profile=profile,
        server_key=key,
        reporter=reporter,
        chain=chain,
        coldkeys=coldkeys,
        records=unmirrored_records(context, mirror_body, coldkeys),
        agent=agent,
        base_dirs=base_dirs,
        known_public=provenance.public_checkpoint_hashes(config.home / "public_checkpoints.json"),
        conditions=conditions,
    )
    coordinator_reference(runner)
    reference_figures_from_labels(runner)
    banned = {
        hotkey: coldkey or coldkey_of(context, coldkeys, hotkey)
        for hotkey, coldkey in banned_hotkeys(client, context).items()
    }
    entered = {hotkey: coldkey_of(context, coldkeys, hotkey) for hotkey in runner.mirror}
    for hotkey in banned:
        if runner.mirror.pop(hotkey, None) is not None:
            log.info("%s is banned this epoch and is left out", hotkey)
    for hotkey, owner in same_owner(banned, entered).items():
        if runner.mirror.pop(hotkey, None) is not None:
            log.info("%s shares a coldkey with the banned %s and is left out", hotkey, owner)
    runner.own = own_checks.start(
        config,
        context,
        engine,
        drafts={row.item_id: row.answer for row in labels.rows(SLM).values()},
        seeds=inputs.seeds(),
    )
    return runner


def ordered_miners(runner: MinerModeRunner) -> list[str]:
    blocks = {
        hotkey: _commit_block(runner.context.roster.get(hotkey) or {}) or _commit_block(entry)
        for hotkey, entry in runner.mirror.items()
    }
    return duplicates.commit_order(runner.chain, blocks)


def replayer_for(runner: MinerModeRunner) -> replaying.Replayer:
    context = runner.context
    budgets = context.budgets
    trees = runner.inputs.trees
    harness = trees.get("harness") or context.reference.harness_dir
    variants = (
        tuple(path for name, path in sorted(trees.items()) if name.startswith("variant-"))
        or context.reference.variant_dirs
    )
    return replaying.Replayer(
        docker=runner.docker,
        config=runner.config,
        context=context,
        services=runner.services,
        tap=runner.tap,
        host_ip=runner.host.host_ip,
        server_key=runner.server_key,
        replayer_image=runner.config.replayer_image,
        reference_harness_dir=harness,
        variant_dirs=variants,
        request_seconds=runner.config.request_seconds,
        seeds=runner.inputs.seeds(),
        drafts=runner.inputs.drafts,
        relay_allowance_micros=runner.relay_allowance,
        max_input_tokens=int(budgets.get("max_input_tokens") or 0),
        max_output_tokens=int(budgets.get("max_output_tokens") or 0),
        keep_prompts=False,
    )


def transcript_reason(runner: MinerModeRunner, hotkey: str, transcript: Mapping[str, Any]) -> str:
    entry = runner.mirror.get(hotkey) or {}
    reason = transcripts.verify(
        transcript,
        hotkey=hotkey,
        arena_id=runner.context.arena_id,
        epoch_index=runner.context.epoch_index,
        leaves=runner.leaves,
        root=runner.receipt_root,
        stand_ins=transcripts.stand_ins_of(runner.context.definition),
    )
    if reason:
        return reason
    for key in ("profile", "manifest_sha256", "weights_sha256"):
        wanted = str(entry.get(key) or "")
        if wanted and str(transcript.get(key, "")) != wanted:
            return f"transcript {key} differs from the mirror"
    return ""


def pull_weights(runner: MinerModeRunner, hotkey: str) -> Path | None:
    entry = runner.mirror.get(hotkey)
    record = runner.records.get(hotkey)
    if entry is None or record is None or record.artifact is None:
        return None
    files = _files_of(entry, SLM_DIR)
    if not any(_is_weight(name) for name in files):
        return None
    into = runner.miner_dir(hotkey) / SLM_DIR
    if not (into / ".complete").is_file():
        runner.reporter.post(hotkey, progress.FETCHING)
        materialise_tree(runner.client, files, into, weights=True)
    record.artifact.slm_dir = into
    return into


def miner_memory(runner: MinerModeRunner, artifact: Artifact) -> int:
    if artifact.slm_dir is None:
        return 0
    max_len = runner.context.max_model_len or int(
        (artifact.config.get("slm") or {}).get("max_context") or DEFAULT_CONTEXT
    )
    try:
        kv = kv_cache_bytes(artifact.slm_dir, max_len)
    except (OSError, ParameterError) as exc:
        log.warning("kv cache of %s unknown: %s", artifact.hotkey, exc)
        kv = 0
    return transcripts.computed_memory(
        artifact.slm_parameters,
        transcripts.weight_format(artifact.slm_dir),
        kv,
        runner.context.definition,
    )


def single_base(definition: Mapping[str, Any]) -> str:
    allowed = [str(base) for base in definition.get("allowed_bases") or []]
    return allowed[0] if len(allowed) == 1 else ""


def weight_digest(files: Mapping[str, str]) -> str:
    weights = {name: digest for name, digest in files.items() if _is_weight(name)}
    return weights_sha256(weights) if weights else ""


def parts_entry(hotkey: str, entry: Mapping[str, Any]) -> duplicates.Entry:
    has_weights = any(_is_weight(name) for name in _files_of(entry, SLM_DIR))
    router_files = {
        name: digest
        for name, digest in _files_of(entry, ARTIFACT_DIR).items()
        if name.startswith(f"{ROUTER}/")
    }
    harness = {
        name: digest
        for name, digest in _files_of(entry, ARTIFACT_DIR).items()
        if not _is_weight(name)
    }
    return duplicates.Entry(
        hotkey=hotkey,
        weights_sha256=str(entry.get("weights_sha256") or "") if has_weights else "",
        router_sha256=weight_digest(router_files),
        harness_sha256=duplicates.harness_sha256(harness, template_files.TEMPLATE_FILES),
    )


def note_code(runner: MinerModeRunner, record: MinerRecord, artifact: Artifact) -> None:
    problem = checks.code_problem(runner.context, artifact.artifact_dir)
    if problem:
        record.over_limits[SYSTEM] = problem


def model_sketch(runner: MinerModeRunner, hotkey: str, slm_dir: Path, base: str) -> None:
    name = single_base(runner.context.definition) or base
    base_dir = runner.base_dirs.get(name)
    if base_dir is None:
        log.warning("%s has no change sketch: base %s is not here", hotkey, name or "unknown")
        return
    try:
        runner.parts[hotkey].sketch = duplicates.sketch_weights(slm_dir, base_dir)
    except Exception as exc:
        log.warning("%s has no change sketch: %s", hotkey, exc)


def drop_weights(slm_dir: Path) -> None:
    (slm_dir / ".complete").unlink(missing_ok=True)
    for path in slm_dir.iterdir():
        if path.is_file() and _is_weight(path.name):
            path.unlink()


def slim_transcript(runner: MinerModeRunner, hotkey: str) -> None:
    held = runner.miner_transcripts.get(hotkey)
    if held is not None:
        kept = [row for row in transcripts.items_of(held) if str(row.get("pool", "")) == SLM]
        runner.miner_transcripts[hotkey] = {"items": kept}


def own_draw(runner: MinerModeRunner, hotkey: str) -> list[sampling.Drawn]:
    own = runner.own
    if own is None or not own.takes(runner.mirror.get(hotkey) or {}):
        return []
    try:
        drawn = own.draw_for(
            runner.client,
            runner.chain,
            hotkey,
            runner.transcript_shas[hotkey],
            runner.miner_transcripts[hotkey],
        )
    except Exception as exc:
        own.skip(hotkey, f"the sample was not drawn: {exc}")
        return []
    if not drawn:
        own.skip(hotkey, "the transcript holds no model calls to check")
    return drawn


def own_submit(
    runner: MinerModeRunner,
    hotkey: str,
    drawn: Sequence[sampling.Drawn],
    result: replaying.ReplayResult,
    slm_dir: Path,
) -> bool:
    own = runner.own
    if own is None or not drawn:
        return False
    sampled, skipped = sampling.paired(runner.context, drawn, result.prompts)
    if not sampled:
        own.skip(hotkey, "no sampled call could be rebuilt from its recorded prompt")
        return False
    entry = runner.mirror.get(hotkey) or {}
    return own.submit(
        own_checks.Job(
            hotkey=hotkey,
            sampled=sampled,
            skipped=skipped,
            slm_dir=slm_dir,
            weights_sha256=str(entry.get("weights_sha256") or ""),
            release=partial(drop_weights, slm_dir),
        )
    )


def prepare_miner(runner: MinerModeRunner, hotkey: str, replayer: replaying.Replayer) -> None:
    entry = runner.mirror[hotkey]
    runner.parts[hotkey] = parts_entry(hotkey, entry)
    record = MinerRecord(
        hotkey,
        str(
            runner.context.roster.get(hotkey, {}).get("coldkey") or runner.coldkeys.get(hotkey, "")
        ),
        str(entry.get("artifact_sha") or ""),
        _commit_block(runner.context.roster.get(hotkey) or {}),
    )
    runner.records[hotkey] = record
    runner.reporter.post(hotkey, progress.FETCHING)
    try:
        artifact_dir = materialise_tree(
            runner.client,
            _files_of(entry, ARTIFACT_DIR),
            runner.miner_dir(hotkey) / ARTIFACT_DIR,
            weights=False,
        )
        slm_files = _files_of(entry, SLM_DIR)
        slm_dir = (
            materialise_tree(
                runner.client, slm_files, runner.miner_dir(hotkey) / SLM_DIR, weights=False
            )
            if slm_files
            else None
        )
        record.artifact = artifact_from_mirror(
            runner.context,
            entry,
            hotkey=hotkey,
            coldkey=record.coldkey,
            artifact_dir=artifact_dir,
            slm_dir=slm_dir,
        )
        problem = checks.rules_problem(runner.context, entry, slm_dir)
        if problem:
            record.failure = f"rules: {problem}"
            log.info("%s refused: %s", hotkey, record.failure)
            return
        note_code(runner, record, record.artifact)
        sha = runner.leaves.get(hotkey, "")
        if not sha:
            raise EpochError("no transcript receipt under the Freeze 2 root")
        transcript = transcripts.fetch(runner.client, sha, runner.context.work_dir)
        reason = transcript_reason(runner, hotkey, transcript)
        if reason:
            raise EpochError(reason)
        runner.miner_transcripts[hotkey] = transcript
        runner.transcript_shas[hotkey] = sha
    except AccessRefused:
        raise
    except (EpochError, transcripts.TranscriptError, ServerError, OSError) as exc:
        record.failure = f"replay: {exc}"
        log.info("%s not replayed: %s", hotkey, exc)
        runner.reporter.post(hotkey, progress.REPLAYED, detail={"ok": False})
        return
    runner.reporter.post(hotkey, progress.CHECKING)
    artifact = record.artifact
    drawn = own_draw(runner, hotkey)
    count = replaying.token_counter(artifact.slm_dir) if artifact.slm_dir else None
    try:
        result = replayer.replay(
            runner.miner_transcripts[hotkey],
            artifact_dir=artifact.artifact_dir,
            has=artifact.has,
            count_tokens=count,
            keep=own_checks.kept(drawn),
        )
    except Exception as exc:
        result = replaying.ReplayResult(ok=False).fail("", 0, f"replayer: {exc}")
    runner.replays[hotkey] = result
    runner.reporter.post(hotkey, progress.REPLAYED, detail={"ok": result.ok})
    if not result.ok:
        record.failure = f"replay: {result.reason}"
        log.info("%s replay failed: %s", hotkey, result.reason)
        return
    try:
        slm_dir = pull_weights(runner, hotkey)
    except (ServerError, EpochError, OSError, RuntimeError) as exc:
        record.failure = f"mirror: {exc}"
        log.warning("%s weights not pulled: %s", hotkey, exc)
        return
    if slm_dir is None:
        return
    try:
        artifact.slm_parameters = model_parameters(slm_dir)
    except ParameterError as exc:
        record.failure = f"weights: {exc}"
        return
    record.weights_digest = str(entry.get("weights_sha256") or "")
    outcome = runner.outcomes.setdefault(hotkey, ArtifactOutcome(hotkey=hotkey))
    outcome.provenance = provenance.check(
        slm_dir,
        base_dirs=runner.base_dirs,
        known_public=runner.known_public,
        fallback=str(entry.get("base_model") or ""),
    )
    record.provenance = dict(outcome.provenance)
    model_sketch(runner, hotkey, slm_dir, str(record.provenance.get("declared_base") or ""))
    record.file_issue = checks.file_problem(runner.context, artifact)
    record.memory_bytes = miner_memory(runner, artifact)
    checks.labels(slm_dir)
    if not own_submit(runner, hotkey, drawn, result, slm_dir):
        drop_weights(slm_dir)


def outcome_of(
    runner: MinerModeRunner,
    hotkey: str,
    record: MinerRecord,
    result: replaying.ReplayResult,
) -> ArtifactOutcome:
    artifact = record.artifact
    parameters = artifact.slm_parameters if artifact is not None else 0
    return transcripts.to_outcome(
        runner.context,
        hotkey,
        runner.miner_transcripts[hotkey],
        runner.labels,
        result,
        parameters=parameters,
        memory_bytes=record.memory_bytes,
        token_price=runner.context.token_price(
            parameters or runner.context.reference.slm_parameters
        ),
    )


def read_reviews(runner: MinerModeRunner) -> dict[str, penalties.Review]:
    context = runner.context
    document = runner.client.document(context.arena_id, context.epoch_index, penalties.REVIEWS)
    if document is None:
        return {}
    items.verify_document(document, runner.server_key)
    found = penalties.reviews_of(dict(document.get("body") or {}))
    log.info("%d review outcomes read", len(found))
    return found


def penalised_rows(runner: MinerModeRunner, hotkey: str, result: replaying.ReplayResult) -> None:
    if not runner.policy.on:
        return
    review = runner.reviews.get(hotkey)
    if review is not None and review.confirmed:
        for key in result.system_rows:
            if review.covers(key[0]):
                result.row_codes.setdefault(key, set()).add(penalties.R3)
    broken = penalties.broken_items(result.row_codes)
    for key in sorted(result.system_rows):
        codes = broken.get(key[0])
        if codes and key not in result.item_failures:
            result.item_failures[key] = f"{', '.join(codes)}: the item breaks a harness rule"
            result.penalty_failures.add(key)


def overall(scores: Sequence[PoolScore]) -> float:
    return sum(
        pools.POOL_SHARES.get(found.pool, 0.0) * found.score
        for found in scores
        if found.eligible and found.score > 0
    )


def before_scores(runner: MinerModeRunner, record: MinerRecord) -> list[PoolScore]:
    swapped = dict(runner.unzeroed.get(record.hotkey) or {})
    plain = runner.plain_systems.get(record.hotkey)
    if plain is not None:
        rules = score.Rules.from_definition(runner.context.definition)
        swapped[SYSTEM] = score.system_score(plain, min_items=rules.minimum(SYSTEM))
    found = [swapped.get(pool_score.pool, pool_score) for pool_score in record.scores]
    if record.conditions:
        found = arena_conditions.gate(found, record.conditions)
    return found


def note_verdict(runner: MinerModeRunner, record: MinerRecord) -> None:
    policy = runner.policy
    if not policy.on:
        return
    fraud = record.failure if record.failure.startswith("fraud:") else ""
    if record.failure and not fraud:
        return
    result = runner.replays.get(record.hotkey) or replaying.ReplayResult(ok=True)
    verdict = penalties.judge(
        result.row_codes,
        system_items=len({item_id for item_id, _ in result.system_rows}),
        answered=result.answered,
        cut_percent=runner.limits.own_cap_cut_percent,
        policy=policy,
        review=runner.reviews.get(record.hotkey),
        earlier=(record.claim or penalties.REASONS[penalties.R5]) if record.duplicates else "",
        banned=fraud,
    )
    if not record.failure:
        verdict.score_before = overall(before_scores(runner, record))
        if verdict.tier == penalties.PENALISED and policy.score_cut_percent > 0:
            record.scores = penalties.cut_scores(record.scores, policy.score_cut_percent)
            verdict.why.append(f"the entry keeps {100 - policy.score_cut_percent:g}% of its score")
        verdict.score_after = overall(record.scores)
    runner.verdicts[record.hotkey] = verdict


def grade_miner(runner: MinerModeRunner, hotkey: str) -> ArtifactOutcome | None:
    record = runner.records[hotkey]
    artifact = record.artifact
    result = runner.replays.get(hotkey)
    if record.failure or artifact is None or result is None or not result.ok:
        return None
    runner.reporter.post(hotkey, progress.SCORING)
    kept = runner.outcomes.get(hotkey)
    penalised_rows(runner, hotkey, result)
    outcome = outcome_of(runner, hotkey, record, result)
    if runner.policy.on and (result.penalty_failures or result.extra_cost_micros):
        plain = dataclasses.replace(
            result,
            item_failures={
                key: why
                for key, why in result.item_failures.items()
                if key not in result.penalty_failures
            },
            extra_cost_micros={},
        )
        runner.plain_systems[hotkey] = outcome_of(runner, hotkey, record, plain).system
    if kept is not None:
        outcome.provenance = kept.provenance
    runner.outcomes[hotkey] = outcome
    record.drafts = outcome.slm.drafts() if outcome.slm is not None else None
    note_checks_for(runner, record)
    return outcome


def note_checks_for(runner: MinerModeRunner, record: MinerRecord) -> None:
    if record.artifact is None:
        return
    outcome = runner.outcomes.get(record.hotkey)
    spot = runner.spot_checks.get(record.hotkey)
    try:
        record.checks = checks.build(
            runner.context,
            record.artifact,
            claim=record.claim,
            found=record.provenance or None,
            run=outcome.slm if outcome is not None else None,
            memory_ok=spot.memory_ok if spot is not None else True,
            speed_ok=spot.envelope_ok if spot is not None and spot.memory_ok else None,
            file_issue=record.file_issue,
        )
    except Exception as exc:
        log.debug("%s checks not listed: %s", record.hotkey, exc)


def apply_spot_check(
    outcome: ArtifactOutcome, spot: spotcheck.SpotCheck, transcript: Mapping[str, Any]
) -> None:
    run = outcome.slm
    if run is None:
        return
    if spot.ttft_p95_ms:
        run.ttft_p95_ms = spot.ttft_p95_ms
    if spot.tpot_p95_ms:
        run.tpot_p95_ms = spot.tpot_p95_ms
    if spot.vram_peak_bytes:
        run.vram_peak_bytes = spot.vram_peak_bytes
    if outcome.system is not None:
        outcome.system.model_ttft_ms = run.ttft_p95_ms
        outcome.system.model_tpot_ms = run.tpot_p95_ms
    first_seq = {
        str(row.get("item_id", "")): int((transcripts.slm_calls(row) or [{}])[0].get("seq") or 0)
        for row in transcripts.items_of(transcript)
        if str(row.get("pool", "")) == SLM
    }
    for item in [*run.runs, *run.twins]:
        timing = spot.timing.get((item.item_id, first_seq.get(item.item_id, 0)))
        if timing is not None:
            item.ttft_ms, item.tpot_ms = timing
            item.latency_ms = timing[0] + timing[1] * max(0, item.completion_tokens - 1)


def epoch_end(runner: MinerModeRunner) -> int:
    try:
        found = runner.client.epoch(runner.context.arena_id, runner.context.epoch_index) or {}
    except Exception as exc:
        log.warning("the epoch window was not read: %s", exc)
        return 0
    return int((found.get("window") or {}).get("end_block") or 0)


def coordinator_deadline(runner: MinerModeRunner, end: int) -> int:
    margin = int(
        runner.config.extra.get("coordinator_margin_blocks") or spotcheck.DEFAULT_MARGIN_BLOCKS
    )
    return max(0, end - margin) if end else 0


def head_block(runner: MinerModeRunner) -> int:
    try:
        return int(runner.chain.block()) if runner.chain is not None else 0
    except Exception as exc:
        log.debug("head block not read: %s", exc)
        return 0


def fetch_coordinated(runner: MinerModeRunner) -> spotcheck.Coordinated | None:
    context = runner.context
    return spotcheck.fetch(
        runner.client, context.arena_id, context.epoch_index, runner.server_key, runner.leaves
    )


def read_coordinated(runner: MinerModeRunner) -> spotcheck.Coordinated | None:
    context = runner.context
    return spotcheck.read(
        runner.client, context.arena_id, context.epoch_index, runner.server_key, runner.leaves
    )


def still_waiting(runner: MinerModeRunner, until: int, head: int, give_up: float) -> bool:
    if runner.config.dry_run:
        return False
    if not until:
        return time.monotonic() < give_up
    return head < until


def poll_coordinator(
    runner: MinerModeRunner, ready: Callable[[spotcheck.Coordinated], bool], what: str
) -> spotcheck.Coordinated | None:
    end = 0
    poll = int(
        runner.config.extra.get("coordinator_poll_seconds") or spotcheck.DEFAULT_POLL_SECONDS
    )
    give_up = time.monotonic() + float(
        runner.config.extra.get("coordinator_wait_seconds") or COORDINATOR_WAIT_SECONDS
    )
    while True:
        end = end or epoch_end(runner)
        deadline = coordinator_deadline(runner, end)
        head = head_block(runner)
        try:
            found = read_coordinated(runner)
        except spotcheck.SpotCheckError as exc:
            if not still_waiting(runner, end, head, give_up):
                log.warning("block %d: %s; taken as no report", head, exc)
                return None
            log.warning("block %d: %s; read again", head, exc)
        else:
            if found is not None and ready(found):
                return found
            if not still_waiting(runner, deadline, head, give_up):
                return found
            log.info(
                "block %d: waiting for the coordinator's %s until block %d", head, what, deadline
            )
        time.sleep(max(10, poll))


def wait_for_coordinator(runner: MinerModeRunner) -> spotcheck.Coordinated | None:
    if not runner.leaves:
        return fetch_coordinated(runner)
    wanted = {h for h, r in runner.records.items() if not r.failure and h in runner.outcomes}
    return poll_coordinator(
        runner,
        lambda found: found.reported and (found.complete or all(found.covers(h) for h in wanted)),
        f"spot checks of {len(wanted)} miners",
    )


def coordinator_missing(runner: MinerModeRunner) -> bool:
    return bool(runner.leaves) and (runner.coordinated is None or not runner.coordinated.reported)


def reference_row(runner: MinerModeRunner, row: Mapping[str, Any]) -> items.RedoRow | None:
    context = runner.context
    pool = str(row.get("pool") or "")
    item_id = str(row.get("item_id") or "")
    answer = str(row.get("answer") if row.get("answer") is not None else "")
    correct = bool(row.get("correct"))
    if pool in GRADED_REFERENCE_POOLS:
        item = transcripts.items_by_id(context).get(item_id)
        correct = item is not None and context.grade(item, answer).success
    try:
        return items.RedoRow(
            item_id=item_id,
            pool=pool,
            correct=correct,
            cost_micros=int(row.get("cost_micros") or 0),
            latency_ms=float(row.get("latency_ms") or 0.0),
            answer=answer,
            model=str(row.get("model") or ""),
            ttft_ms=float(row.get("ttft_ms") or 0.0),
            tpot_ms=float(row.get("tpot_ms") or 0.0),
            revision=str(row.get("revision") or ""),
        )
    except (TypeError, ValueError) as exc:
        log.warning("a reference row for %s was not read: %s", item_id, exc)
        return None


def add_reference_rows(runner: MinerModeRunner, found: spotcheck.Coordinated) -> None:
    held = {(row.pool, row.item_id) for row in runner.labels.redo}
    added = 0
    for key, raw in sorted(found.rows.items()):
        if key in held:
            continue
        try:
            row = reference_row(runner, raw)
        except Exception as exc:
            log.warning("the reference answer %s was not graded: %s", key, exc)
            continue
        if row is not None:
            runner.labels.redo.append(row)
            added += 1
    log.info("%d reference answers came from the coordinator", added)


def coordinator_reference(runner: MinerModeRunner) -> None:
    rows_missing = any(not runner.labels.rows(pool) for pool in REFERENCE_POOLS) or (
        separate_baseline(runner) and not baseline_rows(runner)
    )
    drafts_missing = not runner.inputs.drafts and bool(runner.context.items.items(ESCALATION))
    if not rows_missing and not drafts_missing:
        return
    found = poll_coordinator(
        runner,
        lambda seen: seen.rows_complete if rows_missing else seen.drafts_complete,
        "reference answers",
    )
    if found is None:
        log.warning("the coordinator published no reference answers")
        return
    if drafts_missing and found.drafts_complete:
        runner.inputs.drafts = dict(found.drafts)
    if not rows_missing:
        return
    if not found.rows_complete:
        log.error("the coordinator's reference answers are incomplete and are not used")
        return
    add_reference_rows(runner, found)


def join_own(runner: MinerModeRunner) -> None:
    own = runner.own
    if own is None:
        return
    end = 0
    poll = int(
        runner.config.extra.get("coordinator_poll_seconds") or spotcheck.DEFAULT_POLL_SECONDS
    )
    give_up = time.monotonic() + float(
        runner.config.extra.get("coordinator_wait_seconds") or COORDINATOR_WAIT_SECONDS
    )

    def waiting() -> bool:
        nonlocal end
        if runner.config.dry_run:
            return time.monotonic() < give_up
        end = end or epoch_end(runner)
        return still_waiting(runner, coordinator_deadline(runner, end), head_block(runner), give_up)

    own.join(waiting, float(max(10, poll)))


def take_reference_timing(runner: MinerModeRunner, timing: spotcheck.ReferenceTiming) -> None:
    runner.reference_timing = timing
    if runner.reference_slm is not None:
        if timing.ttft_p95_ms:
            runner.reference_slm.ttft_p95_ms = timing.ttft_p95_ms
        if timing.tpot_p95_ms:
            runner.reference_slm.tpot_p95_ms = timing.tpot_p95_ms
        if timing.vram_peak_bytes:
            runner.reference_slm.vram_peak_bytes = timing.vram_peak_bytes


def spot_hotkeys(runner: MinerModeRunner, found: spotcheck.Coordinated | None) -> list[str]:
    listed = list(found.spot_checks) if found is not None else []
    if runner.own is not None:
        listed += [h for h in sorted(runner.own.results) if h not in listed]
    return listed


def chosen_spot(
    runner: MinerModeRunner, hotkey: str, found: spotcheck.Coordinated | None
) -> spotcheck.SpotCheck | None:
    spot = found.spot_checks.get(hotkey) if found is not None else None
    timing = found.reference if found is not None else None
    source = own_checks.COORDINATOR if spot is not None else ""
    figures = own_checks.sources(source, source, source)
    if runner.own is not None:
        flags = found.flags.get(hotkey, []) if found is not None else []
        spot, figures, runner.disagreements[hotkey] = runner.own.combine(hotkey, spot, flags)
        timing = runner.own.timing_for(figures) or timing
    if spot is None:
        return None
    if timing is not None:
        spot.reference_ttft_p95_ms = timing.ttft_p95_ms
        spot.reference_tpot_p95_ms = timing.tpot_p95_ms
        spot.reference_vram_peak_bytes = timing.vram_peak_bytes
    runner.spot_sources[hotkey] = figures
    return spot


def coordinator_phase(runner: MinerModeRunner) -> None:
    join_own(runner)
    found = wait_for_coordinator(runner)
    runner.coordinated = found
    if coordinator_missing(runner):
        log.warning(
            "no coordinator report came by the spot check deadline; "
            "the last settled weights are kept"
        )
    if found is None and runner.own is None:
        return
    if found is not None:
        runner.spot_failures = {h: why for h, why in found.failures.items() if h in runner.records}
        if found.reference is not None:
            take_reference_timing(runner, found.reference)
    for hotkey in spot_hotkeys(runner, found):
        record = runner.records.get(hotkey)
        outcome = runner.outcomes.get(hotkey)
        transcript = runner.miner_transcripts.get(hotkey)
        if record is None or record.failure or outcome is None or transcript is None:
            continue
        spot = chosen_spot(runner, hotkey, found)
        if spot is None:
            continue
        runner.spot_checks[hotkey] = spot
        apply_spot_check(outcome, spot, transcript)
        note_checks_for(runner, record)
        runner.reporter.post(
            hotkey, progress.SPOT_CHECKED, detail={"matched": spot.matched, "calls": spot.calls}
        )
    if found is None:
        return
    for hotkey, canary in found.canaries.items():
        runner.canaries[hotkey] = dict(canary)
    log.info(
        "coordinator: %d spot checks, %s",
        len(found.spot_checks),
        "complete" if found.complete else "partial",
    )


def collect_fraud(runner: MinerModeRunner) -> None:
    context = runner.context
    index = context.epoch_index
    runner.fraud = {}
    for past in range(max(0, index - runner.ban_epochs + 1), index + 1):
        found = (
            runner.coordinated
            if past == index
            else spotcheck.fetch(runner.client, context.arena_id, past, runner.server_key)
        )
        if found is None:
            continue
        for hotkey in found.flags:
            standing = found.standing(hotkey)
            if standing:
                runner.fraud.setdefault(hotkey, standing[0].label())
    if runner.own is not None:
        for hotkey, label in runner.own.fraud(index).items():
            runner.fraud.setdefault(hotkey, label)
    flagged = {h: coldkey_of(context, runner.coldkeys, h) for h in runner.fraud}
    entered = {
        h: record.coldkey or coldkey_of(context, runner.coldkeys, h)
        for h, record in runner.records.items()
    }
    for hotkey, owner in same_owner(flagged, entered).items():
        runner.fraud[hotkey] = f"same coldkey as {owner}"
    for hotkey, label in runner.fraud.items():
        record = runner.records.get(hotkey)
        if record is not None and not record.failure:
            record.failure = f"fraud: {label}"
            log.warning("%s zeroed on the coordinator's evidence %s", hotkey, label)


def zero_score(held: PoolScore | None, pool: str, reason: str) -> PoolScore:
    n = held.n if held is not None else 0
    return PoolScore(pool, 0.0, 0.0, 0.0, n, False, {"reason": reason})


def zero_unchecked(
    runner: MinerModeRunner, record: MinerRecord, found: dict[str, PoolScore]
) -> None:
    if record.hotkey in runner.spot_checks:
        return
    why = runner.spot_failures.get(record.hotkey) or "the coordinator sent no row"
    for pool in pools.SPOT_CHECKED:
        if pool in found:
            found[pool] = zero_score(found[pool], pool, f"{spotcheck.NO_SPOT_CHECK}: {why}")


def scoring_reference(runner: MinerModeRunner, held: SlmRun, hotkey: str) -> SlmRun:
    figures = runner.spot_sources.get(hotkey) or {}
    timing = runner.own.timing_for(figures) if runner.own is not None else None
    if timing is None:
        return held
    return dataclasses.replace(
        held,
        ttft_p95_ms=timing.ttft_p95_ms or held.ttft_p95_ms,
        tpot_p95_ms=timing.tpot_p95_ms or held.tpot_p95_ms,
        vram_peak_bytes=timing.vram_peak_bytes or held.vram_peak_bytes,
    )


def frozen_definition(client: ServerClient, context: EpochContext) -> tuple[dict[str, Any], str]:
    document = client.document(context.arena_id, context.epoch_index, SPEC_DOCUMENT)
    if document is None:
        return dict(context.definition), ""
    try:
        items.verify_document(document, items.server_key(client))
    except items.ReleaseError as exc:
        raise EpochError(f"the epoch's spec document is not trusted: {exc}") from exc
    body = dict(document.get("body") or {})
    held = body.get("definition")
    if not isinstance(held, Mapping) or body.get("spec_digest") != arena_conditions.digest(held):
        raise EpochError("the epoch's spec document does not match its fingerprint")
    return dict(held), str(body["spec_digest"])


def epoch_conditions(
    client: ServerClient, context: EpochContext
) -> tuple[arena_conditions.Conditions | None, str]:
    definition, spec_digest = frozen_definition(client, context)
    return arena_conditions.load(definition), spec_digest


def report_needs_update(
    config: EpochConfig,
    client: ServerClient,
    context: EpochContext,
    problem: arena_conditions.NeedsUpdate,
) -> None:
    log.error(
        "arena %s epoch %d is not scored here: %s",
        context.arena_id,
        context.epoch_index,
        problem,
    )
    if config.dry_run:
        return
    try:
        client.report_status(
            {
                "arena_id": context.arena_id,
                "epoch_index": int(context.epoch_index),
                "status": NEEDS_UPDATE,
                "release": RELEASE_VERSION,
                "unknown_metrics": list(problem.names),
            }
        )
    except ServerError as exc:
        log.warning("the server did not take the needs update status: %s", exc)


def condition_results(
    slm: SlmRun | None,
    system: Any = None,
    *,
    name: str = "",
    weights_sha256: str = "",
    commit_block: int = 0,
) -> Results:
    runs: dict[str, tuple[Any, ...]] = {}
    figures: dict[str, float] = {}
    if slm is not None:
        runs[SLM] = tuple(slm.runs)
        figures = {
            "pass_rate": slm.pass_rate,
            "twin_rate": slm.twin_rate,
            "ttft_p95_ms": slm.ttft_p95_ms,
            "tpot_p95_ms": slm.tpot_p95_ms,
            "vram_peak_bytes": float(slm.vram_peak_bytes),
            "parameters": float(slm.parameters),
        }
    for floor in getattr(system, "floors", None) or []:
        runs[f"{SYSTEM}/{floor.floor:g}"] = tuple(floor.runs)
    return Results(
        runs=runs,
        figures=figures,
        name=name,
        weights_sha256=weights_sha256,
        commit_block=commit_block,
    )


def separate_baseline(runner: MinerModeRunner) -> bool:
    held = runner.conditions
    if held is None or not held.needs_baseline:
        return False
    references = dict(runner.context.definition.get("references") or {})
    named = (str(references.get("slm") or ""), str(references.get("slm_revision") or ""))
    return (held.model, held.revision) != named


def baseline_rows(runner: MinerModeRunner) -> list[items.RedoRow]:
    held = runner.conditions
    if held is None:
        return []
    return [
        row
        for row in runner.labels.rows(BASELINE_ROWS).values()
        if row.model == held.model and row.revision in ("", held.revision)
    ]


def baseline_weights(runner: MinerModeRunner) -> str:
    held = runner.conditions
    if held is None:
        return ""
    if runner.baseline_weights is None:
        try:
            runner.baseline_weights = collect.hub_weights_sha256(held.model, held.revision)
        except collect.CollectError as exc:
            log.warning("the baseline's weights hash is unknown: %s", exc)
            runner.baseline_weights = ""
    return runner.baseline_weights


def baseline_results(runner: MinerModeRunner, hotkey: str) -> Results | None:
    held = runner.conditions
    if held is None:
        return None
    if not separate_baseline(runner):
        if runner.reference_slm is None:
            return None
        run: SlmRun | None = scoring_reference(runner, runner.reference_slm, hotkey)
    else:
        if not runner.baseline_loaded:
            rows = baseline_rows(runner)
            runner.baseline_slm = (
                transcripts.reference_slm_run(runner.context, rows, parameters=0, memory_bytes=0)
                if rows
                else None
            )
            runner.baseline_loaded = True
        run = runner.baseline_slm
    if run is None:
        return None
    return condition_results(
        run, name=f"{held.model}@{held.revision}", weights_sha256=baseline_weights(runner)
    )


def submission_results(runner: MinerModeRunner, record: MinerRecord) -> Results | None:
    outcome = runner.outcomes.get(record.hotkey)
    if outcome is None:
        return None
    return condition_results(
        outcome.slm,
        outcome.system,
        name=record.hotkey,
        weights_sha256=record.weights_digest,
        commit_block=record.commit_block,
    )


def earlier_results(runner: MinerModeRunner, record: MinerRecord) -> tuple[Results, ...]:
    mine = (record.commit_block, record.hotkey)
    found = [
        held
        for other in runner.records.values()
        if (other.commit_block, other.hotkey) < mine
        and (held := submission_results(runner, other)) is not None
    ]
    return tuple(sorted(found, key=lambda r: (r.commit_block, r.name)))


def apply_conditions(runner: MinerModeRunner, record: MinerRecord) -> None:
    held = runner.conditions
    submission = submission_results(runner, record)
    if held is None or submission is None or not record.scores:
        return
    judge = runner.context.judge
    tools: dict[str, Any] = {
        "items": transcripts.items_by_id(runner.context),
        "grading": runner.context.grading,
        "max_tokens": runner.context.max_tokens,
    }
    if judge is not None:
        tools["headings"] = judge.headings
        if judge.encode is not None:
            tools["tokenize"] = judge.encode
    evidence = Evidence(
        subject=submission,
        baseline=baseline_results(runner, record.hotkey),
        earlier=earlier_results(runner, record),
        tools=tools,
    )
    record.conditions = arena_conditions.evaluate(held, evidence)
    record.scores = arena_conditions.gate(record.scores, record.conditions)
    if held.rank_metric:
        record.scores = ranked_scores(held, record.scores, Evidence(submission, tools=tools))


def ranked_scores(
    held: arena_conditions.Conditions, scores: Sequence[PoolScore], evidence: Evidence
) -> list[PoolScore]:
    found: list[PoolScore] = []
    for pool_score in scores:
        if pool_score.pool != SLM or not pool_score.eligible:
            found.append(pool_score)
            continue
        try:
            value = held.rank(evidence)
        except Exception as exc:
            log.warning("the rank metric failed: %s", exc)
            value = 0.0
        found.append(dataclasses.replace(pool_score, score=value if value is not None else 0.0))
    return found


def miner_mode_scores(runner: MinerModeRunner, record: MinerRecord) -> list[PoolScore]:
    context = runner.context
    artifact = record.artifact
    outcome = runner.outcomes.get(record.hotkey)
    if artifact is None or outcome is None:
        return []
    rules = score.Rules.from_definition(context.definition)
    found: dict[str, PoolScore] = {}
    if outcome.slm is not None and runner.reference_slm is not None and artifact.slm_dir:
        envelope = checks.Envelope.of(context)
        spot = runner.spot_checks.get(record.hotkey)
        problem = record.file_issue
        sized = envelope.sized(artifact.slm_parameters) and not problem
        fits = envelope.fits(outcome.slm) and (spot.memory_ok if spot is not None else True)
        fast = spot.envelope_ok if spot is not None else True
        if rules.per_item_envelope:
            gate, envelope_ok = sized, fits and fast
        else:
            gate, envelope_ok = sized and fits and fast, True
        prov = outcome.provenance
        found[SLM] = _beats_base(
            score.slm_score(
                outcome.slm,
                scoring_reference(runner, runner.reference_slm, record.hotkey),
                gate_ok=gate,
                provenance_ok=bool(prov.get("passed")),
                base=runner.base_slm.get(str(prov.get("declared_base", ""))),
                min_items=rules.minimum(SLM),
                rules=rules,
                envelope_ok=envelope_ok,
                max_tokens=runner.context.max_tokens,
            )
        )
        if problem:
            found[SLM].detail["reason"] = problem
    if outcome.system is not None:
        found[SYSTEM] = score.system_score(outcome.system, min_items=rules.minimum(SYSTEM))
    zero_unchecked(runner, record, found)
    for pool, reason in record.over_limits.items():
        found[pool] = zero_score(found.get(pool), pool, reason)
    runner.unzeroed[record.hotkey] = {
        pool: found[pool] for pool in record.duplicates if pool in found
    }
    for pool, earlier in record.duplicates.items():
        reason = duplicate_reason(record, earlier)
        found[pool] = zero_score(found.get(pool), pool, reason)
    ordered = [found[pool] for pool in pools.POOLS if pool in found]
    for pool, reason in runner.no_reference.items():
        if pool in found or pool not in pools.POOLS:
            continue
        if pool == pools.SYSTEM or pool in artifact.has:
            ordered.append(
                PoolScore(pool, 0.0, 0.0, 0.0, 0, False, {"reason": f"no reference: {reason}"})
            )
    return ordered


def router_base(runner: MinerModeRunner) -> Path | None:
    references = dict(runner.context.definition.get("references") or {})
    repo = str(references.get("router_base") or "")
    if not repo:
        log.info("the arena names no router base; routers are compared by hash only")
        return None
    try:
        return collect.download(
            repo, str(references.get("router_base_revision") or "main"), runner.config.cache_dir
        )
    except Exception as exc:
        log.warning("the router base %s was not fetched: %s", repo, exc)
        return None


def note_router_size(runner: MinerModeRunner, record: MinerRecord, artifact: Artifact) -> None:
    problem = checks.router_problem(
        artifact.artifact_dir / ROUTER, runner.limits.router_max_parameters
    )
    if problem:
        record.over_limits[SYSTEM] = problem


def pull_router_weights(runner: MinerModeRunner) -> None:
    base = router_base(runner)
    for hotkey, record in runner.records.items():
        artifact = record.artifact
        if record.failure or artifact is None or "router" not in artifact.has:
            continue
        entry = runner.mirror.get(hotkey) or {}
        try:
            materialise_tree(
                runner.client,
                _files_of(entry, ARTIFACT_DIR),
                runner.miner_dir(hotkey) / ARTIFACT_DIR,
                weights=True,
            )
        except (ServerError, EpochError, OSError) as exc:
            log.warning("%s router weights not pulled: %s", hotkey, exc)
            continue
        note_router_size(runner, record, artifact)
        if base is None or hotkey not in runner.parts:
            continue
        try:
            runner.parts[hotkey].router_sketch = duplicates.sketch_weights(
                artifact.artifact_dir / ROUTER, base
            )
        except Exception as exc:
            log.warning("%s router has no change sketch: %s", hotkey, exc)


def outputs_checked(spot: spotcheck.SpotCheck | None, outputs: Mapping[str, Sequence[int]]) -> bool:
    if spot is None or spot.mismatched or spot.unsettled or not spot.matched:
        return False
    return any(item_id in outputs for item_id, _ in spot.timing)


def duplicate_reason(record: MinerRecord, earlier: str) -> str:
    if record.shared_harness:
        return f"shares its harness with {record.shared_harness[0]}, which committed earlier"
    return f"duplicates the earlier submission by {earlier}"


def duplicates_phase(runner: MinerModeRunner, queue: Sequence[str]) -> None:
    entries: list[duplicates.Entry] = []
    for hotkey in queue:
        part = runner.parts.get(hotkey) or duplicates.Entry(hotkey=hotkey)
        record = runner.records.get(hotkey)
        artifact = record.artifact if record is not None else None
        if artifact is not None and ROUTER not in artifact.has:
            part.router_sha256 = ""
        held = runner.miner_transcripts.get(hotkey)
        clean = record is not None and not record.failure
        part.outputs = duplicates.outputs_of(held) if clean and held is not None else {}
        part.outputs_checked = outputs_checked(runner.spot_checks.get(hotkey), part.outputs)
        entries.append(part)
    zeroed = duplicates.compare(entries)
    owners = {e.hotkey: coldkey_of(runner.context, runner.coldkeys, e.hotkey) for e in entries}
    earlier = duplicates.load_earlier(runner.inputs.trees.get(duplicates.EARLIER_TREE))
    later = [e for e in entries if e.hotkey not in zeroed]
    for hotkey, model in duplicates.copied_earlier(later, owners, earlier).items():
        zeroed[hotkey] = dict.fromkeys(duplicates.POOLS_OF[duplicates.MODEL], model.label)
    shared = duplicates.shared_harness(entries) if runner.limits.shared_harness_out else {}
    sharers = duplicates.later_sharers(
        shared, {hotkey: record.commit_block for hotkey, record in runner.records.items()}
    )
    for hotkey, first in sharers.items():
        zeroed[hotkey] = dict.fromkeys(duplicates.POOLS_OF[duplicates.HARNESS_PART], first)
    for hotkey, record in runner.records.items():
        record.duplicates = dict(zeroed.get(hotkey) or {})
        record.shared_harness = [sharers[hotkey]] if hotkey in sharers else []
        if record.artifact is None:
            continue
        record.claim = (
            duplicate_reason(record, next(iter(record.duplicates.values())))
            if record.duplicates
            else ""
        )
        note_checks_for(runner, record)
    runner.parts = {}


def miner_mode_figures(runner: MinerModeRunner, record: MinerRecord) -> dict[str, Any]:
    found: dict[str, Any] = {}
    run = runner.reference_slm
    if run is not None:
        rows = run.runs
        found[SLM] = {
            "pass_rate": round(sum(1 for r in rows if r.success) / len(rows), 6) if rows else 0.0,
            "ttft_p95_ms": round(run.ttft_p95_ms, 1),
            "tpot_p95_ms": round(run.tpot_p95_ms, 2),
            "vram_peak_bytes": run.vram_peak_bytes,
            "parameters": run.parameters,
        }
    name = str(record.provenance.get("declared_base") or "")
    base = runner.base_slm.get(name) if name else None
    if base is not None:
        found["base"] = {"name": name, "pass_rate": round(base.pass_rate, 6)}
    reference = runner.labels.rows(SYSTEM)
    if reference:
        found[SYSTEM] = {
            "cost_micros": sum(r.cost_micros for r in reference.values()),
            "latency_p95_ms": round(
                percentile([r.latency_ms for r in reference.values()], 0.95), 1
            ),
            "items": len(reference),
        }
    return found


def post_miner_mode_result(runner: MinerModeRunner, record: MinerRecord) -> bool:
    if runner.config.dry_run:
        return False
    scores = withdrawn(record) if record.failure else record.scores
    body = report.artifact_body(
        runner.context,
        validator=runner.hotkey,
        miner=record.hotkey,
        artifact_sha=record.artifact_sha,
        scores=scores,
        provenance=record.provenance or _unchecked(record),
        failure=record.failure,
        pool_details=report.pool_details(scores),
        checks=record.checks if record.artifact is not None else None,
        reference=miner_mode_figures(runner, record) if record.artifact is not None else None,
        progress_final=True,
        conditions=(
            [check.to_dict() for check in record.conditions]
            if runner.conditions is not None
            else None
        ),
        spec_digest=runner.spec_digest,
    )
    try:
        try:
            runner.client.submit_artifact_result(report.sign_artifact(body, runner.wallet))
        except ServerError as exc:
            if " answered 422" not in str(exc):
                raise
            plain = report.artifact_body(
                runner.context,
                validator=runner.hotkey,
                miner=record.hotkey,
                artifact_sha=record.artifact_sha,
                scores=scores,
                provenance=record.provenance or _unchecked(record),
                failure=record.failure,
            )
            runner.client.submit_artifact_result(report.sign_artifact(plain, runner.wallet))
    except Exception as exc:
        log.warning("%s result not accepted: %s", record.hotkey, exc)
        return False
    record.posted = True
    stage = progress.REFUSED if record.failure else progress.SENT
    runner.reporter.post(record.hotkey, stage, note=record.failure)
    return True


def _kept_names(state: Path, key: str) -> set[str]:
    try:
        found = json.loads((state / WEIGHTS_FILE).read_text(encoding="utf-8"))
        names = found.get(key) or []
    except (OSError, ValueError, AttributeError):
        return set()
    return {str(name) for name in names} if isinstance(names, list) else set()


def kept_rounds(state: Path) -> set[str]:
    return _kept_names(state, "rounds")


def burn_rounds(state: Path) -> set[str]:
    return _kept_names(state, BURN_ROUNDS)


def remember_weights(
    state: Path,
    weights: Mapping[str, float],
    block: int,
    rounds: Sequence[str] = (),
    *,
    settled: bool = False,
    forget: Sequence[str] = (),
    burned: Sequence[str] | None = None,
) -> None:
    state.mkdir(parents=True, exist_ok=True)
    target = state / WEIGHTS_FILE
    named = kept_rounds(state) | {str(name) for name in rounds}
    known = sorted(named - {str(name) for name in forget})
    started = burn_rounds(state) if burned is None and not settled else set(burned or ())
    body: dict[str, Any] = {"block": int(block), "weights": dict(weights), "rounds": known}
    held = dict(weights) if settled else settled_weights(state)
    if held:
        body["settled"] = held
    if started:
        body[BURN_ROUNDS] = sorted(started)
    partial = target.with_name(target.name + ".part")
    partial.write_text(json.dumps(body), encoding="utf-8")
    partial.replace(target)


def state_dir(home: Path, network: str, netuid: int) -> Path:
    base = Path(home) / "state"
    if (network, int(netuid)) == LEGACY_CHAIN:
        return base
    return base / f"{network}-{int(netuid)}"


def round_name(arena_id: str, epoch_index: int) -> str:
    return f"{arena_id}:{int(epoch_index)}"


def kept_weights(state: Path) -> tuple[dict[str, float], int] | None:
    try:
        found = json.loads((state / WEIGHTS_FILE).read_text(encoding="utf-8"))
        weights = {str(k): float(v) for k, v in dict(found["weights"]).items()}
        return (weights, int(found["block"])) if weights else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def settled_weights(state: Path) -> dict[str, float] | None:
    try:
        found = json.loads((state / WEIGHTS_FILE).read_text(encoding="utf-8"))
        weights = {str(k): float(v) for k, v in dict(found["settled"]).items()}
        return weights or None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def weights_due(chain: Any, block: int, since: int) -> bool:
    if block - since < WEIGHTS_GAP_BLOCKS:
        return False
    reader = getattr(chain, "last_step_block", None)
    if callable(reader):
        try:
            return since <= int(reader())
        except ChainError as exc:
            log.warning("the last chain step was not read; the block count decides: %s", exc)
    return block - since >= WEIGHTS_REFRESH_BLOCKS


def _submit(
    chain: Any,
    state: Path,
    weights: Mapping[str, float],
    rounds: Sequence[str] = (),
    *,
    settled: bool = False,
    forget: Sequence[str] = (),
    burned: Sequence[str] | None = None,
) -> tuple[bool, str]:
    sent, reason, block = False, "none of the weights is on the metagraph", 0
    try:
        vector = vector_for(weights, chain.snapshot(refresh=True))
        if vector is not None:
            sent, reason = chain.set_weights(vector)
        if sent:
            block = int(chain.block())
    except ChainError as exc:
        reason = reason if sent else str(exc)
    remember_weights(state, weights, block, rounds, settled=settled, forget=forget, burned=burned)
    return sent, reason


def submit_weights(
    chain: Any,
    state: Path,
    weights: Mapping[str, float],
    rounds: Sequence[str] = (),
    *,
    settled: bool = False,
) -> tuple[bool, str]:
    with WEIGHTS_LOCK:
        return _submit(chain, state, weights, rounds, settled=settled)


def keep_settled(state: Path, burn_to: str) -> None:
    current = kept_weights(state)
    if settled_weights(state) is None and current is not None and current[0] != {burn_to: 1.0}:
        remember_weights(state, current[0], current[1], settled=True)


def hold_settled(
    chain: Any, state: Path, rounds: Sequence[str], *, forget: Sequence[str] = ()
) -> dict[str, float]:
    with WEIGHTS_LOCK:
        held = settled_weights(state)
        if held is None:
            log.error("no settled weights are kept; the weights on chain stay as they are")
            return {}
        sent, reason = _submit(chain, state, held, rounds, forget=forget, burned=())
    if sent:
        log.info("the last settled weights were sent again")
    else:
        log.error("the last settled weights were not sent; they go again shortly: %s", reason)
    return held


def round_withdrawn(server: ServerClient, name: str) -> bool:
    arena_id, _, index = name.rpartition(":")
    try:
        found = server.epoch(arena_id, int(index)) if arena_id else None
    except (ServerError, ValueError, TypeError) as exc:
        log.error("round %s could not be read; the burn stays: %s", name, exc)
        return False
    if not isinstance(found, dict) or not isinstance(found.get("window"), dict):
        log.warning("the server shows no epoch for round %s; the burn stays", name)
        return False
    return "batch" in found and found["batch"] is None


def end_round_burn(chain: Any, server: ServerClient, state: Path) -> dict[str, float]:
    names = sorted(burn_rounds(state))
    kept = kept_weights(state)
    if not names or kept is None:
        return {}
    burn_to = _owner(chain)
    if not burn_to:
        log.error("the subnet owner hotkey is unknown; the round burn stays")
        return {}
    if kept[0] != {burn_to: 1.0}:
        return {}
    if not all(round_withdrawn(server, name) for name in names):
        return {}
    log.info("round %s was withdrawn without settling: the round burn ends", ", ".join(names))
    return hold_settled(chain, state, (), forget=names)


def burn_for_round(chain: Any, state: Path, name: str) -> bool:
    with WEIGHTS_LOCK:
        if name in kept_rounds(state):
            return False
        burn_to = _owner(chain)
        if not burn_to:
            log.error("round %s is live but the burn address is unknown; weights stay", name)
            return False
        burn = {burn_to: 1.0}
        kept = kept_weights(state)
        started = burn_rounds(state) if kept is not None and kept[0] == burn else set()
        keep_settled(state, burn_to)
        sent, reason = _submit(chain, state, burn, (name,), burned=sorted(started | {name}))
    if sent:
        log.info("round %s is live: emissions burn until it settles", name)
    else:
        log.error("round %s is live but the burn was not sent; it goes again: %s", name, reason)
    return True


def refresh_weights(chain: Any, state: Path) -> None:
    with WEIGHTS_LOCK:
        kept = kept_weights(state)
        if kept is None:
            burn_to = _owner(chain)
            if not burn_to:
                log.error("nothing is held on this chain and the owner hotkey is unknown")
                return
            sent, reason = _submit(chain, state, {burn_to: 1.0})
            if sent:
                log.info("nothing is settled on this chain yet: emissions burn to the owner")
            else:
                log.error("the first burn was not sent; it goes again: %s", reason)
            return
        weights, since = kept
        block = int(chain.block())
        if not weights_due(chain, block, since):
            return
        sent, reason = _submit(chain, state, weights)
    if sent:
        log.info("block %d: the weights were sent again for this chain epoch", block)
    else:
        log.error("block %d: the weights were not sent again: %s", block, reason)


def vector_for(weights: Mapping[str, float], snapshot: Any) -> Any:
    uid_by_hotkey = snapshot.uid_by_hotkey
    by_uid = {uid_by_hotkey[h]: w for h, w in weights.items() if h in uid_by_hotkey}
    return (
        quantise_weights(restrict_to_metagraph(by_uid, len(snapshot.neurons))) if by_uid else None
    )


def held_weights(config: EpochConfig, chain: Any, runner: MinerModeRunner) -> dict[str, float]:
    state = state_dir(config.home, config.chain.network, config.chain.netuid)
    if config.dry_run:
        return settled_weights(state) or {}
    rounds = (round_name(runner.context.arena_id, runner.context.epoch_index),)
    return hold_settled(chain, state, rounds)


def miner_mode_weights(
    config: EpochConfig,
    chain: Any,
    runner: MinerModeRunner,
    scores: Mapping[str, list[PoolScore]],
) -> tuple[dict[str, float], dict[str, float]]:
    context = runner.context
    if coordinator_missing(runner) and (
        config.dry_run
        or not results_held(runner.client, context.arena_id, context.epoch_index, runner.hotkey)
    ):
        return held_weights(config, chain, runner), {}
    standings = score.standings_for(
        runner.outcomes,
        scores,
        context.previous_best,
        {h: r.artifact_sha for h, r in runner.records.items()},
        {h: r.commit_block for h, r in runner.records.items()},
    )
    if pools.per_coldkey(context.definition):
        later = pools.later_entries(
            {
                hotkey: (runner.coldkeys.get(hotkey) or record.coldkey, record.commit_block)
                for hotkey, record in runner.records.items()
            }
        )
        if later:
            log.warning(
                "%d entries share a coldkey with an earlier entry and earn nothing: %s",
                len(later),
                ", ".join(sorted(later)),
            )
            standings = pools.without(standings, later)
    policy = runner.policy
    tiers: dict[str, int] | None = None
    if policy.on:
        out = penalties.out_of_running(runner.verdicts, policy)
        if out:
            log.warning(
                "%d entries cannot win under the penalty rules: %s",
                len(out),
                ", ".join(sorted(out)),
            )
            standings = pools.without(standings, out)
        tiers = penalties.tier_ranks(runner.verdicts)
    burn_to = (
        _owner(chain)
        if policy.on or score.Rules.from_definition(context.definition).burn_empty_pools
        else ""
    )
    schedule, burn_unpaid = pools.schedule_of(context.definition)
    winner_takes_all, margin = pools.winner_rule(context.definition)
    weights, burned = pools.combine(
        standings,
        schedule=schedule,
        burn_to=burn_to,
        burn_unpaid=burn_unpaid,
        winner_takes_all=winner_takes_all,
        margin=margin,
        tiers=tiers,
    )
    if weights and not config.dry_run:
        state = state_dir(config.home, config.chain.network, config.chain.netuid)
        if results_held(runner.client, context.arena_id, context.epoch_index, runner.hotkey):
            hold_weights(state, context.arena_id, context.epoch_index, weights)
            return weights, burned
        sent, reason = submit_weights(
            chain,
            state,
            weights,
            (round_name(context.arena_id, context.epoch_index),),
            settled=True,
        )
        if not sent:
            log.error(
                "weights not set; they are sent again shortly and the report still goes out: %s",
                reason,
            )
    return weights, burned


def results_held(client: ServerClient, arena_id: str, index: int, hotkey: str) -> bool:
    try:
        found = client.results_approval(arena_id, index, hotkey)
    except ServerError as exc:
        log.warning("the results approval was not read; the weights wait: %s", exc)
        return True
    return bool(found and found.get("held"))


def pending_weights(state: Path) -> dict[str, dict[str, Any]]:
    try:
        found = json.loads((state / PENDING_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(found, dict):
        return {}
    return {str(name): dict(entry) for name, entry in found.items() if isinstance(entry, dict)}


def _write_pending(state: Path, entries: Mapping[str, Mapping[str, Any]]) -> None:
    target = state / PENDING_FILE
    if not entries:
        target.unlink(missing_ok=True)
        return
    state.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    partial.write_text(json.dumps(dict(entries)), encoding="utf-8")
    partial.replace(target)


def hold_weights(state: Path, arena_id: str, index: int, weights: Mapping[str, float]) -> None:
    name = round_name(arena_id, index)
    with WEIGHTS_LOCK:
        entries = pending_weights(state)
        entries[name] = {
            "arena_id": arena_id,
            "epoch_index": int(index),
            "weights": dict(weights),
        }
        _write_pending(state, entries)
    log.warning("round %s: the weights wait until the owner approves this report", name)


def release_approved(chain: Any, server: ServerClient, state: Path, hotkey: str) -> list[str]:
    released: list[str] = []
    for name, entry in sorted(pending_weights(state).items()):
        try:
            arena_id, index = str(entry["arena_id"]), int(entry["epoch_index"])
            weights = {str(k): float(v) for k, v in dict(entry["weights"]).items()}
        except (KeyError, TypeError, ValueError):
            log.error("round %s: the pending weights are unreadable; dropped", name)
            weights = {}
        if weights and results_held(server, arena_id, index, hotkey):
            log.info("round %s: the weights still wait for the owner's approval", name)
            continue
        with WEIGHTS_LOCK:
            sent, reason = (
                _submit(chain, state, weights, (name,), settled=True)
                if weights
                else (False, "nothing to send")
            )
            entries = pending_weights(state)
            entries.pop(name, None)
            _write_pending(state, entries)
        released.append(name)
        if sent:
            log.info("round %s: approved; the weights were set", name)
        elif weights:
            log.error("round %s: approved; the weights go again shortly: %s", name, reason)
    return released


def miner_mode_report(
    runner: MinerModeRunner, failures: Mapping[str, str], scores: Mapping[str, list[PoolScore]]
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    context = runner.context
    artifacts = {h: r.artifact for h, r in runner.records.items() if r.artifact is not None}
    receipts = {h: list(o.receipts) for h, o in runner.outcomes.items()}
    body = report.build(
        context,
        validator_hotkey=runner.hotkey,
        artifacts=artifacts,
        scores=scores,
        failures=failures,
        receipts=receipts,
    ).body()
    body["receipt_root"] = runner.receipt_root
    body["validator_profile"] = runner.profile
    body["serving"] = None
    body["coordinator_reported"] = not coordinator_missing(runner)
    body["pool_shares"] = dict(pools.POOL_SHARES)
    if runner.reference_timing is not None:
        body["reference_spot_check"] = runner.reference_timing.to_dict()
    body["validator_spot_check"] = runner.own.body() if runner.own is not None else None
    for row in body.get("miners") or []:
        hotkey = str(row.get("hotkey", ""))
        replay = runner.replays.get(hotkey)
        spot = runner.spot_checks.get(hotkey)
        row["transcript_sha256"] = runner.transcript_shas.get(hotkey, "")
        row["replay"] = replay.to_dict() if replay is not None else None
        verdict = runner.verdicts.get(hotkey)
        if verdict is not None:
            row["penalty"] = verdict.wire()
        row["spot_check"] = spot.to_dict() if spot is not None else None
        row["canary"] = dict(runner.canaries.get(hotkey) or {"checked": 0, "hits": 0})
        row["spot_failure"] = runner.spot_failures.get(hotkey, "")
        figures = runner.spot_sources.get(hotkey) or {}
        row["spot_check_source"] = figures.get(own_checks.MATCH, "")
        row["spot_figure_sources"] = dict(figures)
        row["validator_spot_check"] = runner.own.row(hotkey) if runner.own is not None else None
        row["spot_disagreements"] = list(runner.disagreements.get(hotkey) or [])
        kept = runner.records.get(hotkey)
        row["duplicates"] = dict(kept.duplicates) if kept is not None else {}
        row["over_limits"] = dict(kept.over_limits) if kept is not None else {}
        if runner.conditions is not None:
            row["conditions"] = report.tidy_conditions(
                [check.to_dict() for check in kept.conditions] if kept is not None else []
            )
    if runner.spec_digest:
        body["spec_digest"] = runner.spec_digest
    if runner.conditions is not None:
        body["conditions"] = {
            "digest": runner.conditions.digest,
            "baseline": runner.conditions.baseline,
        }
    signed = report.sign_body(body, runner.wallet)
    if runner.config.dry_run:
        log.info("dry run, the epoch report is not posted")
    else:
        try:
            runner.client.submit_report(signed)
        except ServerError as exc:
            log.warning("report not accepted by the server: %s", exc)
    context.work_dir.mkdir(parents=True, exist_ok=True)
    (context.work_dir / REPORT_FILE).write_text(json.dumps(signed, indent=2), encoding="utf-8")
    clear_work_folder(context.work_dir)
    return signed, receipts


def save_miner_mode_record(runner: MinerModeRunner, record: MinerRecord) -> None:
    folder = runner.context.work_dir / RECORDS_DIR
    try:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{record.hotkey}.json").write_text(
            json.dumps(record.wire(), sort_keys=True), encoding="utf-8"
        )
    except OSError as exc:
        log.warning("%s record not written: %s", record.hotkey, exc)


def run_miner_mode_epoch(
    config: EpochConfig, *, chain: Any, wallet: Any, epoch_index: int, docker: Docker | None = None
) -> Outcome:
    hotkey = hotkey_address(wallet)
    client = ServerClient(config.server_url, hotkey, wallet)
    files: dict[str, bytes] = {}
    context = load_context(
        config, client, chain, epoch_index=epoch_index, hotkey=hotkey, files_out=files
    )
    if not miner_mode_definition(context.definition):
        raise EpochError(f"arena {config.arena_id} is not in miner evaluation mode")
    reporter = progress.Reporter(
        client, config.arena_id, context.epoch_index, enabled=config.progress and not config.dry_run
    )
    try:
        held, spec_digest = epoch_conditions(client, context)
    except arena_conditions.NeedsUpdate as exc:
        reporter.close()
        report_needs_update(config, client, context, exc)
        raise EpochError(str(exc)) from exc
    except arena_conditions.ConditionError as exc:
        reporter.close()
        raise EpochError(f"the arena's conditions cannot be read: {exc}") from exc
    except BaseException:
        reporter.close()
        raise
    try:
        runner = set_up_miner_mode(
            config,
            client,
            chain,
            context,
            files,
            docker or Docker(),
            wallet=wallet,
            hotkey=hotkey,
            reporter=reporter,
            conditions=held,
        )
    except BaseException:
        reporter.close()
        raise
    runner.spec_digest = spec_digest
    failures: dict[str, str] = {}
    try:
        if runner.policy.on:
            runner.reviews = read_reviews(runner)
        queue = ordered_miners(runner)
        log.info(
            "epoch %d: %d mirrored miners, %d receipts, profile %s",
            epoch_index,
            len(queue),
            len(runner.leaves),
            runner.profile,
        )
        for position, miner in enumerate(queue):
            reporter.post(miner, progress.QUEUED, position + 1, len(queue))
        replayer = replayer_for(runner)
        for miner in queue:
            try:
                prepare_miner(runner, miner, replayer)
            except AccessRefused:
                raise
            except Exception as exc:
                record = runner.records.setdefault(miner, MinerRecord(miner, "", "", 0))
                record.failure = record.failure or f"evaluation: {exc}"
                log.warning("%s failed: %s", miner, exc)
            try:
                grade_miner(runner, miner)
            except Exception as exc:
                runner.records[miner].failure = f"grading: {exc}"
                log.warning("%s grading failed: %s", miner, exc)
            slim_transcript(runner, miner)
        coordinator_phase(runner)
        collect_fraud(runner)
        pull_router_weights(runner)
        duplicates_phase(runner, queue)
        for miner, record in runner.records.items():
            if not record.failure:
                try:
                    record.scores = miner_mode_scores(runner, record)
                    apply_conditions(runner, record)
                except Exception as exc:
                    record.failure = f"scoring: {exc}"
                    log.warning("%s scoring failed: %s", miner, exc)
            try:
                note_verdict(runner, record)
            except Exception as exc:
                record.failure = record.failure or f"penalties: {exc}"
                log.warning("%s penalties failed: %s", miner, exc)
            post_miner_mode_result(runner, record)
            save_miner_mode_record(runner, record)
            _remove(runner.miner_dir(miner))
    finally:
        runner.close()
    for miner, record in runner.records.items():
        if record.failure:
            failures[miner] = record.failure
    scores = {h: list(r.scores) for h, r in runner.records.items() if not r.failure}
    weights, burned = miner_mode_weights(config, chain, runner, scores)
    signed, receipts = miner_mode_report(runner, failures, scores)
    return Outcome(
        scores=scores,
        failures=failures,
        receipts=receipts,
        weights=weights,
        burned=burned,
        report=signed,
    )


def miner_mode_definition(definition: Mapping[str, Any]) -> bool:
    block = definition.get("evaluation") or {}
    mode = block.get("mode") if isinstance(block, Mapping) else None
    return str(mode or "") == MINER_MODE
