from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from microtensor_subnet.artifact import contract, gguf
from microtensor_subnet.artifact.params import (
    ParameterError,
    count_parameters,
    model_parameters,
    safetensors_in,
)
from microtensor_subnet.core.profiles import PROFILES, is_profile

_SHA = re.compile(r"^(sha256:)?[0-9a-f]{64}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_IMAGE_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_GIT = re.compile(r"^[0-9a-f]{40}$")
_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,39}/[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$")
_REQUIREMENT = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9_.-]*)\s*==\s*([A-Za-z0-9_.+!-]+)\s*$")


class ManifestError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class SlmPin:
    repo: str
    revision: str
    files: dict[str, str]


def bare_hex(digest: str) -> str:
    body = digest.strip().lower()
    return body[len("sha256:") :] if body.startswith("sha256:") else body


def weights_sha256(files: Mapping[str, str]) -> str:
    lines = [
        f"{name} {bare_hex(digest)}"
        for name, digest in sorted(files.items())
        if name.endswith(contract.WEIGHT_SUFFIXES)
    ]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class Manifest:
    arena: str
    components: tuple[str, ...]
    hardware_class: str
    files: dict[str, str]
    slm: SlmPin | None = None
    schema_version: int = contract.SCHEMA_VERSION
    profile: str = ""
    weights_sha256: str = ""
    image_digest: str = ""

    @property
    def has(self) -> frozenset[str]:
        return frozenset(self.components)

    @property
    def declares_profile(self) -> bool:
        return self.schema_version >= contract.PROFILE_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "schema_version": self.schema_version,
            "arena": self.arena,
            "components": list(self.components),
            "hardware_class": self.hardware_class,
            "files": dict(sorted(self.files.items())),
        }
        if self.slm is not None:
            body["slm"] = {
                "repo": self.slm.repo,
                "revision": self.slm.revision,
                "files": dict(sorted(self.slm.files.items())),
            }
        if self.declares_profile:
            body["profile"] = self.profile
            body["weights_sha256"] = self.weights_sha256
            body["image_digest"] = self.image_digest
        return body

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Manifest:
        try:
            version = int(raw.get("schema_version", contract.SCHEMA_VERSION))
        except (TypeError, ValueError) as exc:
            raise ManifestError("unknown manifest schema version") from exc
        if version not in contract.SCHEMA_VERSIONS:
            raise ManifestError("unknown manifest schema version")
        arena = str(raw.get("arena", "")).strip()
        if not arena:
            raise ManifestError("manifest.json names no arena")
        components = tuple(str(c) for c in raw.get("components") or [])
        unknown = [c for c in components if c not in contract.COMPONENTS]
        if not components or unknown or len(set(components)) != len(components):
            raise ManifestError(f"components must be a non-empty subset of {contract.COMPONENTS}")
        hardware_class = str(raw.get("hardware_class", ""))
        if hardware_class not in contract.HARDWARE_CLASSES:
            raise ManifestError(f"hardware_class must be one of {contract.HARDWARE_CLASSES}")
        files = _digests(raw.get("files"), "files")
        slm: SlmPin | None = None
        pin = raw.get("slm")
        if "slm" in components:
            if not isinstance(pin, Mapping):
                raise ManifestError("a submission with an slm must pin its repository")
            repo = str(pin.get("repo", ""))
            revision = str(pin.get("revision", "")).lower()
            if not _REPO.match(repo):
                raise ManifestError(f"slm.repo {repo!r} is not a hugging face repository id")
            if not _GIT.match(revision):
                raise ManifestError("slm.revision must be the 40 hex git commit sha")
            slm_files = _digests(pin.get("files"), "slm.files")
            if not any(name.endswith(".safetensors") for name in slm_files):
                raise ManifestError("slm.files must hash at least one safetensors file")
            slm = SlmPin(repo=repo, revision=revision, files=slm_files)
        elif pin is not None:
            raise ManifestError("slm is pinned but not submitted")
        profile = ""
        weights = ""
        image = ""
        if version >= contract.PROFILE_SCHEMA_VERSION:
            profile = str(raw.get("profile", "")).strip()
            if not is_profile(profile):
                raise ManifestError(f"profile must be one of {', '.join(PROFILES)}")
            weights = str(raw.get("weights_sha256", "")).strip().lower()
            if not _HEX64.match(weights):
                raise ManifestError("weights_sha256 must be 64 hex characters")
            expected = weights_sha256(slm.files if slm is not None else {})
            if weights != expected:
                raise ManifestError("weights_sha256 does not match the pinned slm files")
            image = str(raw.get("image_digest", "")).strip().lower()
            if not _IMAGE_DIGEST.match(image):
                raise ManifestError("image_digest must be sha256: followed by 64 hex characters")
        return cls(
            arena=arena,
            components=components,
            hardware_class=hardware_class,
            files=files,
            slm=slm,
            schema_version=version,
            profile=profile,
            weights_sha256=weights,
            image_digest=image,
        )


def _digests(raw: Any, where: str) -> dict[str, str]:
    if not isinstance(raw, Mapping) or not raw:
        raise ManifestError(f"{where} must map paths to sha256 digests")
    found: dict[str, str] = {}
    for name, value in raw.items():
        path = str(name)
        digest = str(value).lower()
        if path.startswith("/") or ".." in path.split("/"):
            raise ManifestError(f"{where} entry {path!r} is not a relative path")
        if not _SHA.match(digest):
            raise ManifestError(f"{where} entry {path!r} carries no sha256 digest")
        found[path] = digest if digest.startswith("sha256:") else f"sha256:{digest}"
    return found


UNTRACKED_DIRS = frozenset({".git", ".cache"})
UNTRACKED_FILES = frozenset({".gitattributes", ".complete"})
BYTECODE_DIR = "__pycache__"
BYTECODE_SUFFIXES = (".pyc", ".pyo")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def untracked(name: str) -> bool:
    parts = name.split("/")
    return (
        parts[0] in UNTRACKED_DIRS
        or name in UNTRACKED_FILES
        or (len(parts) > 1 and parts[0] == contract.SLM_FOLDER)
        or BYTECODE_DIR in parts
        or name.endswith(BYTECODE_SUFFIXES)
    )


def tree_files(root: Path, *, skip: Iterable[str] = ()) -> list[str]:
    skipped = set(skip)
    names = (p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    return sorted(name for name in names if not untracked(name) and name not in skipped)


def tracked(files: dict[str, str]) -> dict[str, str]:
    return {name: digest for name, digest in files.items() if not untracked(name)}


def hash_tree(root: Path, *, skip: Iterable[str] = ()) -> dict[str, str]:
    return {name: sha256_of(root / name) for name in tree_files(root, skip=skip)}


@dataclass(slots=True)
class Findings:
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def load_manifest(root: Path) -> Manifest:
    path = root / contract.MANIFEST_FILE
    if not path.is_file():
        raise ManifestError(f"{contract.MANIFEST_FILE} is missing")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ManifestError(f"{contract.MANIFEST_FILE} is not valid json: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ManifestError(f"{contract.MANIFEST_FILE} must be a json object")
    try:
        return Manifest.from_dict(raw)
    except ManifestError:
        raise
    except (TypeError, ValueError, AttributeError) as exc:
        raise ManifestError(f"{contract.MANIFEST_FILE} is malformed: {exc}") from exc


def check_artifact(root: Path, manifest: Manifest) -> Findings:
    findings = Findings()
    present = set(tree_files(root, skip=(contract.MANIFEST_FILE,)))
    for name in (contract.CONFIG_FILE, contract.MAIN_FILE, contract.REQUIREMENTS_FILE):
        if name not in present:
            findings.problems.append(f"{name} is missing")
    required: list[str] = []
    if "router" in manifest.has:
        required += list(contract.ROUTER_FILES)
    if "harness" in manifest.has:
        required += list(contract.HARNESS_FILES)
    if "escalation" in manifest.has:
        required += list(contract.ESCALATION_FILES)
    for name in required:
        if name not in present:
            findings.problems.append(f"{name} is required by the components submitted")
    listed = set(tracked(manifest.files))
    for name in sorted(present - listed):
        findings.problems.append(f"{name} is in the repository but not in manifest.files")
    for name in sorted(listed - present):
        findings.problems.append(f"{name} is in manifest.files but not in the repository")
    for name in sorted(listed & present):
        if sha256_of(root / name) != manifest.files[name]:
            findings.problems.append(f"{name} does not match its manifest digest")
    code_bytes = sum(
        (root / name).stat().st_size
        for name in present
        if name.split("/")[0] in contract.CODE_DIRS and (root / name).is_file()
    )
    if code_bytes > contract.CODE_LIMIT_BYTES:
        findings.problems.append(
            f"harness and escalation code is {code_bytes} bytes, over {contract.CODE_LIMIT_BYTES}"
        )
    if contract.CONFIG_FILE in present:
        findings.problems += check_config(root / contract.CONFIG_FILE)
    if contract.REQUIREMENTS_FILE in present:
        findings.problems += check_requirements(root / contract.REQUIREMENTS_FILE)
    if "router" in manifest.has and contract.ROUTER_FILES[1] in present:
        try:
            parameters = count_parameters([root / contract.ROUTER_FILES[1]])
            if parameters > contract.ROUTER_MAX_PARAMETERS:
                findings.problems.append(
                    f"router has {parameters} parameters, over {contract.ROUTER_MAX_PARAMETERS}"
                )
            findings.notes.append(f"router parameters {parameters}")
        except ParameterError as exc:
            findings.problems.append(str(exc))
    for name in present:
        if _looks_secret(root / name):
            findings.problems.append(f"{name} looks like it carries a credential")
    return findings


def check_config(path: Path) -> list[str]:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        return [f"{contract.CONFIG_FILE} is not valid json: {exc}"]
    if not isinstance(config, Mapping):
        return [f"{contract.CONFIG_FILE} must be an object"]
    problems: list[str] = []
    for section, limits in contract.CONFIG_LIMITS.items():
        block = config.get(section) or {}
        if not isinstance(block, Mapping):
            problems.append(f"config.{section} must be an object")
            continue
        for key, ceiling in limits.items():
            value = block.get(key)
            if value is None:
                continue
            try:
                number = int(value)
            except (TypeError, ValueError):
                problems.append(f"config.{section}.{key} must be an integer")
                continue
            if number <= 0 or number > ceiling:
                problems.append(f"config.{section}.{key} must lie in 1..{ceiling}")
    return problems


def check_requirements(path: Path) -> list[str]:
    problems: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        match = _REQUIREMENT.match(line)
        if match is None:
            problems.append(f"requirement {line!r} is not pinned with ==")
            continue
        name = match.group(1).lower().replace("_", "-")
        version = match.group(2)
        allowed = contract.ALLOWED_PACKAGES.get(name)
        if allowed is None:
            problems.append(f"package {name} is not on the allowed list")
        elif allowed != version:
            problems.append(f"package {name} must be pinned to {allowed}, not {version}")
    return problems


_SECRET_MARKERS = (
    b"sk-",
    b"AKIA",
    b"-----BEGIN",
    b"api_key=",
    b"ANTHROPIC_API_KEY=",
    b"OPENAI_API_KEY=",
)


def _looks_secret(path: Path) -> bool:
    if path.suffix in (".safetensors", ".bin", ".pt", ".db", ".sqlite"):
        return False
    try:
        head = path.read_bytes()[:65536]
    except OSError:
        return False
    return any(marker in head for marker in _SECRET_MARKERS)


def card_value(root: Path, wanted: str) -> str:
    card = root / "README.md"
    if not card.is_file():
        return ""
    text = card.read_text(encoding="utf-8", errors="replace")
    if not text.startswith("---"):
        return ""
    front = text.split("---", 2)[1] if text.count("---") >= 2 else ""
    for line in front.splitlines():
        key, _, value = line.partition(":")
        if key.strip().lower() == wanted:
            return value.strip().strip("'\"").lower()
    return ""


def licence_problem(root: Path, allowed_licenses: Iterable[str]) -> str:
    allowed = [str(x).lower() for x in allowed_licenses]
    if not allowed:
        return ""
    licence = card_value(root, "license")
    if licence == "other" and card_value(root, "license_name") == contract.SUBMISSION_LICENCE:
        return ""
    if licence in allowed:
        return ""
    return f"slm licence {licence!r} is not allowed in this arena"


def check_slm_repo(
    root: Path,
    pin: SlmPin | None,
    allowed_bases: Iterable[str] = (),
    *,
    bounds: tuple[int, int] | None = None,
    formats: Iterable[str] = (),
    allowed_licenses: Iterable[str] = (),
) -> Findings:
    findings = Findings()
    present = set(tree_files(root))
    weights = safetensors_in(root)
    ggufs = gguf.gguf_in(root)
    required = (
        contract.SLM_GGUF_REQUIRED_FILES if ggufs and not weights else contract.SLM_REQUIRED_FILES
    )
    for name in required:
        if name not in present:
            findings.problems.append(f"{name} is missing from the slm repository")
    for name in contract.SLM_TRAINING_FILES:
        if name not in present:
            findings.problems.append(f"{name} is required for the archive")
    if not list(root.glob(contract.SLM_METRICS_GLOB)):
        findings.problems.append("training/runs/<id>/metrics.jsonl is required for the archive")
    low, high = bounds or (contract.SLM_MIN_PARAMETERS, contract.SLM_MAX_PARAMETERS)
    if not weights and not ggufs:
        findings.problems.append("no model.safetensors (or shards) or model.gguf in the root")
    else:
        try:
            parameters = model_parameters(root)
            findings.notes.append(f"slm parameters {parameters}")
            if not low <= parameters <= high:
                findings.problems.append(
                    f"slm has {parameters} parameters; the arena allows {low} to {high}"
                )
        except ParameterError as exc:
            findings.problems.append(str(exc))
    if ggufs and not weights:
        findings.problems += _gguf_problems(ggufs[0], [f.upper() for f in formats])
    if pin is not None:
        for name, digest in tracked(pin.files).items():
            if name not in present:
                findings.problems.append(f"pinned slm file {name} is missing")
            elif sha256_of(root / name) != digest:
                findings.problems.append(f"pinned slm file {name} does not match its digest")
    bases = [b.lower() for b in allowed_bases]
    recipe = root / "training" / "recipe.json"
    if recipe.is_file():
        try:
            base = str(json.loads(recipe.read_text(encoding="utf-8")).get("base_model") or "")
        except (ValueError, AttributeError):
            base = ""
        if not base.strip():
            findings.problems.append("training/recipe.json names no base_model")
        elif bases and base.strip().lower() not in bases:
            findings.problems.append(f"base model {base!r} is not on the arena's allowed list")
    licence = licence_problem(root, allowed_licenses)
    if licence:
        findings.problems.append(licence)
    return findings


def _gguf_problems(path: Path, formats: list[str]) -> list[str]:
    try:
        header = gguf.read(path)
    except (OSError, gguf.GgufError) as exc:
        return [str(exc)]
    problems: list[str] = []
    low = header.below_four_bits
    if low:
        problems.append(f"{len(low)} tensors are below 4 bit, for example {low[0]}")
    if formats and header.file_type.upper() not in formats:
        problems.append(f"GGUF type {header.file_type or 'unknown'} is not one of {formats}")
    return problems


def build_manifest(
    root: Path,
    *,
    arena: str,
    components: Iterable[str],
    hardware_class: str = contract.HARDWARE_CLASSES[0],
    slm_repo: str = "",
    slm_revision: str = "",
    slm_root: Path | None = None,
    profile: str = "",
    image_digest: str = "",
) -> Manifest:
    pin: SlmPin | None = None
    parts = tuple(components)
    if "slm" in parts:
        if slm_root is None or not slm_repo or not slm_revision:
            raise ManifestError("an slm submission needs the slm repository, revision and files")
        files = {
            name: sha256_of(slm_root / name)
            for name in tree_files(slm_root)
            if not name.startswith("training/")
        }
        pin = SlmPin(repo=slm_repo, revision=slm_revision.lower(), files=files)
    if not profile:
        return Manifest(
            arena=arena,
            components=parts,
            hardware_class=hardware_class,
            files=hash_tree(root, skip=(contract.MANIFEST_FILE,)),
            slm=pin,
        )
    if not is_profile(profile):
        raise ManifestError(f"profile must be one of {', '.join(PROFILES)}")
    digest = image_digest.strip().lower()
    if not _IMAGE_DIGEST.match(digest):
        raise ManifestError(
            "a profiled manifest needs the runner image digest, sha256: and 64 hex characters"
        )
    return Manifest(
        arena=arena,
        components=parts,
        hardware_class=hardware_class,
        files=hash_tree(root, skip=(contract.MANIFEST_FILE,)),
        slm=pin,
        schema_version=contract.PROFILE_SCHEMA_VERSION,
        profile=profile,
        weights_sha256=weights_sha256(pin.files if pin is not None else {}),
        image_digest=digest,
    )


def write_manifest(root: Path, manifest: Manifest) -> Path:
    path = root / contract.MANIFEST_FILE
    path.write_text(
        json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


def manifest_sha256(root: Path) -> str:
    return sha256_of(root / contract.MANIFEST_FILE)
