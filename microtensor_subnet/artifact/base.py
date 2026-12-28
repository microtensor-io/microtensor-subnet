from __future__ import annotations

import json
import struct
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

HUB: Final[str] = "https://huggingface.co"
CONFIG: Final[str] = "config.json"
INDEX: Final[str] = "model.safetensors.index.json"
SINGLE: Final[str] = "model.safetensors"
METADATA: Final[str] = "__metadata__"
QUANTIZATION: Final[str] = "quantization_config"
MAX_HEADER_BYTES: Final[int] = 16 * 1024 * 1024
TIMEOUT_SECONDS: Final[int] = 30
SHOWN: Final[int] = 5
IGNORED: Final[frozenset[str]] = frozenset(
    {
        "_name_or_path",
        "transformers_version",
        "torch_dtype",
        "dtype",
        "use_cache",
        QUANTIZATION,
        "pad_token_id",
        "bos_token_id",
        "eos_token_id",
        "_attn_implementation",
        "attn_implementation",
    }
)
SAVED_NAMES: Final[dict[str, str]] = {"vision_config.model_type": "_vision"}

Tensors = dict[str, tuple[str, tuple[int, ...]]]
Read = Callable[[str, "tuple[int, int] | None"], bytes]


class BaseUnavailable(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Base:
    repo: str
    config: dict[str, Any]
    tensors: Tensors = field(default_factory=dict)


def _read(url: str, span: tuple[int, int] | None) -> bytes:
    headers = {"range": f"bytes={span[0]}-{span[1]}"} if span else {}
    request = urllib.request.Request(url, headers=headers)  # noqa: S310
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:  # noqa: S310
        found: bytes = response.read(span[1] - span[0] + 1 if span else MAX_HEADER_BYTES)
    return found


def _tensors(raw: bytes) -> Tensors:
    header = json.loads(raw.decode("utf-8"))
    return {
        str(name): (str(entry["dtype"]), tuple(int(d) for d in entry["shape"]))
        for name, entry in header.items()
        if name != METADATA
    }


def _length(raw: bytes) -> int:
    (length,) = struct.unpack("<Q", raw)
    if length > MAX_HEADER_BYTES:
        raise ValueError(f"the header claims {length} bytes")
    return int(length)


def local_tensors(files: list[Path]) -> Tensors:
    found: Tensors = {}
    for path in files:
        with path.open("rb") as handle:
            found.update(_tensors(handle.read(_length(handle.read(8)))))
    return found


def fetch(repo: str, revision: str, read: Read = _read) -> Base:
    root = f"{HUB}/{urllib.parse.quote(repo)}/resolve/{urllib.parse.quote(revision)}"
    try:
        config = json.loads(read(f"{root}/{CONFIG}", None))
        try:
            index = json.loads(read(f"{root}/{INDEX}", None))
            files = sorted(set(index["weight_map"].values()))
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
            files = [SINGLE]
        tensors: Tensors = {}
        for name in files:
            url = f"{root}/{urllib.parse.quote(name)}"
            length = _length(read(url, (0, 7)))
            tensors.update(_tensors(read(url, (8, 7 + length))))
    except (OSError, ValueError, KeyError, struct.error) as exc:
        raise BaseUnavailable(f"{repo} could not be read: {str(exc)[:160]}") from exc
    return Base(repo, dict(config), tensors)


def config_difference(
    found: Mapping[str, Any], base: Mapping[str, Any], prefix: str = ""
) -> list[str]:
    differ: list[str] = []
    for key in sorted((set(found) & set(base)) - IGNORED):
        mine, theirs, name = found[key], base[key], f"{prefix}{key}"
        if isinstance(mine, Mapping) and isinstance(theirs, Mapping):
            differ += config_difference(mine, theirs, f"{name}.")
        elif mine != theirs and not (
            name in SAVED_NAMES and mine == f"{theirs}{SAVED_NAMES[name]}"
        ):
            differ.append(name)
    return differ


def tensor_problem(found: Tensors, base: Tensors, quantized: bool) -> str:
    if quantized:
        mine = {name.rsplit(".", 1)[0] for name in found}
        theirs = {name.rsplit(".", 1)[0] for name in base}
        kind = "modules"
    else:
        mine, theirs, kind = set(found), set(base), "tensors"
    missing, extra = sorted(theirs - mine), sorted(mine - theirs)
    if missing:
        return f"{len(missing)} {kind} of the base are missing, first {missing[0][:80]!r}"
    if extra:
        return f"{len(extra)} {kind} are not in the base, first {extra[0][:80]!r}"
    for name in sorted(set(found) & set(base)):
        if found[name][1] != base[name][1]:
            return (
                f"tensor {name[:80]!r} has shape {list(found[name][1])}, "
                f"the base has {list(base[name][1])}"
            )
    return ""


def problem(root: Path, files: list[Path], base: Base, allowed: Collection[str] = ()) -> str:
    config = json.loads((root / CONFIG).read_text(encoding="utf-8"))
    differ = config_difference(config, base.config)
    if differ:
        return f"config.json differs from {base.repo} in {', '.join(differ[:SHOWN])}"
    found = local_tensors(files)
    quantized = isinstance(config.get(QUANTIZATION), Mapping)
    if allowed and not quantized:
        for name in sorted(found):
            if found[name][0] == "F32" and base.tensors.get(name, ("", ()))[0] != "F32":
                return f"tensor {name[:80]!r} is stored as F32; the base does not store it so"
    return tensor_problem(found, base.tensors, quantized)


def reference_of(definition: Mapping[str, Any]) -> tuple[str, str] | None:
    references = definition.get("references")
    if not isinstance(references, Mapping):
        return None
    repo = str(references.get("slm") or "").strip()
    revision = str(references.get("slm_revision") or "").strip()
    return (repo, revision) if repo and revision else None
