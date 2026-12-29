from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Final

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from microtensor_subnet.validator import docparse

log = logging.getLogger(__name__)

GRADER: Final[str] = "schema_extraction"
PACKAGE: Final[str] = "extract_bench"
VALUE_WEIGHT: Final[float] = 0.75
GROUNDED_WEIGHT: Final[float] = 0.25
PASS_THRESHOLD: Final[float] = 0.85
MIN_IOU: Final[float] = 0.5
VALUE_F1: Final[str] = "extract_unified_value_f1"
GROUNDED_F1: Final[str] = "extract_unified_grounded_f1"
CACHE_LIMIT: Final[int] = 8192
NAMED_ITEMS: Final[int] = 20
FENCED: Final[re.Pattern[str]] = re.compile(r"\s*```[A-Za-z]*\s*\n(.*)\n\s*```\s*", re.DOTALL)


class ReferenceMissing(ValueError):
    def __init__(self, problems: Mapping[str, str]) -> None:
        self.items = tuple(sorted(problems))
        named = ", ".join(f"{item} ({problems[item]})" for item in self.items[:NAMED_ITEMS])
        more = len(self.items) - NAMED_ITEMS
        tail = f" and {more} more" if more > 0 else ""
        super().__init__(f"{len(self.items)} items have no usable reference answer: {named}{tail}")


@dataclass(frozen=True, slots=True)
class Settings:
    value: float = VALUE_WEIGHT
    grounded: float = GROUNDED_WEIGHT
    pass_threshold: float = PASS_THRESHOLD
    min_iou: float = MIN_IOU

    @classmethod
    def from_grading(cls, grading: Mapping[str, Any] | None) -> Settings:
        block = grading or {}
        held = block.get("specialist_weights")
        weights: Mapping[str, Any] = held if isinstance(held, Mapping) else {}
        found = cls(
            value=float(weights.get("value", VALUE_WEIGHT)),
            grounded=float(weights.get("grounded", GROUNDED_WEIGHT)),
            pass_threshold=float(block.get("pass_threshold", PASS_THRESHOLD)),
            min_iou=float(block.get("min_iou", MIN_IOU)),
        )
        if found.value <= 0 or found.grounded < 0:
            raise ValueError("the grading weights must be positive")
        return found


@dataclass(frozen=True, slots=True)
class Reply:
    output: Mapping[str, Any] | None = None
    citations: tuple[Mapping[str, Any], ...] = ()
    reason: str = ""

    @property
    def valid(self) -> bool:
        return self.output is not None


@dataclass(frozen=True, slots=True)
class PageScore:
    valid: bool
    score: float
    success: bool
    value: float = 0.0
    grounded: float | None = None
    filled: int = 0
    unsupported: int = 0
    reason: str = field(default="", compare=False)


def available() -> bool:
    return importlib.util.find_spec(PACKAGE) is not None


def _constant(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")


@lru_cache(maxsize=1024)
def _validator(schema: str) -> Any:
    found = json.loads(schema)
    Draft202012Validator.check_schema(found)
    return Draft202012Validator(found)


def _problem(value: Any, schema: Mapping[str, Any]) -> str:
    error = next(iter(_validator(json.dumps(schema, sort_keys=True)).iter_errors(value)), None)
    if error is None:
        return ""
    where = "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in error.absolute_path)
    return f"{where.lstrip('.') or 'output'} fails {error.validator}"


def _box(value: Any) -> list[float] | None:
    if not isinstance(value, list) or len(value) != 4:
        return None
    if any(isinstance(v, bool) or not isinstance(v, int | float) for v in value):
        return None
    try:
        found = [float(v) for v in value]
    except OverflowError:
        return None
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in found):
        return None
    return found if found[2] > 0 and found[3] > 0 else None


def _citations(rows: Iterable[Any]) -> tuple[Mapping[str, Any], ...]:
    found: list[Mapping[str, Any]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        path, page = row.get("path"), row.get("page")
        if not isinstance(path, str) or not path:
            continue
        if isinstance(page, bool) or not isinstance(page, int) or not 1 <= page <= 100_000:
            continue
        found.append({"path": path, "page": page, "bbox": _box(row.get("bbox"))})
    return tuple(found)


def parse_reply(output: Any, schema: Mapping[str, Any]) -> Reply:
    if isinstance(output, Mapping):
        body: Any = output
    else:
        text = output.strip() if isinstance(output, str) else ""
        if not text:
            return Reply(reason="empty reply")
        try:
            body = json.loads(text, parse_constant=_constant)
        except (ValueError, RecursionError):
            return Reply(reason="not one JSON object")
    if not isinstance(body, Mapping):
        return Reply(reason="not one JSON object")
    values, citations = body.get("output"), body.get("citations")
    if not isinstance(values, Mapping) or not isinstance(citations, list):
        return Reply(reason="no output and citations")
    try:
        problem = _problem(values, schema)
    except RecursionError:
        problem = "output is nested too deep"
    if problem:
        return Reply(reason=f"does not fit the schema: {problem}")
    return Reply(output=values, citations=_citations(citations))


def unfenced(output: Any) -> Any:
    found = FENCED.fullmatch(output) if isinstance(output, str) else None
    return found.group(1) if found else output


def looped(output: Any, completion_tokens: int = 0, cap: int = 0) -> bool:
    if cap and completion_tokens >= cap:
        return True
    return docparse.looped(docparse.text_of(output))


def schema_of(task: Mapping[str, Any]) -> Mapping[str, Any]:
    found = task.get("data_schema")
    if isinstance(found, str):
        try:
            found = json.loads(found)
        except ValueError as exc:
            raise ValueError("the item's data_schema is not JSON") from exc
    if not isinstance(found, Mapping) or not found:
        raise ValueError("the item carries no data_schema")
    return found


def reference_of(label: Mapping[str, Any]) -> Mapping[str, Any]:
    found = label.get("output")
    if not isinstance(found, Mapping) or not found:
        raise ValueError("the item label carries no reference output")
    return found


def reference_rules(label: Mapping[str, Any]) -> list[dict[str, Any]]:
    held = label.get("field_rules")
    if isinstance(held, list) and held:
        return [dict(rule) for rule in held if isinstance(rule, Mapping)]
    evidence: dict[str, list[dict[str, Any]]] = {}
    for row in _citations(label.get("citations") or []):
        evidence.setdefault(str(row["path"]), []).append({"page": row["page"], "bbox": row["bbox"]})
    named = label.get("normalizers")
    normalizers: Mapping[str, Any] = named if isinstance(named, Mapping) else {}
    return [
        {
            "type": "extract_field",
            "field_path": path,
            "evidence": evidence.get(path, []),
            "normalizers": list(normalizers.get(path) or []),
        }
        for path in sorted({*evidence, *normalizers})
    ]


def reference_problem(task: Mapping[str, Any], label: Mapping[str, Any]) -> str:
    try:
        problem = _problem(reference_of(label), schema_of(task))
    except SchemaError:
        return "the data_schema is not a JSON Schema"
    except ValueError as exc:
        return str(exc)
    return f"the reference does not fit the schema: {problem}" if problem else ""


def require_references(items: Iterable[Any]) -> None:
    problems = {
        str(item.item_id): problem
        for item in items
        if (problem := reference_problem(item.task or {}, item.label or {}))
    }
    if problems:
        raise ReferenceMissing(problems)


def _blank(value: Any) -> bool:
    return value is None or value in ("", [], {})


def _at(value: Any, segments: Sequence[Any]) -> Any:
    for segment in segments:
        if isinstance(segment, int):
            if not isinstance(value, list) or segment >= len(value):
                return None
            value = value[segment]
        else:
            if not isinstance(value, Mapping) or segment not in value:
                return None
            value = value[segment]
    return value


def _extra_row(value: Any, segments: Sequence[Any]) -> bool:
    for segment in segments:
        if _blank(value):
            return False
        if isinstance(segment, int):
            if not isinstance(value, list):
                return False
            if segment >= len(value):
                return True
            value = value[segment]
        else:
            if not isinstance(value, Mapping) or segment not in value:
                return False
            value = value[segment]
    return not _blank(value)


def _made_up(expected: Any, actual: Any, cells: Iterable[Any]) -> tuple[int, int]:
    from extract_bench.test_cases.extract_field_paths import parse_field_path

    filled = unsupported = 0
    for cell in cells:
        if cell.pred_path is None or _blank(_at(actual, parse_field_path(cell.pred_path))):
            continue
        filled += 1
        if cell.value_correct:
            continue
        if cell.gt_path is not None:
            unsupported += _blank(_at(expected, parse_field_path(cell.gt_path)))
        else:
            unsupported += not _extra_row(expected, parse_field_path(cell.pred_path))
    return filled, unsupported


def _measure(
    reply: Reply, schema: Mapping[str, Any], label: Mapping[str, Any], settings: Settings
) -> PageScore:
    from extract_bench.evaluation.evaluators.extract import prepare_extract_scoring_inputs
    from extract_bench.evaluation.metrics.extract.unified_evidence_metric import (
        compute_unified_evidence_metrics,
    )
    from extract_bench.schemas.extract_output import FieldCitation
    from extract_bench.test_cases.schema import ExtractTestCase

    case = ExtractTestCase.model_validate(
        {
            "test_id": "page",
            "group": "page",
            "file_path": "page.png",
            "schema": dict(schema),
            "expected_output": dict(reference_of(label)),
            "test_rules": reference_rules(label),
        }
    )
    cited = [
        FieldCitation(field_path=row["path"], page=row["page"], bbox=row["bbox"])
        for row in reply.citations
    ]
    inputs = prepare_extract_scoring_inputs(case, dict(reply.output or {}), cited)
    cells: list[Any] = []
    found = {
        metric.metric_name: float(metric.value)
        for metric in compute_unified_evidence_metrics(
            expected_output=inputs.expected_output,
            extracted_data=inputs.extracted_data,
            field_rules=inputs.field_rules,
            field_citations=inputs.field_citations,
            data_schema=inputs.data_schema,
            bbox_iou_threshold=settings.min_iou,
            value_cells=cells,
        )
    }
    value = found.get(VALUE_F1, 1.0)
    grounded = found.get(GROUNDED_F1)
    if grounded is None:
        score = value
    else:
        total = settings.value + settings.grounded
        score = (settings.value * value + settings.grounded * grounded) / total
    filled, unsupported = _made_up(inputs.expected_output, inputs.extracted_data, cells)
    return PageScore(
        valid=True,
        score=min(1.0, max(0.0, score)),
        success=score >= settings.pass_threshold,
        value=value,
        grounded=grounded,
        filled=filled,
        unsupported=unsupported,
        reason="" if score >= settings.pass_threshold else f"score {score:.3f}",
    )


_cache: dict[str, PageScore] = {}


def _key(*parts: Any) -> str:
    raw = json.dumps(parts, default=str, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8", "surrogatepass")).hexdigest()


def page_score(
    output: Any,
    label: Mapping[str, Any],
    task: Mapping[str, Any],
    grading: Mapping[str, Any] | None = None,
) -> PageScore:
    settings = Settings.from_grading(grading)
    schema = schema_of(task)
    reference_of(label)
    key = _key(output, label, schema, repr(settings))
    held = _cache.get(key)
    if held is not None:
        return held
    reply = parse_reply(output, schema)
    if not reply.valid:
        found = PageScore(False, 0.0, False, reason=reply.reason)
    else:
        if not available():
            raise ValueError("the ExtractBench scoring package is not installed")
        found = _measure(reply, schema, label, settings)
    if len(_cache) >= CACHE_LIMIT:
        _cache.clear()
    _cache[key] = found
    return found
