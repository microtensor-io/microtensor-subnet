from __future__ import annotations

import statistics
from collections.abc import Callable, Mapping
from typing import Any, Final

from microtensor_subnet.scoring.metrics import Evidence, Metric, MetricError, Param, register
from microtensor_subnet.validator import docparse

SLM_PART: Final[Param] = Param("text", default="slm")
SYSTEM_PART: Final[Param] = Param("text", default="system")


def _item(evidence: Evidence, item_id: str) -> Any:
    found = evidence.tool("items").get(str(item_id))
    if found is None:
        raise MetricError(f"item {item_id} has no label")
    return found


def _settings(evidence: Evidence) -> docparse.Settings:
    return docparse.Settings.from_grading(evidence.tools.get("grading"))


def page_of(evidence: Evidence, run: Any) -> docparse.PageResult:
    item = _item(evidence, run.item_id)
    return docparse.page_result(run.output, getattr(item, "label", None) or {}, _settings(evidence))


def file_of(evidence: Evidence, run: Any) -> docparse.FileResult:
    item = _item(evidence, run.item_id)
    return docparse.file_result(
        run.output,
        getattr(item, "label", None) or {},
        getattr(item, "task", None) or {},
        _settings(evidence),
    )


def _pages(evidence: Evidence, params: Mapping[str, Any]) -> list[tuple[Any, Any]]:
    return [(run, page_of(evidence, run)) for run in evidence.part(params["part"])]


def _files(evidence: Evidence, params: Mapping[str, Any]) -> list[docparse.FileResult]:
    return [file_of(evidence, run) for run in evidence.part(params["part"])]


def _looped(evidence: Evidence, params: Mapping[str, Any]) -> float:
    cap = int(evidence.tools.get("max_tokens") or 0)
    found = _pages(evidence, params)
    hit = sum(
        1
        for run, page in found
        if page.looped or (cap and int(getattr(run, "completion_tokens", 0) or 0) >= cap)
    )
    return hit / len(found)


def _invalid_pages(evidence: Evidence, params: Mapping[str, Any]) -> float:
    found = _pages(evidence, params)
    return sum(1 for _, page in found if not page.valid) / len(found)


def _check_mean(name: str) -> Callable[[Evidence, Mapping[str, Any]], float]:
    def compute(evidence: Evidence, params: Mapping[str, Any]) -> float:
        values = [page.checks[name] for _, page in _pages(evidence, params) if name in page.checks]
        return statistics.fmean(values) if values else 1.0

    return compute


def _hallucination_mean(evidence: Evidence, params: Mapping[str, Any]) -> float:
    return statistics.fmean(page.hallucination for _, page in _pages(evidence, params))


def _clean_score(evidence: Evidence, params: Mapping[str, Any]) -> float:
    return statistics.fmean(page.score for _, page in _pages(evidence, params))


def _invalid_outputs(evidence: Evidence, params: Mapping[str, Any]) -> float:
    found = _files(evidence, params)
    return sum(1 for result in found if not result.valid) / len(found)


def _file_mean(name: str) -> Callable[[Evidence, Mapping[str, Any]], float]:
    def compute(evidence: Evidence, params: Mapping[str, Any]) -> float:
        return statistics.fmean(float(getattr(r, name)) for r in _files(evidence, params))

    return compute


def _unsupported(evidence: Evidence, params: Mapping[str, Any]) -> float:
    found = _files(evidence, params)
    predicted = sum(result.predicted for result in found)
    return sum(result.unsupported for result in found) / predicted if predicted else 0.0


def _page_metric(name: str, compute: Callable[[Evidence, Mapping[str, Any]], float]) -> Metric:
    return register(
        Metric(f"{docparse.GRADER}.{name}", compute, {"part": SLM_PART}, grader=docparse.GRADER)
    )


def _file_metric(name: str, compute: Callable[[Evidence, Mapping[str, Any]], float]) -> Metric:
    return register(
        Metric(
            f"{docparse.EXTRACTION}.{name}",
            compute,
            {"part": SYSTEM_PART},
            grader=docparse.GRADER,
        )
    )


LOOPED = _page_metric("looped", _looped)
INVALID_PAGES = _page_metric("invalid_pages", _invalid_pages)
TEXT_MEAN = _page_metric("text_mean", _check_mean("text"))
ORDER_MEAN = _page_metric("order_mean", _check_mean("order"))
TABLES_MEAN = _page_metric("tables_mean", _check_mean("tables"))
EQUATIONS_MEAN = _page_metric("equations_mean", _check_mean("equations"))
CHARTS_MEAN = _page_metric("charts_mean", _check_mean("charts"))
HALLUCINATION_MEAN = _page_metric("hallucination_mean", _hallucination_mean)
CLEAN_SCORE = _page_metric("clean_score", _clean_score)
INVALID_OUTPUTS = _file_metric("invalid_outputs", _invalid_outputs)
SPLIT_F1 = _file_metric("split_f1", _file_mean("split"))
TYPE_ACCURACY = _file_metric("type_accuracy", _file_mean("type_accuracy"))
VALUE_F1 = _file_metric("value_f1", _file_mean("value_f1"))
PAGE_F1 = _file_metric("page_f1", _file_mean("page_f1"))
BOX_F1 = _file_metric("box_f1", _file_mean("box_f1"))
UNSUPPORTED_VALUES = _file_metric("unsupported_values", _unsupported)
