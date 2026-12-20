from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Final

from microtensor_subnet.scoring import stats
from microtensor_subnet.scoring.metrics import (
    Evidence,
    Metric,
    MetricError,
    Param,
    Results,
    register,
)
from microtensor_subnet.validator import docparse, pagescore

SLM_PART: Final[Param] = Param("text", default="slm")
SYSTEM_PART: Final[Param] = Param("text", default="system")
RESAMPLES: Final[Param] = Param("integer", default=stats.BOOTSTRAP_RESAMPLES)
PERCENTILE: Final[Param] = Param("number", default=5.0)
ALL: Final[str] = "all"


def _item(evidence: Evidence, item_id: str) -> Any:
    found = evidence.tool("items").get(str(item_id))
    if found is None:
        raise MetricError(f"item {item_id} has no label")
    return found


def _label(evidence: Evidence, run: Any) -> Mapping[str, Any]:
    found = getattr(_item(evidence, run.item_id), "label", None)
    return found if isinstance(found, Mapping) else {}


def _scored(evidence: Evidence) -> bool:
    return pagescore.uses(evidence.tools.get("grading"))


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
    if _scored(evidence):
        runs = evidence.part(params["part"])
        loops = sum(
            1
            for run in runs
            if docparse.looped(
                docparse.text_of(run.output), str(_label(evidence, run).get("markdown") or "")
            )
        )
        return loops / len(runs)
    cap = int(evidence.tools.get("max_tokens") or 0)
    found = _pages(evidence, params)
    hit = sum(
        1
        for run, page in found
        if page.looped or (cap and int(getattr(run, "completion_tokens", 0) or 0) >= cap)
    )
    return hit / len(found)


def _invalid_pages(evidence: Evidence, params: Mapping[str, Any]) -> float:
    if _scored(evidence):
        runs = evidence.part(params["part"])
        bad = sum(1 for run in runs if not docparse.valid_markdown(docparse.text_of(run.output)))
        return bad / len(runs)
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


def _invented_char_share(evidence: Evidence, params: Mapping[str, Any]) -> float:
    invented = 0.0
    total = 0
    for run in evidence.part(params["part"]):
        found, chars = pagescore.invented(run.output, _label(evidence, run))
        invented += found
        total += chars
    return invented / total if total else 0.0


def _capped_pages(evidence: Evidence, params: Mapping[str, Any]) -> float:
    cap = int(evidence.tool("max_tokens"))
    runs = evidence.part(params["part"])
    hit = sum(1 for run in runs if int(getattr(run, "completion_tokens", 0) or 0) >= cap)
    return hit / len(runs)


def _box_coverage(evidence: Evidence, params: Mapping[str, Any]) -> float:
    scale = pagescore.Settings.from_grading(evidence.tools.get("grading")).box_scale
    boxed = blocks = 0
    for run in evidence.part(params["part"]):
        found, count = pagescore.boxed_blocks(run.output, scale)
        boxed += found
        blocks += count
    return boxed / blocks if blocks else 0.0


def _bootstrap(values: Mapping[str, float], params: Mapping[str, Any], label: str) -> float:
    resamples = int(params["resamples"])
    share = float(params["percentile"]) / 100
    if resamples < 1 or not 0 < share < 1:
        raise MetricError("resamples must be positive and percentile between 0 and 100")
    seed = stats.bootstrap_seed("|".join(sorted(values)), label)
    grouped = {item: [value] for item, value in values.items()}
    return stats.bootstrap_lb(grouped, stats.mean, seed, resamples, share)


def _item_scores(runs: Sequence[Any]) -> dict[str, float]:
    return {str(run.item_id): float(run.metric) for run in runs}


def _declared_pairs(
    evidence: Evidence, params: Mapping[str, Any]
) -> list[tuple[Any, float, float]]:
    base = evidence.tool("declared_base")
    if not isinstance(base, Results):
        raise MetricError("the declared base has no results on this exam")
    theirs = _item_scores(base.part(params["part"]))
    found = [
        (run, float(run.metric), theirs[str(run.item_id)])
        for run in evidence.part(params["part"])
        if str(run.item_id) in theirs
    ]
    if not found:
        raise MetricError("no items in common with the declared base")
    return found


def _lb_over_declared_base(evidence: Evidence, params: Mapping[str, Any]) -> float:
    found = _declared_pairs(evidence, params)
    gaps = {str(run.item_id): mine - theirs for run, mine, theirs in found}
    return _bootstrap(gaps, params, "lb_over_declared_base")


def _worst_category_gap(evidence: Evidence, params: Mapping[str, Any]) -> float:
    groups: dict[str, list[float]] = defaultdict(list)
    for run, mine, theirs in _declared_pairs(evidence, params):
        category = _label(evidence, run).get("category")
        groups[str(category) if category else ALL].append(mine - theirs)
    return min(statistics.fmean(gaps) for gaps in groups.values())


def _twin_factor(evidence: Evidence, originals: Sequence[float]) -> float:
    twins = [float(run.metric) for run in evidence.tools.get("twins") or ()]
    if not twins:
        return 1.0
    rule = evidence.tools.get("twin_rule") or {}
    tolerance = float(rule.get("tolerance") or 0.0)
    slope = float(rule.get("slope") or 0.0)
    excess = max(0.0, statistics.fmean(originals) - statistics.fmean(twins) - tolerance)
    return 1 - min(1.0, excess / slope if slope > 0 else excess)


def _bootstrap_lb(evidence: Evidence, params: Mapping[str, Any]) -> float:
    scores = _item_scores(evidence.part(params["part"]))
    bound = _bootstrap(scores, params, "bootstrap_lb")
    return min(1.0, max(0.0, bound * _twin_factor(evidence, list(scores.values()))))


def _page_metric(
    name: str,
    compute: Callable[[Evidence, Mapping[str, Any]], float],
    bootstrap: bool = False,
) -> Metric:
    params = {"part": SLM_PART}
    if bootstrap:
        params = {**params, "resamples": RESAMPLES, "percentile": PERCENTILE}
    return register(Metric(f"{docparse.GRADER}.{name}", compute, params, grader=docparse.GRADER))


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
INVENTED_CHAR_SHARE = _page_metric("invented_char_share", _invented_char_share)
CAPPED_PAGES = _page_metric("capped_pages", _capped_pages)
BOX_COVERAGE = _page_metric("box_coverage", _box_coverage)
LB_OVER_DECLARED_BASE = _page_metric("lb_over_declared_base", _lb_over_declared_base, True)
WORST_CATEGORY_GAP = _page_metric("worst_category_gap", _worst_category_gap)
BOOTSTRAP_LB = _page_metric("bootstrap_lb", _bootstrap_lb, True)
INVALID_OUTPUTS = _file_metric("invalid_outputs", _invalid_outputs)
SPLIT_F1 = _file_metric("split_f1", _file_mean("split"))
TYPE_ACCURACY = _file_metric("type_accuracy", _file_mean("type_accuracy"))
VALUE_F1 = _file_metric("value_f1", _file_mean("value_f1"))
PAGE_F1 = _file_metric("page_f1", _file_mean("page_f1"))
BOX_F1 = _file_metric("box_f1", _file_mean("box_f1"))
UNSUPPORTED_VALUES = _file_metric("unsupported_values", _unsupported)
