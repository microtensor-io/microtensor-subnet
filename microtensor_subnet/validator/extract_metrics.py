from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Final

from microtensor_subnet.scoring.metrics import (
    REFERENCE,
    Evidence,
    Metric,
    MetricError,
    Param,
    Results,
    register,
)
from microtensor_subnet.scoring.stats import Z_ONE_SIDED_95
from microtensor_subnet.validator import extract

PART: Final[Param] = Param("text", default="slm")
Z: Final[Param] = Param("number", default=Z_ONE_SIDED_95)


def _pages(
    evidence: Evidence, params: Mapping[str, Any], unfenced: bool = False
) -> list[extract.PageScore]:
    items = evidence.tool("items")
    grading = evidence.tools.get("grading")
    found: list[extract.PageScore] = []
    for run in evidence.part(params["part"]):
        item = items.get(str(run.item_id))
        if item is None:
            raise MetricError(f"item {run.item_id} has no label")
        output = extract.unfenced(run.output) if unfenced else run.output
        found.append(extract.page_score(output, item.label or {}, item.task or {}, grading))
    return found


def _invalid_outputs(evidence: Evidence, params: Mapping[str, Any]) -> float:
    found = _pages(evidence, params)
    return sum(1 for page in found if not page.valid) / len(found)


def _looped(evidence: Evidence, params: Mapping[str, Any]) -> float:
    cap = int(evidence.tool("max_tokens"))
    runs = evidence.part(params["part"])
    hit = sum(
        1
        for run in runs
        if extract.looped(run.output, int(getattr(run, "completion_tokens", 0) or 0), cap)
    )
    return hit / len(runs)


def _unsupported(evidence: Evidence, params: Mapping[str, Any]) -> float:
    found = _pages(evidence, params, unfenced=bool(evidence.tools.get(REFERENCE)))
    filled = sum(page.filled for page in found)
    return sum(page.unsupported for page in found) / filled if filled else 0.0


def _lower_bound(gains: Sequence[float], z: float) -> float:
    if z <= 0:
        raise MetricError("z must be above 0")
    spread = statistics.stdev(gains) if len(gains) > 1 else 0.0
    return statistics.fmean(gains) - z * spread / math.sqrt(len(gains))


def _score_gain_lb(evidence: Evidence, params: Mapping[str, Any]) -> float:
    gains = [
        float(mine.metric) - float(theirs.metric) for mine, theirs in evidence.pairs(params["part"])
    ]
    return _lower_bound(gains, float(params["z"]))


def _lb_over_declared_base(evidence: Evidence, params: Mapping[str, Any]) -> float:
    base = evidence.tool("declared_base")
    if not isinstance(base, Results):
        raise MetricError("the declared base has no results on this exam")
    against = Evidence(subject=evidence.subject, baseline=base)
    return _score_gain_lb(against, params)


def _metric(
    name: str,
    compute: Callable[[Evidence, Mapping[str, Any]], float],
    *,
    bound: bool = False,
    compares: bool = False,
) -> Metric:
    params = {"part": PART, "z": Z} if bound else {"part": PART}
    return register(
        Metric(
            f"{extract.GRADER}.{name}",
            compute,
            params,
            compares=compares,
            grader=extract.GRADER,
        )
    )


INVALID_OUTPUTS = _metric("invalid_outputs", _invalid_outputs)
LOOPED = _metric("looped", _looped)
UNSUPPORTED = _metric("unsupported", _unsupported)
SCORE_GAIN_LB = _metric("score_gain_lb", _score_gain_lb, bound=True, compares=True)
LB_OVER_DECLARED_BASE = _metric("lb_over_declared_base", _lb_over_declared_base, bound=True)
