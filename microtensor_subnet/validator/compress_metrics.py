from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Mapping
from typing import Any, Final

from microtensor_subnet.scoring import loops
from microtensor_subnet.scoring.metrics import Evidence, Metric, MetricError, Param, register
from microtensor_subnet.scoring.stats import Z_ONE_SIDED_95
from microtensor_subnet.validator import compress

PART: Final[Param] = Param("text", default="slm")


def _item(evidence: Evidence, item_id: str) -> Any:
    found = evidence.tool("items").get(str(item_id))
    if found is None:
        raise MetricError(f"item {item_id} has no label")
    return found


def _facts(evidence: Evidence, item_id: str) -> list[Mapping[str, Any]]:
    label = getattr(_item(evidence, item_id), "label", None) or {}
    return list(label.get("facts") or [])


def _session(evidence: Evidence, item_id: str) -> str:
    task = getattr(_item(evidence, item_id), "task", None) or {}
    return str(task.get("user", ""))


def _text(run: Any) -> str:
    return compress.text_of(run.output).strip()


def recall_of(evidence: Evidence, run: Any) -> float:
    return compress.recall(_text(run), _facts(evidence, run.item_id))


def hallucination_of(evidence: Evidence, run: Any) -> float:
    return compress.hallucination(_text(run), _session(evidence, run.item_id))


def loop_reasons(evidence: Evidence, run: Any, params: Mapping[str, Any]) -> list[str]:
    tokenize: Callable[[str], list[int]] = evidence.tool("tokenize")
    cap = int(params["cap"])
    reasons = loops.looped(
        tokenize(compress.text_of(run.output)),
        cap=cap,
        size=int(params["ngram"]),
        max_repetition=float(params["max_repetition"]),
        tail=int(params["tail"]),
        max_period=int(params["max_period"]),
        min_repeats=int(params["min_repeats"]),
    )
    if "cap" not in reasons and cap and int(getattr(run, "completion_tokens", 0) or 0) >= cap:
        reasons.insert(0, "cap")
    return reasons


def _looped(evidence: Evidence, params: Mapping[str, Any]) -> float:
    runs = evidence.part(params["part"])
    return float(sum(1 for run in runs if loop_reasons(evidence, run, params)))


def _headings(evidence: Evidence) -> tuple[str, ...]:
    return tuple(evidence.tools.get("headings") or compress.HEADINGS)


def _headings_rate(evidence: Evidence, params: Mapping[str, Any]) -> float:
    headings = _headings(evidence)
    runs = evidence.part(params["part"])
    return sum(1 for run in runs if compress.headings_valid(run.output, headings)) / len(runs)


def _headings_missed(evidence: Evidence, params: Mapping[str, Any]) -> float:
    headings = _headings(evidence)
    runs = evidence.part(params["part"])
    return float(sum(1 for run in runs if not compress.headings_valid(run.output, headings)))


def _lower_bound(values: list[float], z: float) -> float:
    spread = statistics.stdev(values) if len(values) > 1 else 0.0
    return statistics.fmean(values) - z * spread / math.sqrt(len(values))


def _recall_gain_lb(evidence: Evidence, params: Mapping[str, Any]) -> float:
    gains = [
        recall_of(evidence, mine) - recall_of(evidence, theirs)
        for mine, theirs in evidence.pairs(params["part"])
    ]
    return _lower_bound(gains, float(params["z"]))


def _hallucination_excess_lb(evidence: Evidence, params: Mapping[str, Any]) -> float:
    excess = [
        hallucination_of(evidence, mine) - hallucination_of(evidence, theirs)
        for mine, theirs in evidence.pairs(params["part"])
    ]
    return _lower_bound(excess, float(params["z"]))


def _hallucination(evidence: Evidence, params: Mapping[str, Any]) -> float:
    runs = evidence.part(params["part"])
    return statistics.fmean(hallucination_of(evidence, run) for run in runs)


def _clean_recall(evidence: Evidence, params: Mapping[str, Any]) -> float:
    runs = evidence.part(params["part"])
    return statistics.fmean(
        recall_of(evidence, run) * (1 - hallucination_of(evidence, run)) for run in runs
    )


LOOPED = register(
    Metric(
        "context_compression.looped",
        _looped,
        {
            "part": PART,
            "cap": Param("integer", required=True),
            "ngram": Param("integer", required=True),
            "max_repetition": Param("number", required=True),
            "tail": Param("integer", required=True),
            "max_period": Param("integer", required=True),
            "min_repeats": Param("integer", required=True),
        },
        grader=compress.GRADER,
    )
)
HEADINGS_RATE = register(
    Metric(
        "context_compression.headings_rate",
        _headings_rate,
        {"part": PART},
        grader=compress.GRADER,
    )
)
HEADINGS_MISSED = register(
    Metric(
        "context_compression.headings_missed",
        _headings_missed,
        {"part": PART},
        grader=compress.GRADER,
    )
)
RECALL_GAIN_LB = register(
    Metric(
        "context_compression.recall_gain_lb",
        _recall_gain_lb,
        {"part": PART, "z": Param("number", default=Z_ONE_SIDED_95)},
        compares=True,
        grader=compress.GRADER,
    )
)
HALLUCINATION = register(
    Metric(
        "context_compression.hallucination",
        _hallucination,
        {"part": PART},
        grader=compress.GRADER,
    )
)
HALLUCINATION_EXCESS_LB = register(
    Metric(
        "context_compression.hallucination_excess_lb",
        _hallucination_excess_lb,
        {"part": PART, "z": Param("number", default=Z_ONE_SIDED_95)},
        compares=True,
        grader=compress.GRADER,
    )
)
CLEAN_RECALL = register(
    Metric(
        "context_compression.clean_recall",
        _clean_recall,
        {"part": PART},
        grader=compress.GRADER,
    )
)
