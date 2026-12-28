from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

from microtensor_subnet.core.reports import PoolScore

DERIVED_RATIO: Final[float] = 0.5
DIGITS: Final[int] = 6
COPIES: Final[str] = "copies"


@dataclass(frozen=True, slots=True)
class PastWinner:
    model: str
    revision: str
    margin: float
    headroom_share: float
    derived_ratio: float
    role: str = ""

    @property
    def label(self) -> str:
        return f"{self.model}@{self.revision[:8]}" if self.revision else self.model

    def margin_over(self, pass_rate: float) -> float:
        if self.headroom_share > 0:
            return min(self.margin, self.headroom_share * max(0.0, 1.0 - pass_rate))
        return self.margin


def _positive(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        return 0.0
    return float(value)


def past_winner(definition: Mapping[str, Any]) -> PastWinner | None:
    block = definition.get("copying")
    copying: Mapping[str, Any] = block if isinstance(block, Mapping) else {}
    held = copying.get("champion")
    champion: Mapping[str, Any] = held if isinstance(held, Mapping) else {}
    model = str(champion.get("model") or "")
    if not model:
        return None
    return PastWinner(
        model=model,
        revision=str(champion.get("revision") or ""),
        margin=_positive(champion.get("margin")),
        headroom_share=_positive(champion.get("headroom_share")),
        derived_ratio=_positive(copying.get("derived_distance_ratio")) or DERIVED_RATIO,
        role=str(champion.get("role") or ""),
    )


def verdict(
    winner: PastWinner,
    *,
    declared: str,
    weights_sha256: str,
    winner_sha256: str,
    measured: tuple[float, float] | None,
    unchanged_sketch: bool = False,
) -> dict[str, Any]:
    same = unchanged_sketch or (bool(weights_sha256) and weights_sha256 == winner_sha256)
    ratio: float | None = None
    if measured is not None:
        near, far = measured
        same = same or near == 0.0
        ratio = near / far if far > 0 else None
    built_on = declared == winner.model
    close = ratio is not None and ratio <= winner.derived_ratio
    return {
        "model": winner.model,
        "unchanged": same,
        "derived": not same and (built_on or close),
        "ratio": round(ratio, DIGITS) if ratio is not None else None,
    }


def gate(
    score: PoolScore, winner: PastWinner, beats: float | None, winner_pass_rate: float
) -> PoolScore:
    if not score.eligible or score.score <= 0:
        return score
    if beats is None:
        reason = f"the past winner {winner.label} has no answers on this exam; it cannot win"
        return dataclasses.replace(
            score, detail={**score.detail, "can_win": False, "reason": reason}
        )
    margin = winner.margin_over(winner_pass_rate)
    detail = {**score.detail, "beats_winner_lb": round(beats, DIGITS)}
    if beats <= 0:
        reason = f"is built on the past winner {winner.label} and does not beat it"
        return PoolScore(
            score.pool,
            0.0,
            score.lower_bound,
            score.point,
            score.n,
            False,
            {**detail, "reason": reason},
        )
    if beats <= margin:
        reason = (
            f"is built on the past winner {winner.label} and beats it by less than "
            f"{margin:g}; it cannot win"
        )
        return dataclasses.replace(score, detail={**detail, "can_win": False, "reason": reason})
    return dataclasses.replace(score, detail=detail)
