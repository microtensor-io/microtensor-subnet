from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

SLM: Final[str] = "slm"
HARNESS: Final[str] = "harness"
ROUTER: Final[str] = "router"
ESCALATION: Final[str] = "escalation"
SYSTEM: Final[str] = "system"
POOLS: Final[tuple[str, ...]] = (SLM, SYSTEM)
SPOT_CHECKED: Final[tuple[str, ...]] = (SLM, SYSTEM)

POOL_SHARES: Final[dict[str, float]] = {SLM: 0.6, SYSTEM: 0.4}
RANK_PAYOUT: Final[tuple[float, ...]] = (0.40, 0.25, 0.15, 0.12, 0.08)
LADDER_STEP: Final[float] = 0.01
DIGITS: Final[int] = 9


@dataclass(frozen=True, slots=True)
class Standing:
    hotkey: str
    score: float
    eligible: bool
    commit_block: int


def payout_schedule(
    eligible: int, schedule: Sequence[float] = RANK_PAYOUT, *, burn_unpaid: bool = False
) -> tuple[float, ...]:
    paid = list(schedule[: max(0, eligible)])
    total = math.fsum(schedule if burn_unpaid else paid)
    if not paid or total <= 0:
        return ()
    return tuple(share / total for share in paid)


def schedule_of(definition: Mapping[str, Any] | None) -> tuple[tuple[float, ...], bool]:
    block = (definition or {}).get("scoring")
    scoring: Mapping[str, Any] = block if isinstance(block, Mapping) else {}
    raw = scoring.get("rank_payout")
    schedule = RANK_PAYOUT
    if isinstance(raw, list) and raw and all(_positive(value) for value in raw):
        total = math.fsum(float(value) for value in raw)
        schedule = tuple(float(value) / total for value in raw)
    return schedule, scoring.get("unpaid_ranks") == "burn"


def _positive(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int | float) and value > 0


def rank(standings: Sequence[Standing]) -> list[Standing]:
    eligible = [s for s in standings if s.eligible and s.score > 0]
    return sorted(eligible, key=lambda s: (-s.score, s.commit_block, s.hotkey))


def pool_payout(
    standings: Sequence[Standing],
    schedule: Sequence[float] = RANK_PAYOUT,
    *,
    burn_unpaid: bool = False,
) -> dict[str, float]:
    ordered = rank(standings)[: len(schedule)]
    shares = payout_schedule(len(ordered), schedule, burn_unpaid=burn_unpaid)
    return {standing.hotkey: share for standing, share in zip(ordered, shares, strict=True)}


def combine(
    pools: Mapping[str, Sequence[Standing]],
    shares: Mapping[str, float] = POOL_SHARES,
    schedule: Sequence[float] = RANK_PAYOUT,
    *,
    burn_to: str = "",
    burn_unpaid: bool = False,
) -> tuple[dict[str, float], dict[str, float]]:
    weights: dict[str, float] = {}
    burned: dict[str, float] = {}
    for pool, share in shares.items():
        paid = pool_payout(pools.get(pool, ()), schedule, burn_unpaid=burn_unpaid)
        unpaid = share * (1.0 - math.fsum(paid.values())) if paid else share
        if unpaid > 10.0**-DIGITS:
            burned[pool] = round(unpaid, DIGITS)
            if burn_to:
                weights[burn_to] = weights.get(burn_to, 0.0) + unpaid
        for hotkey, fraction in paid.items():
            weights[hotkey] = weights.get(hotkey, 0.0) + share * fraction
    total = math.fsum(weights.values())
    if total <= 0:
        return {}, burned
    return {hotkey: round(value / total, DIGITS) for hotkey, value in weights.items()}, burned
