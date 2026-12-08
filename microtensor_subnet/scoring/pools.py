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
UNKNOWN_BLOCK: Final[int] = 2**62
PER_COLDKEY: Final[str] = "one_entry_per_coldkey"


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


def winner_rule(definition: Mapping[str, Any] | None) -> tuple[bool, float]:
    block = (definition or {}).get("scoring")
    scoring: Mapping[str, Any] = block if isinstance(block, Mapping) else {}
    margin = scoring.get("margin", 0)
    return scoring.get("winner_takes_all") is True, float(margin) if _positive(margin) else 0.0


def winner(
    pools: Mapping[str, Sequence[Standing]],
    shares: Mapping[str, float] = POOL_SHARES,
    margin: float = 0.0,
    tiers: Mapping[str, int] | None = None,
) -> str | None:
    overall: dict[str, float] = {}
    blocks: dict[str, int] = {}
    for pool, share in shares.items():
        for standing in pools.get(pool, ()):
            block = standing.commit_block if standing.commit_block > 0 else UNKNOWN_BLOCK
            blocks[standing.hotkey] = min(blocks.get(standing.hotkey, UNKNOWN_BLOCK), block)
            if standing.eligible and standing.score > 0:
                gained = share * standing.score
                overall[standing.hotkey] = overall.get(standing.hotkey, 0.0) + gained
    if not overall:
        return None
    if tiers:
        top = min(tiers.get(hotkey, 0) for hotkey in overall)
        overall = {h: s for h, s in overall.items() if tiers.get(h, 0) == top}
    best = max(overall.values())
    tied = [hotkey for hotkey, score in overall.items() if score >= best - margin - 1e-12]
    return min(tied, key=lambda hotkey: (blocks.get(hotkey, UNKNOWN_BLOCK), hotkey))


def per_coldkey(definition: Mapping[str, Any] | None) -> bool:
    return (definition or {}).get(PER_COLDKEY) is True


def later_entries(entries: Mapping[str, tuple[str, int]]) -> set[str]:
    first: dict[str, tuple[int, str]] = {}
    for hotkey, (coldkey, block) in entries.items():
        if not coldkey:
            continue
        key = (block if block > 0 else UNKNOWN_BLOCK, hotkey)
        if coldkey not in first or key < first[coldkey]:
            first[coldkey] = key
    return {
        hotkey
        for hotkey, (coldkey, _) in entries.items()
        if coldkey and first[coldkey][1] != hotkey
    }


def without(
    standings: Mapping[str, Sequence[Standing]], dropped: set[str]
) -> dict[str, list[Standing]]:
    return {
        pool: [standing for standing in rows if standing.hotkey not in dropped]
        for pool, rows in standings.items()
    }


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
    winner_takes_all: bool = False,
    margin: float = 0.0,
    tiers: Mapping[str, int] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    if winner_takes_all:
        won = winner(pools, shares, margin, tiers)
        if won is not None:
            return {won: 1.0}, {}
        everything = {pool: round(share, DIGITS) for pool, share in shares.items()}
        return ({burn_to: 1.0} if burn_to else {}), everything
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
