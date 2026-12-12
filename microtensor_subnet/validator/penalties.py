from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

from microtensor_subnet.core.reports import PoolScore

R1: Final[str] = "R1"
R2: Final[str] = "R2"
R3: Final[str] = "R3"
R4: Final[str] = "R4"
R5: Final[str] = "R5"
R6: Final[str] = "R6"
ROW_CODES: Final[frozenset[str]] = frozenset({R1, R2, R3, R4})
SHARE_CODES: Final[frozenset[str]] = frozenset({R1, R4})
CLEAN: Final[str] = "clean"
PENALISED: Final[str] = "penalised"
BANNED: Final[str] = "banned"
DUPLICATE: Final[str] = "duplicate"
TIERS: Final[tuple[str, ...]] = (CLEAN, PENALISED, BANNED, DUPLICATE)
REVIEWS: Final[str] = "reviews"
CONFIRMED: Final[str] = "confirmed"
EVERY_ITEM: Final[str] = "*"
REASON_LIMIT: Final[int] = 200
DEFAULT_ROW_SHARE: Final[float] = 2.0
DEFAULT_SCORE_CUT: Final[float] = 75.0
MARKER: Final[re.Pattern[str]] = re.compile(r"<\|[^|<>\s]{1,64}\|>")
REASONS: Final[dict[str, str]] = {
    R1: "the model did not get the whole session in the first call",
    R2: "the first answered call changed the arena prompt or added a stop string",
    R3: "the harness writes the content, confirmed after review",
    R4: "the harness's own output cap cut the model off",
    R5: "same harness as an entry that committed earlier",
    R6: "a broken first reply was kept with no repair call and no relay; charged",
}


@dataclass(frozen=True, slots=True)
class Policy:
    on: bool = False
    penalised_can_win: bool = False
    row_share_percent: float = DEFAULT_ROW_SHARE
    score_cut_percent: float = DEFAULT_SCORE_CUT

    @classmethod
    def from_definition(cls, definition: Mapping[str, Any] | None) -> Policy:
        block = (definition or {}).get("penalties")
        if not isinstance(block, Mapping):
            return cls()
        share = block.get("row_share_percent")
        found = DEFAULT_ROW_SHARE
        if isinstance(share, int | float) and not isinstance(share, bool) and 0 < share <= 100:
            found = float(share)
        cut = block.get("score_cut_percent")
        kept = DEFAULT_SCORE_CUT
        if isinstance(cut, int | float) and not isinstance(cut, bool) and 0 <= cut <= 100:
            kept = float(cut)
        return cls(
            on=True,
            penalised_can_win=block.get("penalised_can_win") is True,
            row_share_percent=found,
            score_cut_percent=kept,
        )


def cut_scores(scores: Sequence[PoolScore], percent: float) -> list[PoolScore]:
    keep = max(0.0, 1.0 - percent / 100.0)
    return [
        dataclasses.replace(
            found,
            score=round(found.score * keep, 6),
            detail={**found.detail, "penalty_cut_percent": percent},
        )
        for found in scores
    ]


def stop_changed(sent: Any, arena: Iterable[str]) -> bool:
    found = [sent] if isinstance(sent, str) else list(sent or ())
    wanted = {str(stop) for stop in arena}
    return any(str(stop) not in wanted and not MARKER.fullmatch(str(stop)) for stop in found)


@dataclass(frozen=True, slots=True)
class Review:
    status: str
    items: frozenset[str]
    reason: str

    @property
    def confirmed(self) -> bool:
        return self.status == CONFIRMED

    def covers(self, item_id: str) -> bool:
        return EVERY_ITEM in self.items or item_id in self.items


def reviews_of(body: Mapping[str, Any] | None) -> dict[str, Review]:
    entries = (body or {}).get("entries")
    if not isinstance(entries, Mapping):
        return {}
    found: dict[str, Review] = {}
    for hotkey, raw in entries.items():
        if not isinstance(raw, Mapping) or str(raw.get("code") or R3) != R3:
            continue
        listed = raw.get("items")
        found[str(hotkey)] = Review(
            status=str(raw.get("status") or ""),
            items=frozenset(str(i) for i in listed) if isinstance(listed, list) else frozenset(),
            reason=str(raw.get("reason") or "")[:REASON_LIMIT],
        )
    return found


@dataclass(slots=True)
class Verdict:
    tier: str = CLEAN
    codes: dict[str, dict[str, Any]] = field(default_factory=dict)
    why: list[str] = field(default_factory=list)
    score_before: float = 0.0
    score_after: float = 0.0

    def wire(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "codes": {code: dict(entry) for code, entry in sorted(self.codes.items())},
            "why": list(self.why),
            "score_before": round(self.score_before, 6),
            "score_after": round(self.score_after, 6),
        }


def rows_by_code(
    row_codes: Mapping[tuple[str, str], Iterable[str]],
) -> dict[str, set[tuple[str, str]]]:
    found: dict[str, set[tuple[str, str]]] = {}
    for key, codes in row_codes.items():
        for code in codes:
            found.setdefault(code, set()).add(key)
    return found


def broken_items(row_codes: Mapping[tuple[str, str], Iterable[str]]) -> dict[str, list[str]]:
    found: dict[str, set[str]] = {}
    for (item_id, _), codes in row_codes.items():
        hit = ROW_CODES.intersection(codes)
        if hit:
            found.setdefault(item_id, set()).update(hit)
    return {item_id: sorted(codes) for item_id, codes in found.items()}


def judge(
    row_codes: Mapping[tuple[str, str], Iterable[str]],
    *,
    system_items: int,
    answered: int,
    cut_percent: int,
    policy: Policy,
    review: Review | None = None,
    earlier: str = "",
    banned: str = "",
) -> Verdict:
    rows = rows_by_code(row_codes)
    verdict = Verdict()
    for code, keys in sorted(rows.items()):
        reason = REASONS.get(code, code)
        if code == R3 and review is not None and review.reason:
            reason = review.reason
        verdict.codes[code] = {
            "items": sorted({item_id for item_id, _ in keys}),
            "rows": len(keys),
            "reason": reason,
        }
    if review is not None and review.confirmed and R3 not in verdict.codes:
        verdict.codes[R3] = {"items": [], "rows": 0, "reason": review.reason or REASONS[R3]}
    if banned:
        verdict.tier = BANNED
        verdict.why.append(banned)
        return verdict
    if earlier:
        verdict.codes[R5] = {"items": [], "rows": 0, "reason": earlier}
        verdict.tier = DUPLICATE
        verdict.why.append(f"R5 {earlier}")
        return verdict
    if rows.get(R2):
        verdict.why.append(f"R2 on {len(verdict.codes[R2]['items'])} system items")
    if review is not None and review.confirmed:
        verdict.why.append("R3 confirmed after review")
    cuts = len(rows.get(R4, ()))
    if cut_percent and answered and cuts * 100 > cut_percent * answered:
        verdict.why.append(f"R4 on {cuts} of {answered} answered system items")
    broken = {item_id for code in SHARE_CODES for item_id, _ in rows.get(code, ())}
    if system_items and len(broken) * 100 > policy.row_share_percent * system_items:
        verdict.why.append(f"R1 or R4 on {len(broken)} of {system_items} system items")
    if verdict.why:
        verdict.tier = PENALISED
    return verdict


def out_of_running(verdicts: Mapping[str, Verdict], policy: Policy) -> set[str]:
    return {
        hotkey
        for hotkey, verdict in verdicts.items()
        if verdict.tier in (BANNED, DUPLICATE)
        or (verdict.tier == PENALISED and not policy.penalised_can_win)
    }


def tier_ranks(verdicts: Mapping[str, Verdict]) -> dict[str, int]:
    return {hotkey: TIERS.index(verdict.tier) for hotkey, verdict in verdicts.items()}
