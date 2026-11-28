from __future__ import annotations

from collections.abc import Sequence


def repetition(tokens: Sequence[int], size: int) -> float:
    total = len(tokens) - size + 1
    if size <= 0 or total <= 0:
        return 0.0
    unique = len({tuple(tokens[i : i + size]) for i in range(total)})
    return 1.0 - unique / total


def smallest_period(tokens: Sequence[int]) -> int:
    if not tokens:
        return 0
    failure = [0] * len(tokens)
    matched = 0
    for index in range(1, len(tokens)):
        while matched and tokens[index] != tokens[matched]:
            matched = failure[matched - 1]
        if tokens[index] == tokens[matched]:
            matched += 1
        failure[index] = matched
    return len(tokens) - failure[-1]


def tail_repeats(tokens: Sequence[int], tail: int, max_period: int, min_repeats: int) -> bool:
    window = list(tokens[-tail:]) if tail > 0 else []
    if not window:
        return False
    period = smallest_period(window)
    return period <= max_period and len(window) >= min_repeats * period


def looped(
    tokens: Sequence[int],
    *,
    cap: int,
    size: int,
    max_repetition: float,
    tail: int,
    max_period: int,
    min_repeats: int,
) -> list[str]:
    found: list[str] = []
    if cap and len(tokens) >= cap:
        found.append("cap")
    if repetition(tokens, size) > max_repetition:
        found.append("repetition")
    if tail_repeats(tokens, tail, max_period, min_repeats):
        found.append("tail")
    return found
