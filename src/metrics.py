"""Common, explicit metrics for individual runs and repeated trials."""

from math import isclose
from typing import Iterable

HIT_ABS_TOL = 1e-8
HIT_REL_TOL = 1e-9


def improvement_pct(start: float, final: float) -> float:
    return 100 * (start - final) / start if start else 0.0


def optimal_hit(final: float, optimum: float | None) -> bool | None:
    if optimum is None:
        return None
    return isclose(final, optimum, abs_tol=HIT_ABS_TOL, rel_tol=HIT_REL_TOL)


def gap_pct(final: float, optimum: float | None) -> float | None:
    if optimum is None:
        return None
    if optimum == 0:
        return 0.0 if final == 0 else None
    return 100 * (final - optimum) / optimum


def hit_rate(hits: Iterable[bool | None]) -> float | None:
    known = [hit for hit in hits if hit is not None]
    return 100 * sum(known) / len(known) if known else None
