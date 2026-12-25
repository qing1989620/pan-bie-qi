"""Reciprocal rank fusion for independent routes on a common skill snapshot."""
from collections import defaultdict
from collections.abc import Iterable
from math import isfinite


def fuse_routes(
    routes: Iterable[Iterable[str]], *, limit: int = 10, offset: float = 10
) -> list[str]:
    """Sum reciprocal ranks, resolving ties by earliest appearance.

    Pass version-specific, gate-approved identifiers only. Each route can
    contribute at most one vote per identifier.
    """
    if limit < 0 or offset < 0 or not isfinite(offset):
        raise ValueError("Invalid fusion limit or offset")
    scores = defaultdict(float)
    for route in routes:
        if isinstance(route, (str, bytes)):
            raise TypeError("Expected ranked identifiers")
        for rank, key in enumerate(dict.fromkeys(route), start=1):
            if not isinstance(key, str) or not key.strip():
                raise ValueError("Missing skill identity")
            scores[key] += 1 / (offset + rank)
    return sorted(scores, key=scores.get, reverse=True)[:limit]
