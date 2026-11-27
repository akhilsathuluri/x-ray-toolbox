"""Product-family commonality from per-variant solution boxes (minimal version).

Given the solution box of each product variant (one row per design variable, columns
lower/upper) and a grouping of design variables into components, find for each component
the fewest component variants that cover the family: variants can share a component when
their boxes intersect on all of that component's design variables (Eichstetter et al. 2015;
LPL optimisation toolbox ``Tools/ProductFamilyDesign``, Apache-2.0).

Families are small (a handful of variants), so the minimal grouping is found exactly by
enumerating set partitions (Bell number B_n; B_6 = 203).
"""

from itertools import combinations

import numpy as np


def intersection(boxes):
    """Common box of several (d, 2) boxes, or None if they do not all intersect."""
    boxes = np.asarray(boxes, float)
    lo, hi = boxes[:, :, 0].max(axis=0), boxes[:, :, 1].min(axis=0)
    return np.column_stack([lo, hi]) if np.all(lo <= hi) else None


def set_partitions(items):
    """All partitions of ``items`` into non-empty groups (restricted growth strings)."""
    items = list(items)
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for partition in set_partitions(rest):
        yield [[first]] + partition
        for i in range(len(partition)):
            yield partition[:i] + [[first] + partition[i]] + partition[i + 1:]


def minimal_groups(boxes: dict, dims):
    """Fewest groups of variants whose boxes intersect on ``dims``.

    Ties are broken by the largest smallest-normalised width of the shared boxes, so the
    chosen grouping leaves the most design freedom. Returns a list of
    ``(variants, shared_box)`` with ``shared_box`` of shape (len(dims), 2).
    """
    names = list(boxes)
    sub = {v: np.asarray(boxes[v], float)[list(dims)] for v in names}
    stacked = np.stack([sub[v] for v in names])  # (variants, dims, 2)
    span = stacked[:, :, 1].max(axis=0) - stacked[:, :, 0].min(axis=0)  # per dim
    best, best_key = None, None
    for partition in set_partitions(names):
        shared = [intersection([sub[v] for v in group]) for group in partition]
        if any(s is None for s in shared):
            continue
        widths = [np.min((s[:, 1] - s[:, 0]) / np.where(span > 0, span, 1.0)) for s in shared]
        key = (len(partition), -min(widths))
        if best_key is None or key < best_key:
            best, best_key = list(zip([tuple(g) for g in partition], shared)), key
    return best


def commonality(boxes: dict, components: dict):
    """Minimal component variants per component and the total count N_c.

    ``components`` maps a component name to the indices of its design variables.
    Returns ``{"components": {name: groups}, "n_unique": N_c, "n_without_sharing": ...}``.
    """
    result = {name: minimal_groups(boxes, dims) for name, dims in components.items()}
    return {
        "components": result,
        "n_unique": sum(len(groups) for groups in result.values()),
        "n_without_sharing": len(components) * len(boxes),
    }


def pairwise_shareable(boxes: dict, dims):
    """Pairs of variants whose boxes intersect on ``dims``."""
    return [(a, b) for a, b in combinations(boxes, 2)
            if intersection([np.asarray(boxes[a])[list(dims)], np.asarray(boxes[b])[list(dims)]]) is not None]
