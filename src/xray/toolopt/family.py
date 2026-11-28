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


# ---- cost-optimal commonality (Rötzer, Berger, Zimmermann 2022, Eq. 1-2) -------------------
#
#   C_PF = sum_j sum_i N_ij c_j(x_ij) d_j(N_ij)  +  sum_j n_CV,j c_C,j
#
# N_ij: production volume of variant i of component j (sum of the product volumes sharing it),
# c_j: design-dependent unit cost, d_j: economies-of-scale factor, c_C,j: complexity cost per
# component variant. The paper does not state d_j; ``power_law_scale`` is an assumed form.
# With box solution spaces the components decouple, so each component's commonality pattern
# is optimised independently and exactly (all set partitions of the product variants).


def power_law_scale(n_ref=1.0, exponent=0.0):
    """d(N) = (N / n_ref)^-exponent (no economies of scale for exponent 0)."""
    return lambda n: (n / n_ref) ** (-exponent)


def cheapest_point(box, direction, margin=0.0):
    """Design in ``box`` (dims x 2) at the cheap end of each dimension.

    ``direction`` per dimension: +1 cost increases with the value (take the lower end),
    -1 cost decreases with the value (upper end), 0 cost-neutral (box centre). ``margin``
    pulls the point inside by that fraction of the width (box corners are where a sampled
    box is least reliable).
    """
    box = np.asarray(box, float)
    lo, hi, d = box[:, 0], box[:, 1], np.asarray(direction, float)
    w = hi - lo
    return np.where(d > 0, lo + margin * w, np.where(d < 0, hi - margin * w, (lo + hi) / 2))


def cost_optimal_commonality(boxes: dict, components: dict, volumes: dict, unit_cost: dict,
                             direction: dict, complexity_cost: dict, scale=None, margin=0.0):
    """Cost-optimal grouping and design per component.

    ``components``: name -> design-variable indices; ``unit_cost``: name -> c_j(x) on that
    component's variables; ``direction``: name -> per-variable cost direction (see
    ``cheapest_point``); ``complexity_cost``: name -> c_C,j; ``volumes``: product -> N_k;
    ``scale``: name -> d_j (default: no economies of scale).
    Returns per component the best grouping, its cost, and the cost of every valid grouping.
    """
    names = list(boxes)
    result, total = {}, 0.0
    for comp, dims in components.items():
        d = (scale or {}).get(comp, lambda n: 1.0)
        sub = {v: np.asarray(boxes[v], float)[list(dims)] for v in names}
        options = []
        for partition in set_partitions(names):
            groups, cost = [], 0.0
            for g in partition:
                shared = intersection([sub[v] for v in g])
                if shared is None:
                    break
                x = cheapest_point(shared, direction[comp], margin)
                n = sum(volumes[v] for v in g)
                cost += n * unit_cost[comp](x) * d(n) + complexity_cost[comp]
                groups.append({"variants": list(g), "design": x.tolist(), "volume": n})
            else:
                options.append({"groups": groups, "cost": float(cost)})
        best = min(options, key=lambda o: (o["cost"], len(o["groups"])))
        result[comp] = {"best": best, "options": options}
        total += best["cost"]
    return {"components": result, "family_cost": total,
            "n_unique": sum(len(r["best"]["groups"]) for r in result.values())}


# ---- family-aware solution spaces ------------------------------------------------------
#
# Intersecting independently grown boxes makes commonality depend on where each box lands.
# Instead, for a given sharing pattern, compute ONE box over the joint design vector
#   [shared variables (one copy), private variables of variant 1, ..., of variant n]
# whose QoIs are each variant's largest requirement violation (feasible iff all <= 0).
# Shared components then get a common permissible region by construction, and patterns
# can be compared by the joint box measure.


class FamilyProblem:
    """x-ray problem over the joint design vector of a product family.

    ``variants``: name -> (problem, qoi_space) with the usual x-ray problem interface;
    ``dv_names``: design variables of one product; ``shared``: those shared by all
    variants. Private columns are named ``"<variant>:<dv>"``; QoIs are ``"viol:<variant>"``
    (upper bound 0). A ``CompensatedProblem`` may be used as a variant problem.
    """

    def __init__(self, variants: dict, dv_names, shared, normalise=True):
        from xray.toolopt.compensation import requirement_violation

        self._violation = requirement_violation
        self.variants = variants
        self.dv_names = list(dv_names)
        self.shared = [d for d in self.dv_names if d in set(shared)]
        self.private = [d for d in self.dv_names if d not in set(shared)]
        self.normalise = normalise
        self.problem_name = "family"
        self.qoi_names = [f"viol:{v}" for v in variants]

    def joint_columns(self):
        return self.shared + [f"{v}:{d}" for v in self.variants for d in self.private]

    def joint_dv_space(self, dv_space):
        """Joint design-variable table from one product's table (Variables, Lower, Upper)."""
        import pandas as pd

        base = dv_space.set_index("Variables")
        rows = [[c, *base.loc[c.split(":")[-1], ["Lower", "Upper"]].tolist()] for c in self.joint_columns()]
        return pd.DataFrame(rows, columns=["Variables", "Lower", "Upper"])

    def qoi_space(self):
        import pandas as pd

        return pd.DataFrame([[q, -np.inf, 0.0] for q in self.qoi_names], columns=["Variables", "Lower", "Upper"])

    def _compute_commons(self, joint):
        import pandas as pd

        self.var = joint.reset_index(drop=True).copy()
        for v, (problem, qoi_space) in self.variants.items():
            x = pd.DataFrame({d: self.var[d] if d in self.shared else self.var[f"{v}:{d}"] for d in self.dv_names})
            problem._compute_commons(x)
            if "b:violation" in getattr(problem, "var", {}):  # compensated: already a violation
                viol = problem.var["b:violation"].to_numpy(float)
            else:
                names = qoi_space.Variables.to_list()
                for name in names:
                    getattr(problem, name)()
                viol = self._violation(problem.var[names].to_numpy(float), qoi_space.Lower.to_numpy(float),
                                       qoi_space.Upper.to_numpy(float), self.normalise)
            self.var[f"viol:{v}"] = viol

    def __getattr__(self, name):
        if name in self.__dict__.get("qoi_names", ()):
            return lambda: None
        raise AttributeError(name)

    def split(self, joint_box):
        """Per-variant boxes (rows in ``dv_names`` order) from a joint box."""
        cols = self.joint_columns()
        jb = {c: np.asarray(joint_box)[i] for i, c in enumerate(cols)}
        return {v: np.array([jb[d] if d in self.shared else jb[f"{v}:{d}"] for d in self.dv_names]) for v in self.variants}
