import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from xray.toolopt.XRayOpt import XRayOpt
from xray.toolopt.compensation import CompensatedProblem
from xray.toolopt import family

ROOT = Path(__file__).resolve().parents[1]


def table(rows):
    return pd.DataFrame(rows, columns=["Variables", "Lower", "Upper"])


class SumBelowOne:
    """x1 + x2 <= 1 on [0, 1]^2: the largest box is a quarter of the unit square."""

    problem_name = "sum"

    def _compute_commons(self, dv):
        self.var = dv.copy()

    def s(self):
        self.var["s"] = self.var["x1"] + self.var["x2"]


class Tracking:
    """|a - b| <= 0.05: feasible only if the compensation variable b follows a."""

    problem_name = "tracking"

    def _compute_commons(self, dv):
        self.var = dv.copy()

    def err(self):
        self.var["err"] = np.abs(self.var["a"] - self.var["b"])


def run(problem, dv, qoi, seed=0, iterations=15, samples=200, init=None):
    opt = XRayOpt(seed=seed, log_level=logging.WARNING)
    opt.max_exploration_iterations = opt.max_consolidation_iterations = iterations
    opt.sample_size = samples
    opt.setup_problem(problem, dv, qoi)
    opt._set_initial_box(init)
    box, measure = opt.run_sso_stochastic_iteration()
    return opt, box, measure


@pytest.mark.parametrize("lower", [-1.0, -np.inf])
def test_box_lies_inside_the_feasible_region_and_is_large(lower):
    dv = table([["x1", 0.0, 1.0], ["x2", 0.0, 1.0]])
    qoi = table([["s", lower, 1.0]])
    init = np.array([[0.25, 0.25], [0.25, 0.25]])
    opt, box, measure = run(SumBelowOne(), dv, qoi, init=init)
    samples = np.random.default_rng(1).uniform(box[:, 0], box[:, 1], (20000, 2))
    assert (samples.sum(axis=1) <= 1.0).mean() > 0.97  # sampled boxes are pure up to sampling
    assert np.isfinite(measure)
    assert np.prod(box[:, 1] - box[:, 0]) > 0.15  # optimum is 0.25


def test_compensation_lets_the_a_space_span_what_b_can_follow():
    qoi = table([["err", -np.inf, 0.05]])
    init = np.array([[0.5, 0.5], [0.5, 0.5]])
    # a and b both in the box: they must stay within 0.05 of each other
    _, box_ab, _ = run(Tracking(), table([["a", 0, 1], ["b", 0, 1]]), qoi, init=init)
    assert (box_ab[0, 1] - box_ab[0, 0]) < 0.15
    # b compensated per design: (almost) every a is feasible
    comp = CompensatedProblem(Tracking(), table([["b", 0, 1]]), qoi, n_candidates=64, seed=1)
    _, box_a, _ = run(comp, table([["a", 0, 1]]), qoi, init=np.array([[0.5, 0.5]]))
    assert (box_a[0, 1] - box_a[0, 0]) > 0.9
    assert comp.var["b:violation"].lt(0).mean() > 0.9  # chosen b mostly feasible


def test_compensated_problem_keeps_the_best_candidate_per_design():
    comp = CompensatedProblem(Tracking(), table([["b", 0, 1]]), table([["err", -np.inf, 0.05]]),
                              n_candidates=5, b_nominal=[0.3], seed=0)
    comp._compute_commons(pd.DataFrame({"a": [0.3, 0.9]}))
    assert comp.var.loc[0, "b:b"] == pytest.approx(0.3)  # nominal candidate is exact here
    assert comp.var.loc[0, "err"] == pytest.approx(0.0)
    assert comp.n_evaluations == 10


def test_minimal_groups_of_overlapping_intervals():
    boxes = {"v1": [[0.0, 2.0]], "v2": [[1.0, 3.0]], "v3": [[2.5, 4.0]]}
    groups = family.minimal_groups(boxes, [0])
    assert len(groups) == 2
    shared = dict(groups)
    assert ("v1", "v2") in shared and shared[("v1", "v2")].tolist() == [[1.0, 2.0]]


def test_commonality_counts_components_across_variants():
    # dims 0-1: motor (shareable), dim 2: link length (disjoint)
    boxes = {"v1": [[0, 1], [0, 1], [0.1, 0.3]], "v2": [[0.5, 2], [0.2, 2], [0.5, 0.6]]}
    res = family.commonality(boxes, {"motor": [0, 1], "link": [2]})
    assert res["n_without_sharing"] == 4
    assert res["n_unique"] == 3
    assert len(res["components"]["motor"]) == 1
    assert family.pairwise_shareable(boxes, [2]) == []


def test_set_partitions_count_is_bell_number():
    assert [sum(1 for _ in family.set_partitions(range(n))) for n in range(1, 7)] == [1, 2, 5, 15, 52, 203]


def test_crash_design_result_unchanged_by_refactor():
    import sys

    sys.path.insert(0, str(ROOT))
    from problems.CrashDesign.library.CrashDesign import CrashDesign

    opt = XRayOpt(seed=0, log_level=logging.WARNING)
    opt._setup_problem(problem_path=str(ROOT / "problems/CrashDesign"), problem_class=CrashDesign())
    opt._set_initial_box(np.column_stack([[4.05e5, 2e3, 4.05e5, 15.6, 0.3, 0.3]] * 2))
    _, measure = opt.run_sso_stochastic_iteration()
    assert measure == pytest.approx(40716163565560.09, rel=1e-12)


class ThinSlab:
    """10-D problem feasible only in a thin slab |x0 - 0.5| <= 0.02 (other dims free)."""

    problem_name = "slab"

    def _compute_commons(self, dv):
        self.var = dv.copy()

    def d(self):
        self.var["d"] = np.abs(self.var["x0"] - 0.5)


def test_thin_feasible_region_from_a_point_start_gives_a_pure_nonzero_box():
    names = [f"x{i}" for i in range(10)]
    dv = table([[n, 0.0, 1.0] for n in names])
    qoi = table([["d", -np.inf, 0.02]])
    start = np.full(10, 0.5)
    opt = XRayOpt(seed=0, log_level=logging.WARNING)
    opt.max_exploration_iterations = opt.max_consolidation_iterations = 15
    opt.sample_size = 100
    opt.anchor = start
    opt.trim_quality = "samples"
    opt.use_adaptive_growth_rate = True
    opt.min_purity = 0.05
    opt.setup_problem(ThinSlab(), dv, qoi)
    opt._set_initial_box(np.column_stack([start, start]))
    box, measure = opt.run_sso_stochastic_iteration()
    assert measure > 0
    assert np.all((box[:, 0] <= start) & (start <= box[:, 1]))  # contains the start design
    fresh = np.random.default_rng(3).uniform(box[:, 0], box[:, 1], (20000, 10))
    assert (np.abs(fresh[:, 0] - 0.5) <= 0.02).mean() > 0.95
    assert np.min(box[1:, 1] - box[1:, 0]) > 0.3  # the free dimensions grow


def test_fixed_compensation_candidates_make_feasibility_deterministic():
    comp = CompensatedProblem(Tracking(), table([["b", 0, 1]]), table([["err", -np.inf, 0.05]]), n_candidates=8, seed=0)
    a = pd.DataFrame({"a": np.linspace(0, 1, 50)})
    comp._compute_commons(a)
    first = comp.var["b:violation"].to_numpy().copy()
    comp._compute_commons(a)
    np.testing.assert_array_equal(comp.var["b:violation"].to_numpy(), first)


def test_cost_optimal_sharing_crosses_over_at_the_analytic_complexity_cost():
    # 1-D: variant intervals [0, 2] and [1, 3], unit cost c(x) = x, unit volumes.
    # separate: x = (0, 1) -> 0 + 1 + 2 c_C;  shared: x = 1 on [1, 2] -> 2 + c_C.
    # sharing pays iff c_C > 1.
    boxes = {"v1": [[0.0, 2.0]], "v2": [[1.0, 3.0]]}
    kw = dict(components={"c": [0]}, volumes={"v1": 1.0, "v2": 1.0}, unit_cost={"c": lambda x: x[0]}, direction={"c": [1]})
    low = family.cost_optimal_commonality(boxes, complexity_cost={"c": 0.5}, **kw)
    high = family.cost_optimal_commonality(boxes, complexity_cost={"c": 2.0}, **kw)
    assert len(low["components"]["c"]["best"]["groups"]) == 2 and low["family_cost"] == pytest.approx(2.0)
    assert len(high["components"]["c"]["best"]["groups"]) == 1 and high["family_cost"] == pytest.approx(4.0)
    costs = {len(o["groups"]): o["cost"] for o in low["components"]["c"]["options"]}
    assert costs == {2: pytest.approx(2.0), 1: pytest.approx(2.5)}


def test_cheapest_point_respects_cost_direction_and_margin():
    box = [[0.0, 10.0], [0.0, 10.0], [0.0, 10.0]]
    np.testing.assert_allclose(family.cheapest_point(box, [1, -1, 0], margin=0.05), [0.5, 9.5, 5.0])


def test_economies_of_scale_can_make_sharing_pay_without_complexity_cost():
    boxes = {"v1": [[0.0, 2.0]], "v2": [[1.0, 3.0]]}
    res = family.cost_optimal_commonality(
        boxes, {"c": [0]}, {"v1": 1.0, "v2": 1.0}, {"c": lambda x: 1.0 + x[0]}, {"c": [1]}, {"c": 0.0},
        scale={"c": family.power_law_scale(1.0, 0.5)})
    # separate: 1*1*1 + 1*2*1 = 3; shared: 2 * 2 * 2^-0.5 = 2.83
    assert len(res["components"]["c"]["best"]["groups"]) == 1
    assert res["family_cost"] == pytest.approx(4 / np.sqrt(2))


def test_explicit_candidate_set_is_used_for_every_design():
    cand = np.array([[0.1], [0.5], [0.9]])
    comp = CompensatedProblem(Tracking(), table([["b", 0, 1]]), table([["err", -np.inf, 0.05]]), candidates=cand)
    comp._compute_commons(pd.DataFrame({"a": [0.48, 0.12, 0.7]}))
    np.testing.assert_allclose(comp.var["b:b"], [0.5, 0.1, 0.5])  # nearest candidate wins
    assert comp.var["b:violation"].tolist()[:2] == pytest.approx([-0.6, -0.6]) and comp.n_evaluations == 9


class Disk:
    """||x - 0.5|| <= 0.4 in 2-D: the largest inscribed square has half-width 0.4/sqrt(2)."""

    problem_name = "disk"

    def _compute_commons(self, dv):
        self.var = dv.copy()

    def r(self):
        self.var["r"] = np.hypot(self.var["x1"] - 0.5, self.var["x2"] - 0.5)


def test_vertex_verification_shrinks_a_box_with_infeasible_corners():
    opt = XRayOpt(seed=0, log_level=logging.WARNING)
    opt.setup_problem(Disk(), table([["x1", 0, 1], ["x2", 0, 1]]), table([["r", -np.inf, 0.4]]))
    too_big = np.array([[0.1, 0.9], [0.1, 0.9]])  # corners at radius 0.566
    box, scale, purity, n = opt.verify_vertices(too_big, n_vertices=200, target=0.99, steps=8)
    half = (box[:, 1] - box[:, 0]) / 2
    assert np.hypot(*half) <= 0.4 + 1e-9  # every corner inside the disk
    assert scale > 0.6 and purity >= 0.99 and n == 200 * 9
    ok_box = np.array([[0.3, 0.7], [0.3, 0.7]])
    assert opt.verify_vertices(ok_box, n_vertices=100)[1] == 1.0


class Window:
    """Feasible iff x in [lo, hi] (y is free)."""

    problem_name = "window"

    def __init__(self, lo, hi):
        self.lo, self.hi = lo, hi

    def _compute_commons(self, dv):
        self.var = dv.copy()

    def d(self):
        self.var["d"] = np.maximum(self.lo - self.var["x"], self.var["x"] - self.hi)


def test_family_problem_gives_shared_variables_a_common_feasible_interval():
    q = table([["d", -np.inf, 0.0]])
    fam = family.FamilyProblem({"v1": (Window(0.0, 0.6), q), "v2": (Window(0.4, 1.0), q)}, ["x", "y"], shared=["x"])
    assert fam.joint_columns() == ["x", "v1:y", "v2:y"]
    opt = XRayOpt(seed=0, log_level=logging.WARNING)
    opt.max_exploration_iterations = opt.max_consolidation_iterations = 15
    opt.sample_size = 100
    opt.trim_quality = "samples"
    opt.use_adaptive_growth_rate = True
    opt.min_purity = 0.05
    opt.anchor = np.array([0.5, 0.5, 0.5])
    opt.setup_problem(fam, fam.joint_dv_space(table([["x", 0, 1], ["y", 0, 1]])), fam.qoi_space())
    opt._set_initial_box(np.column_stack([opt.anchor, opt.anchor]))
    box, _ = opt.run_sso_stochastic_iteration()
    boxes = fam.split(box)
    np.testing.assert_allclose(boxes["v1"][0], boxes["v2"][0])  # one shared interval
    assert 0.4 - 1e-9 <= box[0, 0] and box[0, 1] <= 0.6 + 1e-9 and box[0, 1] - box[0, 0] > 0.12
    assert min(box[1, 1] - box[1, 0], box[2, 1] - box[2, 0]) > 0.6  # private y grows freely
