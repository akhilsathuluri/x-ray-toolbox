"""Analytic benchmarks for the stochastic box SSO (known largest boxes).

Problems in d = 10 on [0, 1]^d, started from a point box at a known feasible design:
  cube:  |x_i - 0.5| <= 0.3 for all i        largest box: the cube, volume 0.6^10
  band:  |x0 + x1 - 1| <= 0.1, 8 free dims   largest box: 0.1 x 0.1 x 1^8, volume 0.01
  slab:  |x0 - 0.5| <= 0.02, 9 free dims     largest box: 0.04 x 1^9, volume 0.04
  ball:  ||x - 0.5|| <= 0.4                  largest box: cube of side 0.8/sqrt(10)

Metrics per run: volume / largest volume, smallest normalised width (free dims only where
applicable), purity on 20 000 fresh samples, purity on 2 000 random vertices of the box.

    pixi run python benchmarks/box_benchmark.py [seeds] [out.json]
"""

import json
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from xray.toolopt.XRayOpt import XRayOpt

D = 10
NAMES = [f"x{i}" for i in range(D)]


def feasible(problem, x):
    if problem == "cube":
        return np.all(np.abs(x - 0.5) <= 0.3, axis=-1)
    if problem == "band":
        return np.abs(x[..., 0] + x[..., 1] - 1) <= 0.1
    if problem == "slab":
        return np.abs(x[..., 0] - 0.5) <= 0.02
    if problem == "ball":
        return np.linalg.norm(x - 0.5, axis=-1) <= 0.4
    raise ValueError(problem)


LARGEST = {"cube": 0.6 ** D, "band": 0.01, "slab": 0.04, "ball": (0.8 / np.sqrt(D)) ** D}


class Analytic:
    problem_name = "analytic"

    def __init__(self, problem):
        self.problem = problem

    def _compute_commons(self, dv):
        self.var = dv.copy()

    def g(self):  # violation-like QoI: 0 if feasible, 1 otherwise
        x = self.var[NAMES].to_numpy(float)
        self.var["g"] = (~feasible(self.problem, x)).astype(float)


def run(args):
    problem, measure, seed, settings = args
    opt = XRayOpt(seed=seed, log_level=logging.WARNING)
    opt.max_exploration_iterations = opt.max_consolidation_iterations = settings["iterations"]
    opt.sample_size = settings["samples"]
    opt.trim_quality = measure
    opt.use_adaptive_growth_rate = settings["adaptive"]
    opt.min_purity = 0.05
    opt.growth_rate = settings["growth"]
    start = np.full(D, 0.5)
    opt.anchor = start if settings["anchor"] else None
    opt.vertex_fraction = settings.get("vertex_fraction", 0.0)
    opt.vertex_in_exploration = settings.get("vertex_in_exploration", False)
    dv = pd.DataFrame([[n, 0.0, 1.0] for n in NAMES], columns=["Variables", "Lower", "Upper"])
    qoi = pd.DataFrame([["g", -np.inf, 0.5]], columns=["Variables", "Lower", "Upper"])
    opt.setup_problem(Analytic(problem), dv, qoi)
    opt._set_initial_box(np.column_stack([start, start]))
    t = time.time()
    box, _ = opt.run_sso_stochastic_iteration()
    scale, n_verify = 1.0, 0
    if settings.get("verify_vertices"):
        box, scale, _, n_verify = opt.verify_vertices(box)
    secs = time.time() - t
    w = box[:, 1] - box[:, 0]
    rng = np.random.default_rng(seed + 1000)
    fresh = rng.uniform(box[:, 0], box[:, 1], (20000, D))
    verts = np.where(rng.integers(0, 2, (2000, D)).astype(bool), box[:, 1], box[:, 0])
    free = {"band": slice(2, D), "slab": slice(1, D)}.get(problem, slice(0, D))
    return {"problem": problem, "measure": measure, "seed": seed, "seconds": secs,
            "volume_ratio": float(np.prod(w) / LARGEST[problem]),
            "min_width": float(w.min()), "min_free_width": float(w[free].min()), "mean_free_width": float(w[free].mean()),
            "purity": float(feasible(problem, fresh).mean()), "vertex_purity": float(feasible(problem, verts).mean()),
            "verify_scale": scale, "verify_evaluations": n_verify}


def main(seeds=10, out=None, measures=("fraction", "samples"), settings=None):
    settings = settings or {"iterations": 20, "samples": 100, "adaptive": True, "growth": 0.05, "anchor": True}
    jobs = [(p, m, s, settings) for p, m, s in product(LARGEST, measures, range(seeds))]
    t = time.time()
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(run, jobs))
    df = pd.DataFrame(rows)
    summary = df.groupby(["problem", "measure"]).agg(
        volume_ratio_median=("volume_ratio", "median"), volume_ratio_min=("volume_ratio", "min"),
        mean_free_width=("mean_free_width", "median"), purity_median=("purity", "median"), purity_min=("purity", "min"),
        vertex_purity_median=("vertex_purity", "median"), seconds=("seconds", "median"))
    print(summary.round(3).to_string())
    print(f"total {time.time() - t:.0f}s for {len(jobs)} runs")
    if out:
        json.dump({"settings": settings, "runs": rows, "wall_seconds": time.time() - t}, open(out, "w"))
    return df


if __name__ == "__main__":
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    out = sys.argv[2] if len(sys.argv) > 2 else None
    variant = sys.argv[3] if len(sys.argv) > 3 else "base"
    base = {"iterations": 20, "samples": 100, "adaptive": True, "growth": 0.05, "anchor": True}
    variants = {"base": base,
                "vertex": base | {"vertex_fraction": 0.5},
                "vertex_all": base | {"vertex_fraction": 0.3, "vertex_in_exploration": True},
                "vertex_long": base | {"vertex_fraction": 0.5, "iterations": 40},
                "verified": base | {"vertex_fraction": 0.5, "verify_vertices": True}}
    main(seeds, out, measures=("samples",) if variant != "base" else ("fraction", "samples"), settings=variants[variant])
