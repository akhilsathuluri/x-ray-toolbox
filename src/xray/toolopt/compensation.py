"""Solution-compensation spaces (minimal version).

Design variables are split into A-space variables, for which permissible ranges are
computed, and B-space (compensation) variables, which may be chosen per A-space design
to meet the requirements (e.g. controller gains, which cost little to change). An A-space
design is feasible if *some* B-space choice makes it feasible.

Reference implementations: Barthelmes et al. (2023, 2025) and the LPL optimisation toolbox
(MATLAB, Apache-2.0, ``Tutorial/tutorial_05_compensation.m``), which optimises the B-space
variables for each A-space sample. This minimal version replaces that inner optimisation
by a batched search over ``n_candidates`` B-space candidates per A-space sample, so a
single batched call of the underlying problem evaluates all candidates. By default the
candidate set is drawn once and reused for every design (common random numbers), so a
design's feasibility is a fixed property rather than a random draw.
"""

import numpy as np
import pandas as pd


def requirement_violation(qoi, lower, upper, normalise=True):
    """Largest requirement violation per row (negative: all requirements met)."""
    scale = 1.0
    if normalise:
        bound = np.where(np.isfinite(upper), upper, lower)
        scale = np.where(np.isfinite(bound) & (bound != 0), np.abs(bound), 1.0)
    return np.max(np.maximum((lower - qoi) / scale, (qoi - upper) / scale), axis=-1)


class CompensatedProblem:
    """Wrap an x-ray problem so that its B-space variables are compensated.

    The wrapped problem follows the x-ray interface (``_compute_commons`` + one method per
    QoI writing a column of ``self.var``). The wrapper exposes the same QoI methods over the
    A-space variables only; after evaluation ``self.var`` also holds the chosen B-space
    values (columns prefixed ``b:``) for inspection.
    """

    def __init__(self, problem, b_space: pd.DataFrame, qoi_space: pd.DataFrame,
                 n_candidates=16, b_nominal=None, normalise=True, seed=0, fixed_candidates=True,
                 candidates=None):
        self.problem = problem
        self.problem_name = f"{getattr(problem, 'problem_name', 'problem')} (compensated)"
        self.b_names = b_space.Variables.to_list()
        self.b_lower = b_space.Lower.to_numpy(float)
        self.b_upper = b_space.Upper.to_numpy(float)
        self.qoi_names = qoi_space.Variables.to_list()
        self.qoi_lower = qoi_space.Lower.to_numpy(float)
        self.qoi_upper = qoi_space.Upper.to_numpy(float)
        self.n_candidates = n_candidates
        self.b_nominal = None if b_nominal is None else np.asarray(b_nominal, float)
        self.normalise = normalise
        self.rng = np.random.default_rng(seed)
        self.n_evaluations = 0
        self.fixed_candidates = fixed_candidates or candidates is not None
        if candidates is not None:  # explicit (e.g. structured) candidate set, shape (k, n_b)
            self.candidates = np.asarray(candidates, float)
            self.n_candidates = len(self.candidates)
        else:
            self.candidates = self._draw(1)[0] if fixed_candidates else None

    def _draw(self, n):
        b = self.rng.uniform(self.b_lower, self.b_upper, (n, self.n_candidates, len(self.b_names)))
        if self.b_nominal is not None:
            b[:, 0] = self.b_nominal
        return b

    def _candidates(self, n):
        if self.fixed_candidates:
            return np.broadcast_to(self.candidates, (n,) + self.candidates.shape)
        return self._draw(n)

    def _compute_commons(self, a_samples: pd.DataFrame):
        n, k = len(a_samples), self.n_candidates
        b = self._candidates(n)
        full = a_samples.loc[a_samples.index.repeat(k)].reset_index(drop=True)
        for j, name in enumerate(self.b_names):
            full[name] = b[:, :, j].reshape(-1)
        self.problem._compute_commons(full)
        for name in self.qoi_names:
            getattr(self.problem, name)()
        qoi = self.problem.var[self.qoi_names].to_numpy(float).reshape(n, k, -1)
        self.n_evaluations += n * k
        violation = requirement_violation(qoi, self.qoi_lower, self.qoi_upper, self.normalise)
        best = np.argmin(violation, axis=1)
        rows = np.arange(n)
        self.var = a_samples.reset_index(drop=True).copy()
        for i, name in enumerate(self.qoi_names):
            self.var[name] = qoi[rows, best, i]
        for j, name in enumerate(self.b_names):
            self.var[f"b:{name}"] = b[rows, best, j]
        self.var["b:violation"] = violation[rows, best]

    def __getattr__(self, name):
        # QoI methods: the values are already written by _compute_commons
        if name in self.__dict__.get("qoi_names", ()):
            return lambda: None
        raise AttributeError(name)
