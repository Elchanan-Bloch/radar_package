import time
import numpy as np
from steps.partner_solver_raw import solver as _partner_raw_solver


def step_partner_solver(x, param, state, n_iters, rng, params):
    """Exact wrapper around the partners' standalone solver.py."""
    max_time = float(params.get("max_time", 5.0))
    x_opt = _partner_raw_solver(param, max_time)
    x_opt = np.ascontiguousarray(x_opt, dtype=np.complex128)
    return x_opt, state, 1, True