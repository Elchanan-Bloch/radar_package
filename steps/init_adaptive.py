from .init_wanted_chirp import step_init_wanted_chirp
from .init_best_random import step_init_best_random


def step_init_adaptive(x, param, state, n_iters, rng, params):
    """Choose wanted-chirp init if J > 0, otherwise best-of-K random init."""
    S = getattr(param, "S", None)
    J = getattr(param, "J", 0)
    if S is not None and J > 0 and getattr(S, "ndim", 0) == 2 and S.shape[1] > 0:
        return step_init_wanted_chirp(x, param, state, n_iters, rng, params)
    return step_init_best_random(x, param, state, n_iters, rng, params)