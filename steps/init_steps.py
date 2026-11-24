import numpy as np


def step_init_x0(x, param, state, n_iters, rng, params):
    """Start from the problem's default starting point x0."""
    return np.ascontiguousarray(param.x0, dtype=np.complex128), state, 1, True


def step_init_random(x, param, state, n_iters, rng, params):
    """Start from uniformly distributed random phases."""
    phases = rng.uniform(-np.pi, np.pi, size=param.N)
    x_new = np.exp(1j * phases).astype(np.complex128)
    return x_new, state, 1, True