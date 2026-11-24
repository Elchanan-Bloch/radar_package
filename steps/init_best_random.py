import numpy as np


def step_init_best_random(x, param, state, n_iters, rng, params):
    """Sample K random unit-modulus vectors and pick the one with lowest objective."""
    n_samples = int(params.get("n_samples", 64))
    A = np.ascontiguousarray(param.A, dtype=np.complex128)
    N = param.N

    phases = rng.uniform(-np.pi, np.pi, size=(N, n_samples))
    X = np.exp(1j * phases)

    AX = A @ X
    objs = np.real(np.sum(np.conj(X) * AX, axis=0))

    best_idx = int(np.argmin(objs))
    x_best = np.ascontiguousarray(X[:, best_idx], dtype=np.complex128)
    return x_best, state, 1, True