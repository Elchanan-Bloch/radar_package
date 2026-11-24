import numpy as np
from scipy.sparse.linalg import eigsh


def _project_unit(y):
    mag = np.abs(y)
    return np.where(mag > 1e-15, y / np.where(mag > 1e-15, mag, 1.0), 1.0 + 0j)


def step_init_spectral(x, param, state, n_iters, rng, params):
    """Initialize from the unit-modulus projection of A's smallest eigenvector."""
    A = np.ascontiguousarray(param.A, dtype=np.complex128)
    tol = float(params.get("tol", 1e-4))
    maxiter = int(params.get("maxiter", 300))

    try:
        _, vecs = eigsh(A, k=1, which="SA", tol=tol, maxiter=maxiter)
        x_new = _project_unit(vecs[:, 0])
    except Exception:
        x_new = np.ascontiguousarray(x, dtype=np.complex128)

    return np.ascontiguousarray(x_new, dtype=np.complex128), state, 1, True