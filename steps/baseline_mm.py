import numpy as np
from scipy.sparse.linalg import eigsh


def _project_unit(y):
    mag = np.abs(y)
    return np.where(mag > 1e-15, y / np.where(mag > 1e-15, mag, 1.0), 1.0 + 0j)


def step_baseline_mm(x, param, state, n_iters, rng, params):
    """Perform n_iters steps of the MM / Power Method baseline."""
    if state is None:
        A = np.ascontiguousarray(param.A, dtype=np.complex128)
        lam_max = float(eigsh(A, k=1, which="LA", return_eigenvectors=False, tol=1e-6)[0])
        lam_max = lam_max * (1.0 + 1e-6) + 1e-12
        state = {
            "A": A,
            "lam_max": lam_max,
        }

    A = state["A"]
    lam_max = state["lam_max"]
    x_cur = np.ascontiguousarray(x, dtype=np.complex128)

    for i in range(n_iters):
        x_next = _project_unit(lam_max * x_cur - (A @ x_cur))
        if np.max(np.abs(x_next - x_cur)) < 1e-12:
            return x_next, state, i + 1, True
        x_cur = x_next

    return x_cur, state, n_iters, False