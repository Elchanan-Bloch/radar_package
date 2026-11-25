import numpy as np


def step_certify_optimal(x, param, state, n_iters, rng, params):
    """Verify global optimality via dual certificate lambda_min(A - diag(mu)) >= 0."""
    max_n = int(params.get("max_n", 256))
    x_cur = np.ascontiguousarray(x, dtype=np.complex128)
    if param.N > max_n:
        return x_cur, state, 1, True

    A = np.ascontiguousarray(param.A, dtype=np.complex128)
    mu = np.real(np.conj(x_cur) * (A @ x_cur))
    lam_min = float(np.linalg.eigvalsh(A - np.diag(mu))[0])

    tol = float(params.get("tol", 1e-9)) * max(1.0, float(np.abs(np.diag(A)).sum()))
    is_optimal = lam_min >= -tol
    if state is None:
        state = {}
    state["certified_optimal"] = is_optimal
    state["lam_min"] = lam_min
    return x_cur, state, 1, True