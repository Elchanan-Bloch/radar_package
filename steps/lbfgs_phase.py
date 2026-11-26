import numpy as np
from scipy.optimize import minimize
from .cd_numba import step_cd_numba


def _fg(A, theta):
    x = np.exp(1j * theta).astype(A.dtype, copy=False)
    g = A @ x
    z = np.conj(x) * g
    zr = np.real(z).astype(np.float64)
    return float(np.sum(zr)), 2.0 * np.imag(z).astype(np.float64)


def step_lbfgs_phase(x, param, state, n_iters, rng, params):
    """Run up to n_iters of L-BFGS-B on the phase vector theta."""
    N = param.N
    use32 = bool(params.get("precision32", False)) and N > 256
    dt = np.complex64 if use32 else np.complex128
    m = int(params.get("m", 20))

    if state is None:
        state = {
            "A": np.ascontiguousarray(param.A, dtype=dt),
            "theta": np.angle(x).astype(np.float64),
            "cd_state": None,
            "stalls": 0,
        }

    A = state["A"]
    theta = state["theta"]
    best = {"theta": theta.copy(), "F": np.inf, "evals": 0}

    def fun(th):
        F, grad = _fg(A, th)
        best["evals"] += 1
        if F < best["F"]:
            best["F"] = F
            best["theta"] = th.copy()
        return F, grad

    f_before, _ = _fg(A, theta)
    res = minimize(
        fun,
        theta,
        jac=True,
        method="L-BFGS-B",
        options={
            "maxiter": max(1, int(n_iters)),
            "maxcor": m,
            "ftol": 0.0,
            "gtol": 0.0,
            "maxfun": max(5, int(n_iters * 1.6)),
        },
    )

    state["theta"] = best["theta"]
    x_new = np.exp(1j * state["theta"]).astype(np.complex128)
    iters_done = max(1, int(getattr(res, "nit", 1)))

    # If L-BFGS stalled early on line search, run a few robust CD sweeps to escape
    if best["F"] >= f_before * (1.0 - 1e-11) and iters_done < n_iters:
        state["stalls"] += 1
        if state["stalls"] > 3:
            return x_new, state, iters_done, True
        x_cd, state["cd_state"], _, _ = step_cd_numba(x_new, param, state["cd_state"], 3, rng, {})
        state["theta"] = np.angle(x_cd).astype(np.float64)
        return x_cd, state, iters_done + 3, False

    state["stalls"] = 0
    return x_new, state, iters_done, False