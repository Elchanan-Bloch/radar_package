import numpy as np
from numba import njit


@njit(fastmath=True)
def _cd_numba_sweeps(A, diag_A, x, y, n_sweeps, rng_state):
    N = len(x)
    order = np.arange(N)

    for s in range(n_sweeps):
        max_change = 0.0

        # Fisher-Yates shuffle in-place
        for i in range(N - 1, 0, -1):
            rng_state = (rng_state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
            j = rng_state % (i + 1)
            order[i], order[j] = order[j], order[i]

        for idx in range(N):
            n = order[idx]
            x_old = x[n]
            b_n = y[n] - diag_A[n] * x_old
            mag = abs(b_n)

            if mag > 1e-15:
                x_new = -b_n / mag
            else:
                x_new = x_old

            diff = x_new - x_old
            if diff != 0j:
                x[n] = x_new
                row_n = A[n]
                for k in range(N):
                    y[k] += diff * np.conj(row_n[k])

                change = abs(diff)
                if change > max_change:
                    max_change = change

        if max_change < 1e-10:
            return rng_state, s + 1, True

    return rng_state, n_sweeps, False


# Warm-up compilation at import time (not counted in solver runtime)
_dA = np.eye(2, dtype=np.complex128)
_dd = np.ones(2, dtype=np.complex128)
_dx = np.ones(2, dtype=np.complex128)
_dy = np.ones(2, dtype=np.complex128)
_cd_numba_sweeps(_dA, _dd, _dx, _dy, 1, 42)


def step_cd_numba(x, param, state, n_iters, rng, params):
    """Perform n_iters full sweeps of Coordinate Descent using Numba."""
    if state is None:
        A = np.ascontiguousarray(param.A, dtype=np.complex128)
        state = {
            "A": A,
            "diag_A": np.diag(A).copy(),
            "y": A @ x,
            "rng_state": int(rng.integers(1, 2**62)),
            "batches_run": 0,
        }

    x = np.ascontiguousarray(x, dtype=np.complex128).copy()
    rng_state, done_iters, converged = _cd_numba_sweeps(
        state["A"], state["diag_A"], x, state["y"], n_iters, state["rng_state"]
    )
    state["rng_state"] = rng_state
    state["batches_run"] += 1

    # Refresh y periodically to prevent floating-point drift
    if state["batches_run"] % 10 == 0:
        state["y"] = state["A"] @ x

    return x, state, done_iters, converged