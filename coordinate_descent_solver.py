import time
import numpy as np
from numba import njit


@njit(fastmath=True)
def _cd_numba_core(A, diag_A, x, y, max_sweeps, rng_state):
    N = len(x)
    order = np.arange(N)

    for _ in range(max_sweeps):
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
                # A is Hermitian: column A[:, n] == conj(row A[n, :])
                # Row access is contiguous in memory (much faster)
                row_n = A[n]
                for k in range(N):
                    y[k] += diff * np.conj(row_n[k])

                change = abs(diff)
                if change > max_change:
                    max_change = change

        if max_change < 1e-10:
            return rng_state, True

    return rng_state, False


# Warm-up compilation at import time (not counted in solver runtime)
_dummy_A = np.eye(2, dtype=np.complex128)
_dummy_d = np.ones(2, dtype=np.complex128)
_dummy_x = np.ones(2, dtype=np.complex128)
_dummy_y = np.ones(2, dtype=np.complex128)
_cd_numba_core(_dummy_A, _dummy_d, _dummy_x, _dummy_y, 1, 42)


def solver(param, max_time):
    start = time.perf_counter()
    x = np.ascontiguousarray(param.x0, dtype=np.complex128)
    A = np.ascontiguousarray(param.A, dtype=np.complex128)
    N = param.N

    y = A @ x
    diag_A = np.diag(A).copy()
    rng_state = 42

    # Run in small batches of sweeps so we can check time accurately
    sweeps_per_batch = 1 if N >= 2048 else 20

    while (time.perf_counter() - start) < (max_time - 0.08):
        rng_state, converged = _cd_numba_core(A, diag_A, x, y, sweeps_per_batch, rng_state)
        if converged:
            break

        # Refresh y periodically to prevent floating-point drift
        y = A @ x

    return x