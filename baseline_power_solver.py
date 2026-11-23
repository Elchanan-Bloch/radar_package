import time
import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh
from problem import project


def solver(param, max_time):
    start = time.perf_counter()
    x = param.x0.copy()  # the starting point
    A = param.A
    N = param.N

    # Find the largest eigenvalue of A
    if N <= 256:
        lam = eigh(A, eigvals_only=True, subset_by_index=[N - 1, N - 1])[0]
    else:
        lam = eigsh(A, k=1, which='LA', return_eigenvectors=False)[0]

    # Small safety margin to ensure (lam * I - A) is positive semidefinite
    lam = float(np.real(lam)) * 1.001

    # Run iterations until time limit (leaving a 0.05s safety buffer)
    while (time.perf_counter() - start) < (max_time - 0.05):
        y = lam * x - (A @ x)
        x_next = project(y, param)

        # Stop early if converged
        if np.max(np.abs(x_next - x)) < 1e-10:
            x = x_next
            break

        x = x_next

    return x