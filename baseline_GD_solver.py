import time
import numpy as np
from problem import objective


def solver(param, max_time):
    start = time.perf_counter()
    x = param.x0.copy()               # the starting point (works fine now!)
    theta = np.angle(x)               # extract initial phases
    A = param.A
    N = param.N

    f_curr = objective(x, param)

    # Start with step size proportional to N because gradient scales as 1/N
    alpha = float(N)
    beta = 0.5
    c = 1e-4

    # Run iterations until time limit (leaving a 0.05s safety buffer)
    while (time.perf_counter() - start) < (max_time - 0.05):
        # Compute gradient of f(exp(i * theta)) with respect to theta
        Ax = A @ x
        grad = (2.0 / N) * np.imag(np.conj(x) * Ax)
        grad_norm_sq = float(np.dot(grad, grad))

        if grad_norm_sq < 1e-24:
            break

        # Try increasing step size slightly from previous iteration
        alpha *= 1.5

        # Backtracking line search (Armijo condition)
        while alpha > 1e-15:
            if (time.perf_counter() - start) >= (max_time - 0.05):
                return x

            theta_next = theta - alpha * grad
            x_next = np.exp(1j * theta_next)
            f_next = objective(x_next, param)

            if f_next <= f_curr - c * alpha * grad_norm_sq:
                break
            alpha *= beta

        if alpha <= 1e-15:
            break

        theta = theta_next
        x = x_next
        f_curr = f_next

    return x