import numpy as np


def _eval_obj(A, x, N):
    return float(np.real(np.vdot(x, A @ x))) / N


def step_baseline_gd(x, param, state, n_iters, rng, params):
    """Perform n_iters steps of phase Gradient Descent with Armijo backtracking."""
    if state is None:
        A = np.ascontiguousarray(param.A, dtype=np.complex128)
        N = param.N
        theta = np.angle(x).astype(np.float64)
        x_cur = np.exp(1j * theta)
        state = {
            "A": A,
            "N": N,
            "theta": theta,
            "f_curr": _eval_obj(A, x_cur, N),
            "alpha": float(N),
        }

    A = state["A"]
    N = state["N"]
    theta = state["theta"]
    f_curr = state["f_curr"]
    alpha = state["alpha"]
    x_cur = np.exp(1j * theta)

    beta = params.get("beta", 0.5)
    c1 = params.get("c1", 1e-4)

    for i in range(n_iters):
        Ax = A @ x_cur
        grad = (2.0 / N) * np.imag(np.conj(x_cur) * Ax)
        grad_norm_sq = float(np.dot(grad, grad))

        if grad_norm_sq < 1e-24:
            state["theta"] = theta
            state["f_curr"] = f_curr
            state["alpha"] = alpha
            return x_cur, state, i + 1, True

        alpha *= 1.5
        while alpha > 1e-15:
            theta_next = theta - alpha * grad
            x_next = np.exp(1j * theta_next)
            f_next = _eval_obj(A, x_next, N)
            if f_next <= f_curr - c1 * alpha * grad_norm_sq:
                break
            alpha *= beta

        if alpha <= 1e-15:
            state["theta"] = theta
            state["f_curr"] = f_curr
            state["alpha"] = alpha
            return x_cur, state, i + 1, True

        theta = theta_next
        x_cur = x_next
        f_curr = f_next

    state["theta"] = theta
    state["f_curr"] = f_curr
    state["alpha"] = alpha
    return x_cur, state, n_iters, False