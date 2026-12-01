import numpy as np


def _project_unit(y):
    mag = np.abs(y)
    return np.where(mag > 1e-15, y / np.where(mag > 1e-15, mag, 1.0), 1.0 + 0j)


def step_init_wanted_chirp(x, param, state, n_iters, rng, params):
    """Initialize from the phase of the wanted chirp with best gain-to-interference ratio."""
    S = getattr(param, "S", None)
    J = getattr(param, "J", 0)
    if S is None or J == 0 or np.ndim(S) != 2 or S.shape[1] == 0:
        return np.ascontiguousarray(x, dtype=np.complex128), state, 1, True

    A = np.ascontiguousarray(param.A, dtype=np.complex128)
    S_mat = np.ascontiguousarray(S, dtype=np.complex128)

    norms = np.linalg.norm(S_mat, axis=0)
    u = S_mat / np.where(norms > 1e-15, norms, 1.0)

    # Interference energy in direction u_j: u_j^H (C C^H) u_j = u_j^H A u_j + ||S^H u_j||^2
    quad_A = np.real(np.sum(np.conj(u) * (A @ u), axis=0))
    wanted_overlap = np.sum(np.abs(S_mat.conj().T @ u) ** 2, axis=0)
    interference = np.maximum(quad_A + wanted_overlap, 1e-30)

    scores = (norms ** 2) / interference
    best_idx = int(np.argmax(scores))
    x_best = _project_unit(S_mat[:, best_idx])

    # Optional phase noise jitter
    noise_std = float(params.get("noise_std", 0.0))
    if noise_std > 0.0:
        jitter = np.exp(1j * rng.normal(0.0, noise_std, size=param.N))
        x_best = _project_unit(x_best * jitter)

    return np.ascontiguousarray(x_best, dtype=np.complex128), state, 1, True