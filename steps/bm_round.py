import numpy as np


def _project_unit(y):
    mag = np.abs(y)
    return np.where(mag > 1e-15, y / np.where(mag > 1e-15, mag, 1.0), 1.0 + 0j)


def step_bm_round(x, param, state, n_iters, rng, params):
    """Round rank-r matrix V (from _shared_V) back to a unimodular vector x."""
    V_raw = params.get("_shared_V")
    if V_raw is None:
        return np.ascontiguousarray(x, dtype=np.complex128), state, 1, True

    V = np.asarray(V_raw, dtype=np.complex128)
    A = np.ascontiguousarray(param.A, dtype=np.complex128)
    r = V.shape[1]
    mode = params.get("mode", "best")  # "best" or "principal"

    _, _, Wh = np.linalg.svd(V, full_matrices=False)
    if mode == "principal":
        x_best = _project_unit(V @ np.conj(Wh[0]))
        return np.ascontiguousarray(x_best, dtype=np.complex128), state, 1, True

    n_dirs = int(params.get("n_dirs", 30))
    dirs = [np.eye(r, dtype=np.complex128)[j] for j in range(r)]
    dirs.append(np.conj(Wh[0]))

    rand_w = rng.standard_normal((n_dirs, r)) + 1j * rng.standard_normal((n_dirs, r))
    rand_w /= np.linalg.norm(rand_w, axis=1, keepdims=True)
    dirs.extend(rand_w)

    W = np.column_stack(dirs)
    candidates = _project_unit(V @ W)
    objs = np.real(np.sum(np.conj(candidates) * (A @ candidates), axis=0))

    best_idx = int(np.argmin(objs))
    x_best = np.ascontiguousarray(candidates[:, best_idx], dtype=np.complex128)
    return x_best, state, 1, True