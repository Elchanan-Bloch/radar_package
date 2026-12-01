import numpy as np
from numba import njit


@njit(cache=False)
def _bm_sweeps128(A, V, G, n_sweeps, rng_state):
    N, r = V.shape
    h = np.empty(r, dtype=np.complex128)
    order = np.arange(N)

    for s in range(n_sweeps):
        max_diff = 0.0

        # Fisher-Yates shuffle in-place
        for i in range(N - 1, 0, -1):
            rng_state = (rng_state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
            j = rng_state % (i + 1)
            order[i], order[j] = order[j], order[i]

        for idx in range(N):
            k = order[idx]
            akk = A[k, k].real
            nrm = 0.0
            for j in range(r):
                h[j] = G[k, j] - akk * V[k, j]
                nrm += h[j].real * h[j].real + h[j].imag * h[j].imag
            nrm = np.sqrt(nrm)
            if nrm < 1e-300:
                continue
            inv = 1.0 / nrm
            for j in range(r):
                d = -h[j] * inv - V[k, j]
                if d != 0j:
                    V[k, j] += d
                    row_k = A[k]
                    for m in range(N):
                        G[m, j] += np.conj(row_k[m]) * d
                    ad = abs(d)
                    if ad > max_diff:
                        max_diff = ad
        if max_diff < 1e-11:
            return rng_state, s + 1, True
    return rng_state, n_sweeps, False


@njit(cache=False)
def _bm_sweeps64(A, V, G, n_sweeps, rng_state):
    N, r = V.shape
    h = np.empty(r, dtype=np.complex64)
    order = np.arange(N)

    for s in range(n_sweeps):
        max_diff = np.float32(0.0)

        # Fisher-Yates shuffle in-place
        for i in range(N - 1, 0, -1):
            rng_state = (rng_state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
            j = rng_state % (i + 1)
            order[i], order[j] = order[j], order[i]

        for idx in range(N):
            k = order[idx]
            akk = np.float32(A[k, k].real)
            nrm = np.float32(0.0)
            for j in range(r):
                h[j] = G[k, j] - akk * V[k, j]
                nrm += h[j].real * h[j].real + h[j].imag * h[j].imag
            nrm = np.float32(np.sqrt(nrm))
            if nrm < np.float32(1e-30):
                continue
            inv = np.float32(1.0) / nrm
            for j in range(r):
                d = -h[j] * inv - V[k, j]
                if d != 0j:
                    V[k, j] += d
                    row_k = A[k]
                    for m in range(N):
                        G[m, j] += np.conj(row_k[m]) * d
                    ad = np.float32(abs(d))
                    if ad > max_diff:
                        max_diff = ad
        if max_diff < np.float32(1e-6):
            return rng_state, s + 1, True
    return rng_state, n_sweeps, False


def _warmup():
    for dt, fn in ((np.complex128, _bm_sweeps128), (np.complex64, _bm_sweeps64)):
        A = np.eye(4, dtype=dt)
        for r in (1, 2, 4):
            V = (np.ones((4, r)) / np.sqrt(r)).astype(dt)
            fn(A, V, A @ V, 1, 42)


_warmup()


def _project_unit(y):
    mag = np.abs(y)
    return np.where(mag > 1e-15, y / np.where(mag > 1e-15, mag, 1.0), 1.0 + 0j)


def _project_rank_v(V, r_new, rng):
    _, _, Wh = np.linalg.svd(V, full_matrices=False)
    Vn = V @ np.conj(Wh[:r_new]).T
    nrm = np.linalg.norm(Vn, axis=1, keepdims=True)
    bad = nrm[:, 0] < 1e-12
    if bad.any():
        Vn[bad] = rng.standard_normal((bad.sum(), r_new)) + 1j * rng.standard_normal((bad.sum(), r_new))
        nrm = np.linalg.norm(Vn, axis=1, keepdims=True)
    return Vn / nrm


def step_bm_relaxation(x, param, state, n_iters, rng, params):
    """Run n_iters shuffled sweeps of rank-r Burer-Monteiro relaxation."""
    N = param.N
    rank_cfg = params.get("rank", 2)
    r = (int(np.ceil(np.sqrt(N))) + 1) if rank_cfg == "full" else int(rank_cfg)
    use32 = bool(params.get("precision32", False)) and N > 256
    dt = np.complex64 if use32 else np.complex128
    sweeps_fn = _bm_sweeps64 if use32 else _bm_sweeps128

    if state is None:
        A = np.ascontiguousarray(param.A, dtype=dt)
        shared_V = params.get("_shared_V")

        if shared_V is not None and params.get("from_shared_V", False):
            V = _project_rank_v(np.asarray(shared_V, dtype=np.complex128), r, rng)
        else:
            V = rng.standard_normal((N, r)) + 1j * rng.standard_normal((N, r))
            V /= np.linalg.norm(V, axis=1, keepdims=True)
            seed_weight = float(params.get("seed_weight", 2.0))
            if seed_weight > 0.0:
                V[:, 0] += seed_weight * _project_unit(x)
                V /= np.linalg.norm(V, axis=1, keepdims=True)

        V = np.ascontiguousarray(V.astype(dt))
        G0 = A @ V
        init_relax = float(np.real(np.sum(np.conj(V) * G0))) / N
        state = {
            "A": A,
            "V": V,
            "G": G0,
            "rng_state": int(rng.integers(1, 2**62)),
            "batches": 0,
            "use32": use32,
            "relax_hist": [init_relax],
        }

    rng_state, done, converged = sweeps_fn(state["A"], state["V"], state["G"], n_iters, state["rng_state"])
    state["rng_state"] = rng_state
    state["batches"] += 1
    if state["use32"] and state["batches"] % 10 == 0:
        state["G"] = state["A"] @ state["V"]

    # Track relaxation objective f_relax(V) = Re(<V, AV>) / N and stop early if saturated
    relax_obj = float(np.real(np.sum(np.conj(state["V"]) * state["G"]))) / N
    state["relax_obj"] = relax_obj
    hist = state["relax_hist"]
    hist.append(relax_obj)

    win = int(params.get("stop_window", 3))
    rel_tol = float(params.get("rel_tol", 1e-3))
    if not converged and len(hist) > win:
        total_drop = hist[0] - hist[-1]
        recent_drop = hist[-1 - win] - hist[-1]
        if total_drop > 1e-12 and (recent_drop / total_drop) < rel_tol:
            converged = True

    x_cand = _project_unit(np.asarray(state["V"][:, 0], dtype=np.complex128))
    return x_cand, state, done, converged