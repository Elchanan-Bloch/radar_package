import numpy as np


def _project_unit(y):
    mag = np.abs(y)
    return np.where(mag > 1e-15, y / np.where(mag > 1e-15, mag, 1.0), 1.0 + 0j)


def step_init_wanted_chirp(x, param, state, n_iters, rng, params):
    """
    Evaluate all J wanted chirps directly on the unimodular torus, test phase-aligned
    superpositions of the top chirps, and return the best feasible initialization.
    """
    Sm = getattr(param, "S", None)
    if Sm is None or np.ndim(Sm) != 2 or Sm.shape[0] != param.N or Sm.shape[1] == 0:
        return x, state, 1, True

    N, J = Sm.shape
    A = param.A

    # 1. Project all J individual chirps onto the unit torus and evaluate exact objective
    cands = [_project_unit(np.asarray(Sm[:, j], dtype=np.complex128)) for j in range(J)]

    X_mat = np.column_stack(cands)
    AX = A @ X_mat
    objs = np.real(np.sum(np.conj(X_mat) * AX, axis=0)) / N
    order = np.argsort(objs)

    # 2. If J >= 2, generate phase-aligned blends of the top-2 and top-3 chirps
    blend_cands = []
    if J >= 2:
        s1 = np.asarray(Sm[:, order[0]], dtype=np.complex128)
        s2 = np.asarray(Sm[:, order[1]], dtype=np.complex128)
        s1 /= max(np.linalg.norm(s1), 1e-12)
        s2 /= max(np.linalg.norm(s2), 1e-12)

        for w in (0.5, 1.0):
            for k in range(8):
                phi = 2.0 * np.pi * k / 8.0
                blend_cands.append(_project_unit(s1 + w * np.exp(1j * phi) * s2))

    if J >= 3:
        s3 = np.asarray(Sm[:, order[2]], dtype=np.complex128)
        s3 /= max(np.linalg.norm(s3), 1e-12)
        for k in range(4):
            phi = 2.0 * np.pi * k / 4.0
            blend_cands.append(_project_unit(s1 + 0.7 * s2 + 0.5 * np.exp(1j * phi) * s3))

    best_x = x
    best_obj = float(param.objective(x))

    # Best individual chirp
    if float(objs[order[0]]) < best_obj:
        best_obj = float(objs[order[0]])
        best_x = np.ascontiguousarray(cands[order[0]], dtype=np.complex128)

    # Best blended chirp
    if blend_cands:
        B_mat = np.column_stack(blend_cands)
        AB = A @ B_mat
        b_objs = np.real(np.sum(np.conj(B_mat) * AB, axis=0)) / N
        b_best = int(np.argmin(b_objs))
        if float(b_objs[b_best]) < best_obj:
            best_obj = float(b_objs[b_best])
            best_x = np.ascontiguousarray(blend_cands[b_best], dtype=np.complex128)

    out_state = {"top_chirp_cands": [cands[i] for i in order[:min(4, J)]]}
    return best_x, out_state, 1, True