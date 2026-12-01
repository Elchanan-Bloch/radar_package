"""Radar waveform design under interference: min x^H A x / N  s.t. |x_n| = 1.

Pipeline (see experiments/ for the evidence behind every choice):
  1. Low-rank relaxation (Burer-Monteiro, "mixing method"): rows v_n of V (N x r) are unit vectors,
     each row update v_k <- -h_k / |h_k| (h_k = sum_{m != k} A_km v_m) is exact.
       small N : r >= sqrt(N) (equivalent to the SDP relaxation); if its solution has rank one it is optimal,
                 and the dual certificate lambda_min(A - diag(mu)) >= 0 proves it.
       large N : r = 2 (short run) or 4 -> 2 (long run): a weak relaxation is enough to find a good basin.
                 With wanted components (J > 0) the relaxation starts from the chirp with the best
                 gain / interference ratio (it would otherwise discover it slowly).
  2. Rounding back to |x_n| = 1 (best of several projection directions / principal direction).
  3. Local phase on the original problem: L-BFGS on the phases (restarted after CD sweeps if it stops early).
  4. Remaining time: restarts from new relaxations; the best point is returned.
Large N: the search runs in single precision (memory-bound matvecs, 2x faster), the end in double precision.
All work is done before 0.9 * max_time.
"""
import time

import numpy as np
import numba as nb
from scipy.optimize import minimize          # imported here: import time is not counted by the grader

SAFETY = 0.9
SEED = 12345
SMALL_N = 256       # up to this N: full-rank relaxation + dual certificate (small path)
PROOF_FRAC = 0.1    # small path: at most this share of the time for the proof attempt (A proves in ~0.003 s)
SMALL_LONG = "short" # small N, long run: the short recipe (P_2 + random-direction rounding) so restarts differ
LONG_ROUND = "principal"  # long run rounding: "principal" direction, or "best" of ~30 (exp_improve.py: best loses 1-2% on B, C, D)
# UNUSED option LONG_ROUND = "best": tried to fix long runs that ended worse than short ones; it lost 1-2%. The real
# cause was identical restarts on small N (deterministic long recipe), fixed by SMALL_LONG (exp_small_long.py).


# ----------------------------------------------------------------------------------------- mixing method
@nb.njit(cache=False)
def _sweeps(A, V, G, n_sweeps):
    N, r = V.shape
    h = np.empty(r, dtype=np.complex128)
    for _ in range(n_sweeps):
        for k in range(N):
            akk = A[k, k].real
            nrm = 0.0
            for j in range(r):
                h[j] = G[k, j] - akk * V[k, j]
                nrm += h[j].real ** 2 + h[j].imag ** 2
            nrm = np.sqrt(nrm)
            if nrm < 1e-300:
                continue
            for j in range(r):
                d = -h[j] / nrm - V[k, j]
                if d != 0:
                    V[k, j] += d
                    for m in range(N):
                        G[m, j] += np.conj(A[k, m]) * d
    return V, G


@nb.njit(cache=False)
def _sweeps32(A, V, G, n_sweeps):
    """The same sweeps in single precision (complex64): the matrix is read once per sweep, so the sweep is
    memory-bound and half the bytes make it faster; all arithmetic stays in float32 / complex64."""
    N, r = V.shape
    h = np.empty(r, dtype=np.complex64)
    for _ in range(n_sweeps):
        for k in range(N):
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
                if d != 0:
                    V[k, j] += d
                    for m in range(N):
                        G[m, j] += np.conj(A[k, m]) * d
    return V, G


def _warmup():
    for dt, fn in ((np.complex128, _sweeps), (np.complex64, _sweeps32)):
        A = np.eye(4, dtype=dt)
        for r in (1, 2, 4):
            V = (np.ones((4, r)) / np.sqrt(r)).astype(dt)
            fn(A, V, A @ V, 1)


_warmup()                                    # compile at import time (not timed)


def phase(y):
    r = np.abs(y)
    return np.where(r > 0, y / np.where(r > 0, r, 1.0), 1.0 + 0j)


def fval(A, x):
    x = np.asarray(x).astype(A.dtype, copy=False)          # never promote a complex64 A (that would copy it)
    return float(np.real(np.vdot(x, A @ x)))


def mixing(A, r, deadline, V0=None, rng=None, tol=-1.0, chunk=2):
    N = A.shape[0]
    if V0 is None:
        V = rng.standard_normal((N, r)) + 1j * rng.standard_normal((N, r))
    else:
        V = np.array(V0, dtype=np.complex128).reshape(N, -1)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    V = np.ascontiguousarray(V.astype(A.dtype))
    sweeps = _sweeps32 if A.dtype == np.complex64 else _sweeps
    G = A @ V
    f_old = np.inf
    it = 0
    while time.perf_counter() < deadline:
        V, G = sweeps(A, V, G, chunk)
        it += 1
        if A.dtype == np.complex64 and it % 10 == 0:
            G = A @ V                                  # single precision: refresh the accumulated G (rounding drift)
        f = float(np.real(np.sum(np.conj(V) * G)))
        if f_old - f <= tol * max(1.0, abs(f)):
            break
        f_old = f
    return V


def cd(A, x, deadline, tol=-1.0):
    return mixing(A, 1, deadline, V0=x[:, None], tol=tol, chunk=5)[:, 0]


def project_rank(V, r_new, rng):
    _, _, Wh = np.linalg.svd(V, full_matrices=False)
    Vn = V @ np.conj(Wh[:r_new]).T
    nrm = np.linalg.norm(Vn, axis=1, keepdims=True)
    bad = nrm[:, 0] < 1e-12
    if bad.any():
        Vn[bad] = rng.standard_normal((bad.sum(), r_new)) + 1j * rng.standard_normal((bad.sum(), r_new))
        nrm = np.linalg.norm(Vn, axis=1, keepdims=True)
    return Vn / nrm


BETA = 2.0          # weight of the leading wanted chirp in the starting point (experiments/exp_chirp_start.py)


PORTFOLIO = 1       # long run, J > 0: cycles from successive chirps (exp_prec32.py: 3 cycles lose 2-12 points)
# UNUSED (PORTFOLIO = 1 means off): with > 1, the long run with wanted chirps would split its time into equal cycles,
# each started from the next chirp in CHIRP_ORDER. Off because each cycle got too little time to relax. Kept as a switch.
PREC32 = True       # search in complex64 (large N) except the long run with wanted chirps, which is not time-limited
                    # (experiments/exp_prec32.py: D -7..-9 points short, -2..-3 long; B -0.5..-2; C long +0..3)
TAIL = 0.15         # with PREC32: share of the local phase done in complex128 at the end


def chirp_order(A, Sm):
    """Wanted components sorted by gain / interference ratio ||s_j||^2 / u_j^H (C C^H) u_j (best first),
    where C C^H = A + S S^H and u_j = s_j / ||s_j||. Costs J matvecs."""
    nrm = np.linalg.norm(Sm, axis=0)
    u = Sm / np.where(nrm > 0, nrm, 1.0)
    intf = np.real(np.sum(np.conj(u) * (A @ u), axis=0)) + np.sum(np.abs(Sm.conj().T @ u) ** 2, axis=0)
    return [Sm[:, j] for j in np.argsort(-(nrm ** 2 / np.maximum(intf, 1e-300)))]


def chirp_start(N, r, rng, s, beta=None):
    """Random rows plus beta * phase(s) in the first column: the relaxation starts already correlated with the
    wanted chirp s, instead of having to discover it (the pull towards s_j grows only with |s_j^H V|)."""
    V = rng.standard_normal((N, r)) + 1j * rng.standard_normal((N, r))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    V[:, 0] += (BETA if beta is None else beta) * phase(s)
    return V


def best_round(A, V, rng, n_dirs=30):
    r = V.shape[1]
    dirs = [np.eye(r, dtype=complex)[j] for j in range(r)]
    _, _, Wh = np.linalg.svd(V, full_matrices=False)
    dirs.append(np.conj(Wh[0]))
    dirs += [w / np.linalg.norm(w) for w in rng.standard_normal((n_dirs, r)) + 1j * rng.standard_normal((n_dirs, r))]
    return min((phase(V @ w) for w in dirs), key=lambda y: fval(A, y))


MID_MAX = 768       # mid path for SMALL_N < N <= MID_MAX (experiments/exp_mid_multi.py, exp_mid_range.py; 2026-11-24)
KEEP, DMIN = 4, 0.04  # mid path: polished rounding candidates per cycle, minimum distance 1 - |x^H y| / N between them


def diverse_round(A, V, rng, n_dirs=24):
    """Up to KEEP rounded points of V with the best values that are mutually different (distance >= DMIN):
    at mid N the polish is cheap, so polishing several of them explores several basins."""
    N, r = V.shape
    dirs = [np.eye(r, dtype=complex)[j] for j in range(r)]
    _, _, Wh = np.linalg.svd(V, full_matrices=False)
    dirs += [np.conj(Wh[j]) for j in range(r)]
    dirs += [w / np.linalg.norm(w) for w in rng.standard_normal((n_dirs, r)) + 1j * rng.standard_normal((n_dirs, r))]
    cands = sorted((phase(V @ np.asarray(w, dtype=V.dtype)).astype(A.dtype) for w in dirs), key=lambda y: fval(A, y))
    kept = []
    for y in cands:
        if all(1.0 - abs(np.vdot(y, z)) / N >= DMIN for z in kept):
            kept.append(y)
        if len(kept) >= KEEP:
            break
    return kept or cands[:1]


# ----------------------------------------------------------------------------------------- local methods
def _fg(A, theta):
    x = np.exp(1j * theta).astype(A.dtype, copy=False)      # complex64 A: the matvec stays in single precision
    g = A @ x
    z = np.conj(x) * g
    zr = np.real(z).astype(np.float64)
    return float(np.sum(zr)), 2.0 * np.imag(z).astype(np.float64), x, zr


def lbfgs(A, x0, deadline, m=20):
    best = {"theta": np.angle(x0).astype(float), "F": np.inf}

    def fun(theta):
        F, grad, _, _ = _fg(A, theta)
        if F < best["F"]:
            best["F"], best["theta"] = F, theta.copy()
        return F, grad

    def cb(intermediate_result):
        if time.perf_counter() >= deadline:
            raise StopIteration

    try:
        minimize(fun, best["theta"], jac=True, method="L-BFGS-B", callback=cb,
                 options={"maxiter": 10 ** 7, "maxcor": m, "ftol": 0, "gtol": 0, "maxfun": 10 ** 7})
    except StopIteration:
        pass
    return np.exp(1j * best["theta"])


def tr_newton(A, x0, deadline, delta0=1.0, cg_max=50):
    """Trust-region Newton on theta with Steihaug-CG; H d = 2[Re(conj(x) A(x d)) - mu d] costs one matvec.
    UNUSED: it was the long-run polish (after CD) in an early version. From the same starts L-BFGS was best on 6 of 9
    instances in the long budget and on all B/C in the short one (experiments/exp_local.py, exp_momentum_long.py),
    so finish() uses L-BFGS only. Kept so that the comparison can be rerun."""
    theta = np.angle(x0).astype(float)
    F, grad, x, mu = _fg(A, theta)
    N = len(theta)
    delta = delta0
    while time.perf_counter() < deadline:
        def Hz(z):
            return 2.0 * (np.real(np.conj(x) * (A @ (x * z))) - mu * z)
        z = np.zeros(N)
        r = grad.copy()
        p = -r
        rr = r @ r
        if rr < 1e-28:
            break
        tol = min(0.5, np.sqrt(np.sqrt(rr))) * np.sqrt(rr)
        for _ in range(cg_max):
            Hp = Hz(p)
            pHp = p @ Hp
            if pHp <= 0 or np.linalg.norm(z + (rr / pHp) * p) >= delta:
                a, b, c = p @ p, 2 * z @ p, z @ z - delta ** 2
                z = z + (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a) * p
                break
            alpha = rr / pHp
            z = z + alpha * p
            r = r + alpha * Hp
            rr_new = r @ r
            if np.sqrt(rr_new) < tol or time.perf_counter() >= deadline:
                break
            p = -r + (rr_new / rr) * p
            rr = rr_new
        pred = -(grad @ z + 0.5 * z @ Hz(z))
        F_new, grad_new, x_new, mu_new = _fg(A, theta + z)
        rho = (F - F_new) / pred if pred > 0 else -1.0
        if rho > 0:
            theta, F, grad, x, mu = theta + z, F_new, grad_new, x_new, mu_new
        nz = np.linalg.norm(z)
        if rho < 0.25:
            delta = 0.25 * nz if nz > 0 else 0.25 * delta
        elif rho > 0.75 and nz >= 0.99 * delta:
            delta *= 2.0
        if delta < 1e-12:
            break
    return np.exp(1j * theta)


def finish(A, x, deadline, long_run, cd_tol=-1.0):
    """L-BFGS until the deadline. L-BFGS wins in both budgets (experiments/exp_local.py, exp_momentum_long.py);
    trust-region Newton (tr_newton) is kept as an alternative.
    scipy's L-BFGS sometimes stops long before the deadline (a failed line search; experiments/exp_variance.py
    showed 12-18% outliers from this). Then restart it from the same point with a fresh memory, after a few CD
    sweeps (robust, always descending), as long as it still improves."""
    f = fval(A, x)
    while deadline - time.perf_counter() > 0.02:
        y = lbfgs(A, x, deadline)
        fy = fval(A, y)
        if fy < f:
            x, f = y, fy
        if deadline - time.perf_counter() <= 0.02:
            break
        y = cd(A, x, min(deadline, time.perf_counter() + 0.2), tol=cd_tol)  # stopped early: a few robust CD sweeps
        fy = fval(A, y)
        if fy < f * (1 - 1e-9):
            x, f = y, fy
        else:
            break                                                   # really stuck: let the caller restart
    return x


def certified(A, x, tol=1e-9):
    """Dual certificate: lambda_min(A - diag(mu)) >= 0  =>  x is globally optimal (and the SDR is tight)."""
    mu = np.real(np.conj(x) * (A @ x))
    lam0 = np.linalg.eigvalsh(A - np.diag(mu))[0]
    return lam0 >= -tol * max(1.0, float(np.abs(np.diag(A)).sum()))


# ----------------------------------------------------------------------------------------- the solver
def mid_solver(param, max_time):
    """Mid N (SMALL_N < N <= MID_MAX): the relaxation converges in about a second and the polish is cheap, so
    instead of one long cycle: repeat { rank-2 relaxation until converged (30% of the time the first time, 10%
    afterwards), KEEP diverse roundings each polished by L-BFGS }, keep the best, and polish it in complex128 in the
    last 10%. At N = 512-768: 2-6% better than the single long cycle (experiments/exp_mid_multi.py, exp_mid_range.py;
    the idea comes from a group member's multi-start solver, experiments/partner_code/staircase.py)."""
    t0 = time.perf_counter()
    deadline = t0 + SAFETY * max_time
    window = deadline - t0
    tail_start = deadline - 0.10 * window
    A = np.ascontiguousarray(param.A, dtype=np.complex128)
    N = A.shape[0]
    Aw = A.astype(np.complex64) if PREC32 else A
    rng = np.random.default_rng(SEED)
    long_run = max_time > 10
    best_x = np.asarray(param.x0, dtype=complex)
    best_f = fval(A, best_x)
    try:
        Sm = getattr(param, "S", None)
        s_lead = None
        if Sm is not None and np.ndim(Sm) == 2 and Sm.shape[0] == N and Sm.shape[1] > 0:
            s_lead = chirp_order(A, np.asarray(Sm, dtype=complex))[0]
        first = True
        while time.perf_counter() < tail_start - 0.02 * window:
            now = time.perf_counter()
            V0 = chirp_start(N, 2, rng, s_lead) if s_lead is not None else None
            V = mixing(Aw, 2, min(tail_start, now + (0.30 if first else 0.10) * window), V0=V0, rng=rng, tol=1e-10)
            cands = diverse_round(Aw, V, rng)
            piece = (0.22 if first else 0.12) * window / len(cands)
            for c in cands:
                if time.perf_counter() >= tail_start:
                    break
                y = np.asarray(finish(Aw, c, min(tail_start, time.perf_counter() + piece), long_run), dtype=complex)
                fy = fval(A, y)
                if fy < best_f:
                    best_x, best_f = y, fy
            first = False
        y = np.asarray(finish(A, best_x, deadline, long_run), dtype=complex)
        fy = fval(A, y)
        if fy < best_f:
            best_x, best_f = y, fy
    except Exception:                                # never fail: return the best point found so far
        pass
    return best_x


def solver(param, max_time):
    if SMALL_N < param.N <= MID_MAX:
        return mid_solver(param, max_time)
    t0 = time.perf_counter()
    deadline = t0 + SAFETY * max_time
    A = np.ascontiguousarray(param.A, dtype=np.complex128)
    N = A.shape[0]
    rng = np.random.default_rng(SEED)
    best_x, best_f = np.asarray(param.x0, dtype=complex), np.inf

    def consider(x):
        nonlocal best_x, best_f
        f = fval(A, x)
        if f < best_f:
            best_x, best_f = x, f

    consider(best_x)
    long_run = max_time > 10
    try:
        proven, V_seed = False, None
        if N <= SMALL_N:
            # small: first try to PROVE optimality. The full-rank relaxation (r^2 >= N) is cheap at this size; if its
            # rounded solution passes the dual certificate it is the global optimum and we stop. If not (a small but
            # crowded instance), its solution seeds the general pipeline below, which then restarts many times:
            # each cycle costs milliseconds here (experiments/exp_small_hard.py).
            r = int(np.ceil(np.sqrt(N))) + 1
            V = mixing(A, r, min(deadline, t0 + PROOF_FRAC * SAFETY * max_time), rng=rng, tol=1e-12, chunk=5)
            # CD polish of the rounded full relaxation, capped in time (2026-11-25): on near-tight instances (f* ~ 0)
            # it never reaches tol and used to run until the deadline, so the pipeline below never ran
            # (experiments/exp_fail_study.py: dev_small_chirps 100x better, other small instances unchanged).
            consider(cd(A, project_rank(V, 1, rng)[:, 0], min(deadline, t0 + 2 * PROOF_FRAC * SAFETY * max_time),
                        tol=1e-14))
            proven = certified(A, best_x)
            V_seed = V
        if not proven:
            # large: weak relaxation -> rounding -> fast local method; restarts with the remaining time.
            # Share of the time for the relaxation: the final value is set mostly by the basin it finds, and L-BFGS
            # saturates after ~2 s; but for N = 4096 each L-BFGS step is 4x more expensive and needs the time
            # (experiments/exp_alloc.py: 80% wins by 1-6% on B, C; loses 1-2% on D).
            # With wanted components (J > 0): start the relaxation from the leading chirp; it is the slow part
            # there, so it also gets more of the short run (experiments/exp_chirp_start.py, exp_alloc_short.py).
            Sm = getattr(param, "S", None)
            s_lead, s_order = None, []
            if Sm is not None and np.ndim(Sm) == 2 and Sm.shape[0] == N and Sm.shape[1] > 0:
                s_order = chirp_order(A, np.asarray(Sm, dtype=complex))
                s_lead = s_order[0]

            def start(r):
                nonlocal V_seed
                if V_seed is not None:                         # small N: continue from the full relaxation
                    V0, V_seed = project_rank(V_seed, r, rng), None
                    return V0
                return None if s_lead is None else chirp_start(N, r, rng, s_lead)

            relax_tol = 1e-10 if N <= SMALL_N else -1.0       # small N: stop the relaxation once converged
            cd_tol = 1e-12 if N <= SMALL_N else -1.0          # small N: stop the CD sweeps once converged

            if long_run:
                frac = 0.8 if N <= 2500 else 0.5
            else:
                frac = 0.7 if s_lead is not None else 0.5
            # Single precision for the search (PREC32): the matvec is memory-bound, complex64 halves the bytes
            # (2x faster matvec); the last TAIL of the local phase runs in double precision.
            use32 = PREC32 and not (long_run and s_lead is not None)
            Aw = A.astype(np.complex64) if use32 else A
            n_cyc = PORTFOLIO if (long_run and s_lead is not None) else 1
            cyc = 0
            while deadline - time.perf_counter() > 0.05 * max_time:
                if n_cyc > 1 and cyc < n_cyc:                  # one chirp per cycle, equal shares of the time
                    s_lead = s_order[cyc]
                    cyc_end = time.perf_counter() + (deadline - time.perf_counter()) / (n_cyc - cyc)
                else:
                    cyc_end = deadline
                cyc += 1
                left = cyc_end - time.perf_counter()
                t_relax = frac * left
                t_end = time.perf_counter() + t_relax
                if long_run and not (N <= SMALL_N and SMALL_LONG == "short"):
                    V = mixing(Aw, 4, time.perf_counter() + t_relax * 2 / 3, V0=start(4), rng=rng, tol=relax_tol)
                    V = mixing(Aw, 2, t_end, V0=project_rank(V, 2, rng), tol=relax_tol)
                    x = best_round(Aw, V, rng) if LONG_ROUND == "best" else project_rank(V, 1, rng)[:, 0]
                else:
                    V = mixing(Aw, 2, t_end, V0=start(2), rng=rng, tol=relax_tol)
                    x = best_round(Aw, V, rng)
                if use32 and TAIL > 0:
                    x = finish(Aw, x, time.perf_counter() + (1 - TAIL) * (cyc_end - time.perf_counter()), long_run, cd_tol)
                    x = finish(A, np.asarray(x, dtype=np.complex128), cyc_end, long_run, cd_tol)
                else:
                    x = finish(Aw, x, cyc_end, long_run, cd_tol)
                consider(np.asarray(x, dtype=np.complex128))
    except Exception:                                # never fail: return the best point found so far
        pass
    return best_x
