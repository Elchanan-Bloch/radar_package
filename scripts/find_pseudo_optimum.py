import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
import glob
import json
import sys
import time
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import problem
from steps.bm_relaxation import step_bm_relaxation, _project_unit
from steps.cd_numba import step_cd_numba
from steps.lbfgs_phase import step_lbfgs_phase
from steps.certify_optimal import step_certify_optimal


def diverse_round_candidates(V, A, rng, n_dirs=500, keep=3, dmin=0.05):
    """Sample n_dirs projection directions and return up to `keep` mutually distinct unit vectors."""
    N, r = V.shape
    dirs = [np.eye(r, dtype=np.complex128)[j] for j in range(r)]
    _, _, Wh = np.linalg.svd(V, full_matrices=False)
    dirs.extend(np.conj(Wh[j]) for j in range(r))

    rand_w = rng.standard_normal((n_dirs, r)) + 1j * rng.standard_normal((n_dirs, r))
    rand_w /= np.linalg.norm(rand_w, axis=1, keepdims=True)
    dirs.extend(rand_w)

    W = np.column_stack(dirs)
    cands = _project_unit(V @ W)
    objs = np.real(np.sum(np.conj(cands) * (A @ cands), axis=0))
    order = np.argsort(objs)

    kept = []
    for idx in order:
        y = np.ascontiguousarray(cands[:, idx], dtype=np.complex128)
        if all(1.0 - abs(np.vdot(y, z)) / N >= dmin for z in kept):
            kept.append(y)
        if len(kept) >= keep:
            break
    return kept


def polish_deep(x_init, param, rng):
    """Deep double-precision polish: 20 CD sweeps followed by L-BFGS-B until convergence."""
    x, _, _, _ = step_cd_numba(x_init, param, None, 20, rng, {})
    st_lbfgs = None
    for _ in range(15):
        x, st_lbfgs, _, conv = step_lbfgs_phase(x, param, st_lbfgs, 60, rng, {"precision32": False, "m": 30})
        if conv:
            break
    return x, float(param.objective(x))


def basin_hopping(x_best, f_best, param, rng, n_hops=5):
    """Explore immediate neighboring basins by perturbing phases and re-polishing."""
    N = param.N
    for hop in range(n_hops):
        frac = 0.08 + 0.04 * hop
        n_pert = max(1, int(frac * N))
        idx = rng.choice(N, size=n_pert, replace=False)
        theta = np.angle(x_best).copy()
        theta[idx] += rng.normal(0.0, 0.75, size=n_pert)
        x_try = np.exp(1j * theta)
        x_pol, f_pol = polish_deep(x_try, param, rng)
        if f_pol < f_best:
            x_best, f_best = x_pol, f_pol
    return x_best, f_best


def solve_instance_reference(npz_path, base_starts=20):
    t0 = time.perf_counter()
    param = problem.load_instance(npz_path)
    N, K = param.N, param.K
    A128 = np.ascontiguousarray(param.A, dtype=np.complex128)
    rng = np.random.default_rng(2026)

    best_x = np.ascontiguousarray(param.x0, dtype=np.complex128)
    best_f = float(param.objective(best_x))
    certified = False

    # 1. Exact regime check (e.g. Type A)
    if N <= 384 and (2 * K < N - 1):
        _, st_bm, _, _ = step_bm_relaxation(best_x, param, None, 150, rng, {"rank": "full", "precision32": False})
        cands = diverse_round_candidates(st_bm["V"], A128, rng, n_dirs=200, keep=1)
        x_cand, f_cand = polish_deep(cands[0], param, rng)
        _, st_cert, _, _ = step_certify_optimal(x_cand, param, None, 1, rng, {"max_n": 384})
        if f_cand < best_f:
            best_x, best_f = x_cand, f_cand
        if st_cert and st_cert.get("certified_optimal", False):
            certified = True
            return best_x, best_f, certified, time.perf_counter() - t0

    # 2. Build start seeds (iterate systematically over all J wanted chirps if J > 0)
    starts = []
    Sm = getattr(param, "S", None)
    if Sm is not None and np.ndim(Sm) == 2 and Sm.shape[0] == N and Sm.shape[1] > 0:
        for j in range(Sm.shape[1]):
            s_vec = _project_unit(np.asarray(Sm[:, j], dtype=np.complex128))
            starts.append((s_vec, 2.0))
            starts.append((s_vec, 1.5))
    else:
        for _ in range(base_starts):
            starts.append((best_x, 0.0))

    # 3. Homotopy BM (6 -> 4 -> 2) + Diverse Rounding + Deep Double-Precision Polish
    for idx, (seed_x, weight) in enumerate(starts):
        _, st6, _, _ = step_bm_relaxation(seed_x, param, None, 45, rng, {"rank": 6, "precision32": True, "seed_weight": weight})
        _, st4, _, _ = step_bm_relaxation(seed_x, param, None, 45, rng, {"rank": 4, "precision32": True, "from_shared_V": True, "_shared_V": st6["V"]})
        _, st2, _, _ = step_bm_relaxation(seed_x, param, None, 60, rng, {"rank": 2, "precision32": True, "from_shared_V": True, "_shared_V": st4["V"]})

        cands = diverse_round_candidates(st2["V"], A128, rng, n_dirs=500, keep=3, dmin=0.05)
        for cand in cands:
            x_pol, f_pol = polish_deep(cand, param, rng)
            if f_pol < best_f:
                best_x, best_f = x_pol, f_pol

        print(f"  [{os.path.basename(npz_path)}] start {idx + 1}/{len(starts)} -> best_f = {best_f:.6f}")

    # 4. Basin hopping around the best pulse found
    best_x, best_f = basin_hopping(best_x, best_f, param, rng, n_hops=5)
    elapsed = time.perf_counter() - t0
    return best_x, best_f, certified, elapsed


def main():
    default_input_dir = os.path.join(ROOT_DIR, "public")
    default_out_dir = os.path.join(ROOT_DIR, "experiments", "reference_optima")

    ap = argparse.ArgumentParser(description="Compute pseudo-global reference optima for benchmark instances.")
    ap.add_argument("instances", nargs="*", help="Instance paths or names (default: all public/*.npz)")
    ap.add_argument("--input-dir", default=default_input_dir, help="Directory containing input .npz instances")
    ap.add_argument("--starts", type=int, default=20, help="Number of random starts when J=0 (default: 20)")
    ap.add_argument("--out-dir", default=default_out_dir, help="Output directory under experiments/")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    out_json = os.path.join(args.out_dir, "reference_optima.json")
    out_npz = os.path.join(args.out_dir, "reference_optima.npz")

    if args.instances:
        paths = [
            p if os.path.exists(p) else os.path.join(args.input_dir, p if p.endswith(".npz") else f"{p}.npz")
            for p in args.instances
        ]
    else:
        paths = sorted(glob.glob(os.path.join(args.input_dir, "*.npz")))

    if not paths:
        print(f"No .npz instances found in {args.input_dir}")
        return

    ref_meta = {}
    ref_vecs = {}
    if os.path.exists(out_json):
        with open(out_json, "r", encoding="utf-8") as fh:
            ref_meta = json.load(fh)
    if os.path.exists(out_npz):
        with np.load(out_npz) as old_npz:
            ref_vecs = {k: old_npz[k] for k in old_npz.files}

    for p in paths:
        name = os.path.basename(p)
        print(f"Searching pseudo-global optimum for {name}...")
        x_opt, f_opt, cert, dt = solve_instance_reference(p, base_starts=args.starts)

        prev_f = ref_meta.get(name, {}).get("best_objective", np.inf)
        if f_opt <= prev_f:
            ref_meta[name] = {
                "best_objective": float(f_opt),
                "certified_optimal": bool(cert),
                "search_time_sec": round(dt, 2),
            }
            ref_vecs[name] = x_opt

        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(ref_meta, fh, indent=2)
        np.savez(out_npz, **ref_vecs)
        print(f"Saved {name} -> {out_json}: best_f = {ref_meta[name]['best_objective']:.6f} (certified={cert}, {dt:.1f}s)\n")


if __name__ == "__main__":
    main()