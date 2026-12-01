import numpy as np


def compute_adaptive_plan(param, max_time):
    """
    Generic, continuous resource allocation policy based on asymptotic O(N^2) sweep cost,
    dimensionless sweep budget S = T / (c * N^2), and wanted-signal count J.
    """
    N = max(1, int(param.N))
    J = int(getattr(param, "J", 0))

    # Empirical single-precision sweep duration: ~3.5 ns * N^2
    c_sweep = 3.5e-9
    sweep_sec = max(1e-6, c_sweep * (N ** 2))
    s_budget = max_time / sweep_sec  # Dimensionless sweep budget

    # Run BM relaxation whenever we can afford at least ~15 sweeps total
    run_bm = s_budget >= 15.0

    # Continuous share for BM relaxation: grows logarithmically with sweep budget and with J
    chirp_bonus = 0.08 * (J / (J + 4.0)) if J > 0 else 0.0
    frac_bm = float(np.clip(0.42 + 0.08 * np.log(max(s_budget / 80.0, 0.1)) + chirp_bonus, 0.38, 0.72))
    if not run_bm:
        frac_bm = 0.0

    # Use two-stage rank reduction (4 -> 2) when sweep budget is ample
    use_rank4 = run_bm and (s_budget >= 320.0)

    # Remaining budget goes to polish (CD bridge + L-BFGS)
    fixed_overhead = 0.03 if run_bm else 0.02
    rem_frac = max(0.10, 1.0 - fixed_overhead - frac_bm)

    frac_cd = min(0.10, 0.22 * rem_frac)
    cd_max_iters = int(np.clip(np.floor(0.035 * s_budget), 25, 150))

    frac_lbfgs_total = max(0.05, rem_frac - frac_cd)
    frac_lbfgs32 = 0.82 * frac_lbfgs_total
    frac_lbfgs64 = 0.18 * frac_lbfgs_total

    # Continuous L-BFGS block sizing (~3 continuous blocks across polish window)
    t_polish = max_time * frac_lbfgs_total
    lbfgs_iter_est = 1.8 * sweep_sec
    lbfgs_quantum = max(0.15, 0.30 * t_polish)
    lbfgs_min_block = int(np.clip(np.floor((0.25 * t_polish) / lbfgs_iter_est), 15, 45))

    return {
        "run_bm": run_bm,
        "use_rank4": use_rank4,
        "seed_weight": 2.0 if J > 0 else 0.0,
        "shares": {
            "init": 0.015,
            "bm_r4": 0.60 * frac_bm if use_rank4 else 0.0,
            "bm_r2": (0.40 * frac_bm if use_rank4 else frac_bm) if run_bm else 0.0,
            "round": 0.01 if run_bm else 0.0,
            "certify": 0.005,
            "cd_bridge": frac_cd,
            "lbfgs32": frac_lbfgs32,
            "lbfgs64": frac_lbfgs64,
        },
        "cd_max_iters": cd_max_iters,
        "lbfgs_quantum": lbfgs_quantum,
        "lbfgs_min_block": lbfgs_min_block,
    }