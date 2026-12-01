from .init_steps import step_init_x0, step_init_random
from .init_wanted_chirp import step_init_wanted_chirp
from .init_spectral import step_init_spectral
from .init_best_random import step_init_best_random
from .init_adaptive import step_init_adaptive
from .cd_numba import step_cd_numba
from .baseline_gd import step_baseline_gd
from .baseline_mm import step_baseline_mm
from .bm_relaxation import step_bm_relaxation
from .bm_round import step_bm_round
from .lbfgs_phase import step_lbfgs_phase
from .certify_optimal import step_certify_optimal
from .partner_solver import step_partner_solver

STEP_REGISTRY = {
    "init_x0": step_init_x0,
    "init_random": step_init_random,
    "init_wanted_chirp": step_init_wanted_chirp,
    "init_spectral": step_init_spectral,
    "init_best_random": step_init_best_random,
    "init_adaptive": step_init_adaptive,
    "cd_numba": step_cd_numba,
    "baseline_gd": step_baseline_gd,
    "baseline_mm": step_baseline_mm,
    "bm_relaxation": step_bm_relaxation,
    "bm_round": step_bm_round,
    "lbfgs_phase": step_lbfgs_phase,
    "certify_optimal": step_certify_optimal,
    "partner_solver": step_partner_solver,
}