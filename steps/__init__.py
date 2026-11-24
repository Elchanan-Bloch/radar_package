from .init_steps import step_init_x0, step_init_random
from .init_wanted_chirp import step_init_wanted_chirp
from .init_spectral import step_init_spectral
from .init_best_random import step_init_best_random
from .cd_numba import step_cd_numba
from .baseline_gd import step_baseline_gd
from .baseline_mm import step_baseline_mm

STEP_REGISTRY = {
    "init_x0": step_init_x0,
    "init_random": step_init_random,
    "init_wanted_chirp": step_init_wanted_chirp,
    "init_spectral": step_init_spectral,
    "init_best_random": step_init_best_random,
    "cd_numba": step_cd_numba,
    "baseline_gd": step_baseline_gd,
    "baseline_mm": step_baseline_mm,
}