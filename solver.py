from engine.config_loader import load_experiment_config
from engine.executor import execute_pipeline

_CFG = load_experiment_config("config")


def solver(param, max_time):
    best_x, _, _, _ = execute_pipeline(
        param=param,
        max_time=max_time,
        pipeline_cfg=_CFG["pipeline"],
        seed=42,
        tracker=None,
    )
    return best_x