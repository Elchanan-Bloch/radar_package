import json
import os


def load_experiment_config(config_dir="config"):
    def read_json(rel_path):
        with open(os.path.join(config_dir, rel_path), "r", encoding="utf-8") as fh:
            return json.load(fh)

    active = read_json("active.json")
    run_cfg = read_json("run.json")
    log_cfg = read_json("logging.json")
    hw_cfg = read_json("hardware.json")
    pipe_cfg = read_json(os.path.join("pipelines", f"{active['pipeline']}.json"))

    # Apply overrides from active.json
    overrides = active.get("overrides", {})
    for key, val in overrides.items():
        if key in run_cfg:
            run_cfg[key] = val
        elif key in log_cfg:
            log_cfg[key] = val
        elif key in hw_cfg:
            hw_cfg[key] = val

    return {
        "pipeline_name": active["pipeline"],
        "run": run_cfg,
        "logging": log_cfg,
        "hardware": hw_cfg,
        "pipeline": pipe_cfg,
    }