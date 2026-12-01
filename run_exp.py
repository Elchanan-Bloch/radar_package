import os

# Enforce single-threaded BLAS before importing numpy
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import glob
import problem
from engine.config_loader import load_experiment_config
from engine.executor import execute_pipeline
from engine.reference import update_reference_if_better
from engine.tracker import ExperimentStorage, RunTraceCollector


def resolve_instances(inst_cfg, public_dir="generated"):
    all_files = sorted(glob.glob(os.path.join(public_dir, "*.npz")))
    if inst_cfg == "all":
        return all_files
    return [os.path.join(public_dir, name) for name in inst_cfg]


def main():
    cfg = load_experiment_config("config")
    run_cfg = cfg["run"]
    log_cfg = cfg["logging"]

    files = resolve_instances(run_cfg["instances"])
    storage = ExperimentStorage(cfg)
    print(f"Experiment directory: {storage.exp_dir}")
    print(f"Git commit: {storage.git_info['commit']} (dirty={storage.git_info['dirty']})\n")

    header = f"{'instance':10s} {'max_t':>6s} {'seed':>5s} {'status':>6s} {'time':>7s} {'iters':>7s} {'objective':>16s}"
    print(header)
    print("-" * len(header))

    # Load each instance ONCE across all time limits and seeds
    for path in files:
        name = os.path.basename(path)
        param = problem.load(path)
        init_obj = float(param.objective(param.x0))

        for max_t in run_cfg["time_limits"]:
            for seed in run_cfg["seeds"]:
                collector = RunTraceCollector(name, max_t, seed) if log_cfg["track_progress"] else None
                best_x, best_obj, elapsed, total_iters = execute_pipeline(
                    param=param,
                    max_time=max_t,
                    pipeline_cfg=cfg["pipeline"],
                    seed=seed,
                    tracker=collector,
                    log_interval_sec=log_cfg["log_interval_sec"],
                )

                x_proj = problem.project(best_x, param)
                final_obj = float(problem.objective(x_proj, param))
                status = "ok" if elapsed <= max_t else "late"

                print(f"{name:10s} {max_t:6.1f} {seed:5d} {status:>6s} {elapsed:7.3f} {total_iters:7d} {final_obj:16.10g}")

                if status == "ok":
                    improved, prev_f = update_reference_if_better(
                        instance_name=name,
                        objective_val=final_obj,
                        x_vec=x_proj,
                        source=f"{storage.exp_folder} (T={max_t}s, seed={seed})",
                    )
                    if improved:
                        print(f"  ★ New reference optimum for {name}: {final_obj:.6f} (prev: {prev_f:.6f})")

                storage.add_run_result(
                    instance_name=name,
                    kind=param.kind,
                    N=param.N,
                    max_time=max_t,
                    seed=seed,
                    status=status,
                    elapsed=elapsed,
                    init_obj=init_obj,
                    final_obj=final_obj,
                    total_iters=total_iters,
                    collector=collector,
                    x_final=x_proj if log_cfg["save_solutions"] else None,
                )

    storage.flush()
    print(f"\nSaved results to {storage.exp_dir}")


if __name__ == "__main__":
    main()