import time
import numpy as np
from steps import STEP_REGISTRY
from .scheduler import AdaptiveScheduler


def execute_pipeline(param, max_time, pipeline_cfg, seed=42, tracker=None, log_interval_sec=0.025):
    t_start = time.perf_counter()
    safety_buffer = 0.06
    global_deadline = t_start + max_time - safety_buffer

    rng = np.random.default_rng(seed)
    x = np.ascontiguousarray(param.x0, dtype=np.complex128)
    best_x = x.copy()
    best_obj = float(param.objective(best_x))

    global_iter = 0
    last_log_time = -1e9

    if tracker is not None:
        tracker.record_trace(stage_idx=0, step_name="initial", iter_num=0, elapsed_sec=0.0, objective=best_obj)
        last_log_time = 0.0

    stages = pipeline_cfg["stages"]
    total_share = sum(s.get("time_share", 1.0) for s in stages)

    for stage_idx, stage in enumerate(stages):
        now = time.perf_counter()
        global_remaining = global_deadline - now
        if global_remaining <= 0.005:
            break

        step_name = stage["step"]
        step_fn = STEP_REGISTRY[step_name]
        step_params = stage.get("params", {})
        share = stage.get("time_share", 1.0) / total_share
        stage_budget = (max_time - safety_buffer) * share

        scheduler = AdaptiveScheduler(N=param.N, stage_budget_sec=stage_budget)
        stage_start = time.perf_counter()
        state = None

        while True:
            now = time.perf_counter()
            stage_elapsed = now - stage_start
            global_remaining = (t_start + max_time) - now

            n_iters = scheduler.next_batch_size(stage_elapsed, global_remaining, safety_buffer=safety_buffer)
            if n_iters <= 0:
                break

            b_start = time.perf_counter()
            x, state, done_iters, converged = step_fn(x, param, state, n_iters, rng, step_params)
            b_elapsed = time.perf_counter() - b_start

            scheduler.update(done_iters, b_elapsed)
            global_iter += done_iters

            elapsed_total = time.perf_counter() - t_start
            should_log = (tracker is not None) and ((elapsed_total - last_log_time) >= log_interval_sec or converged)

            if should_log or converged or stage_idx == len(stages) - 1:
                # Evaluate objective in wrapper only when logging or checking stage result
                if should_log or converged:
                    cur_obj = float(param.objective(x))
                    if cur_obj < best_obj:
                        best_obj = cur_obj
                        best_x = x.copy()
                    if should_log:
                        tracker.record_trace(
                            stage_idx=stage_idx,
                            step_name=step_name,
                            iter_num=global_iter,
                            elapsed_sec=elapsed_total,
                            objective=cur_obj,
                        )
                        last_log_time = elapsed_total

            if converged:
                break

        # Ensure best_x is updated at the end of every stage
        stage_end_obj = float(param.objective(x))
        if stage_end_obj < best_obj:
            best_obj = stage_end_obj
            best_x = x.copy()

        if tracker is not None:
            tracker.record_trace(
                stage_idx=stage_idx,
                step_name=step_name,
                iter_num=global_iter,
                elapsed_sec=time.perf_counter() - t_start,
                objective=best_obj,
            )
            last_log_time = time.perf_counter() - t_start

    total_elapsed = time.perf_counter() - t_start
    return best_x, best_obj, total_elapsed, global_iter