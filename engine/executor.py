import time
import numpy as np
from steps import STEP_REGISTRY
from .scheduler import AdaptiveScheduler


def _prepare_stage(stage, param, global_remaining):
    """Adapt stage parameters to instance properties and enforce pre-flight time guards."""
    step_name = stage["step"]
    params = dict(stage.get("params", {}))

    if step_name == "bm_relaxation":
        # Pre-flight time guard: skip BM relaxation if time is too tight for large N
        if param.N >= 2048 and global_remaining < 0.8:
            return None, True

        if params.get("rank") == "auto":
            if param.N <= 256 and (2 * param.K < param.N - 1):
                params["rank"] = "full"
                params.setdefault("seed_weight", 0.0)
            else:
                params["rank"] = 2

        # Only bias first column with x if wanted signals exist (J > 0)
        if "seed_weight" not in params:
            J = getattr(param, "J", 0)
            params["seed_weight"] = 2.0 if J > 0 else 0.0

    return params, False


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
    shared_ctx = {"V": None}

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
        step_params, skip_stage = _prepare_stage(stage, param, global_remaining)
        if skip_stage:
            continue

        if shared_ctx["V"] is not None:
            step_params["_shared_V"] = shared_ctx["V"]

        share = stage.get("time_share", 1.0) / total_share
        stage_budget = (max_time - safety_buffer) * share

        quantum = float(step_params.get("quantum_sec", 0.03))
        min_block = int(step_params.get("min_block_iters", 1))
        scheduler = AdaptiveScheduler(
            N=param.N,
            stage_budget_sec=stage_budget,
            target_quantum_sec=quantum,
            min_block_iters=min_block,
        )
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

        # Propagate rank-r matrix V if produced by this stage
        if isinstance(state, dict) and "V" in state:
            shared_ctx["V"] = state["V"]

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

        # Stop entire pipeline early if global optimality was mathematically certified
        if isinstance(state, dict) and state.get("certified_optimal", False):
            best_x = x.copy()
            best_obj = stage_end_obj
            break

    total_elapsed = time.perf_counter() - t_start
    return best_x, best_obj, total_elapsed, global_iter