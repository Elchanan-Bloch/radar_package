import time
import numpy as np
from steps import STEP_REGISTRY
from .scheduler import AdaptiveScheduler
from .policy import compute_adaptive_plan


def _resolve_stages(pipeline_cfg, param, max_time):
    """Apply continuous adaptive policy if enabled, otherwise use static stage config."""
    stages = [dict(s) for s in pipeline_cfg["stages"]]
    if pipeline_cfg.get("policy") != "adaptive":
        return stages

    plan = compute_adaptive_plan(param, max_time)
    resolved = []
    for st in stages:
        role = st.get("role", st["step"])
        share = plan["shares"].get(role, st.get("time_share", 0.0))
        if share <= 0.0:
            continue

        params = dict(st.get("params", {}))
        if role == "bm_r4":
            params["rank"] = 4
            params["seed_weight"] = plan["seed_weight"]
        elif role == "bm_r2":
            params["rank"] = 2
            params["from_shared_V"] = plan["use_rank4"]
            if not plan["use_rank4"]:
                params["seed_weight"] = plan["seed_weight"]
        elif role == "cd_bridge":
            params["max_iters"] = plan["cd_max_iters"]
        elif role in ("lbfgs32", "lbfgs64"):
            params["quantum_sec"] = plan["lbfgs_quantum"]
            params["min_block_iters"] = plan["lbfgs_min_block"]

        st["time_share"] = share
        st["params"] = params
        resolved.append(st)

    return resolved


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

    stages = _resolve_stages(pipeline_cfg, param, max_time - safety_buffer)

    for stage_idx, stage in enumerate(stages):
        now = time.perf_counter()
        global_remaining = global_deadline - now
        if global_remaining <= 0.005:
            break

        step_name = stage["step"]
        step_fn = STEP_REGISTRY[step_name]
        step_params = dict(stage.get("params", {}))
        step_params.setdefault("max_time", max_time)
        if shared_ctx["V"] is not None:
            step_params["_shared_V"] = shared_ctx["V"]

        remaining_share_sum = sum(s.get("time_share", 1.0) for s in stages[stage_idx:])
        stage_budget = max(0.0, global_remaining) * (
                stage.get("time_share", 1.0) / max(remaining_share_sum, 1e-12)
        )

        quantum = float(step_params.get("quantum_sec", 0.03))
        min_block = int(step_params.get("min_block_iters", 1))
        max_stage_iters = step_params.get("max_iters", None)
        if max_stage_iters is not None:
            max_stage_iters = int(max_stage_iters)

        scheduler = AdaptiveScheduler(
            N=param.N,
            stage_budget_sec=stage_budget,
            target_quantum_sec=quantum,
            min_block_iters=min_block,
        )
        stage_start = time.perf_counter()
        stage_iters = 0
        state = None

        while True:
            if max_stage_iters is not None and stage_iters >= max_stage_iters:
                break

            now = time.perf_counter()
            stage_elapsed = now - stage_start
            global_remaining = (t_start + max_time) - now

            n_iters = scheduler.next_batch_size(stage_elapsed, global_remaining, safety_buffer=safety_buffer)
            if n_iters <= 0:
                break
            if max_stage_iters is not None:
                n_iters = min(n_iters, max_stage_iters - stage_iters)

            b_start = time.perf_counter()
            x, state, done_iters, converged = step_fn(x, param, state, n_iters, rng, step_params)
            b_elapsed = time.perf_counter() - b_start

            scheduler.update(done_iters, b_elapsed)
            stage_iters += done_iters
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

        if isinstance(state, dict) and state.get("certified_optimal", False):
            best_x = x.copy()
            best_obj = stage_end_obj
            break

    total_elapsed = time.perf_counter() - t_start
    return best_x, best_obj, total_elapsed, global_iter