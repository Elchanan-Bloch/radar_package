class AdaptiveScheduler:
    def __init__(self, N, stage_budget_sec, target_quantum_sec=0.03, min_block_iters=1):
        self.N = N
        self.stage_budget_sec = stage_budget_sec
        self.target_quantum_sec = target_quantum_sec
        self.min_block_iters = min_block_iters
        self.ema_iter_time = None
        self.total_iters = 0

    def initial_batch_size(self):
        # Always probe with a tiny batch first so we measure true per-iter cost before large blocks
        if self.N <= 128:
            return min(10, max(1, self.min_block_iters))
        return 1

    def next_batch_size(self, stage_elapsed_sec, global_remaining_sec, safety_buffer=0.05):
        iter_guard = 2.2 * self.ema_iter_time if self.ema_iter_time is not None else 0.0
        effective_buffer = max(safety_buffer, iter_guard)
        usable_global = global_remaining_sec - effective_buffer
        usable_stage = self.stage_budget_sec - stage_elapsed_sec
        remaining_budget = min(usable_global, usable_stage)

        if remaining_budget <= 0.002:
            return 0

        if self.ema_iter_time is None:
            return self.initial_batch_size()

        # Use 97% of remaining budget (effective_buffer is already subtracted above)
        safe_budget = remaining_budget * 0.97
        max_affordable = int(safe_budget / max(self.ema_iter_time, 1e-7))
        if max_affordable < 1:
            return 0

        desired = max(self.min_block_iters, int(self.target_quantum_sec / max(self.ema_iter_time, 1e-7)))
        # Taper smoothly at the end of the stage instead of stopping early
        return min(desired, max_affordable)

    def update(self, iters_done, batch_elapsed_sec):
        if iters_done <= 0:
            return
        self.total_iters += iters_done
        measured_per_iter = batch_elapsed_sec / iters_done
        if self.ema_iter_time is None:
            self.ema_iter_time = measured_per_iter
        else:
            self.ema_iter_time = 0.7 * self.ema_iter_time + 0.3 * measured_per_iter