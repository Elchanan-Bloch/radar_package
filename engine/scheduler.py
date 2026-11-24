class AdaptiveScheduler:
    def __init__(self, N, stage_budget_sec, target_quantum_sec=0.03):
        self.N = N
        self.stage_budget_sec = stage_budget_sec
        self.target_quantum_sec = target_quantum_sec
        self.ema_iter_time = None
        self.total_iters = 0

    def initial_batch_size(self):
        # Conservative initial guess based on N to avoid overshooting time
        if self.N <= 128:
            return 25
        elif self.N <= 1024:
            return 5
        else:
            return 1

    def next_batch_size(self, stage_elapsed_sec, global_remaining_sec, safety_buffer=0.06):
        usable_global = global_remaining_sec - safety_buffer
        usable_stage = self.stage_budget_sec - stage_elapsed_sec
        remaining_budget = min(usable_global, usable_stage)

        if remaining_budget <= 0.002:
            return 0

        if self.ema_iter_time is None:
            return self.initial_batch_size()

        # Aim for target_quantum_sec per call, capped by remaining budget
        safe_budget = remaining_budget * 0.85
        max_affordable = int(safe_budget / max(self.ema_iter_time, 1e-7))
        if max_affordable < 1:
            return 0

        desired = max(1, int(self.target_quantum_sec / max(self.ema_iter_time, 1e-7)))
        return min(desired, max_affordable)

    def update(self, iters_done, batch_elapsed_sec):
        if iters_done <= 0:
            return
        self.total_iters += iters_done
        measured_per_iter = batch_elapsed_sec / iters_done
        if self.ema_iter_time is None:
            self.ema_iter_time = measured_per_iter
        else:
            # Exponential moving average to adapt smoothly to runtime speed
            self.ema_iter_time = 0.7 * self.ema_iter_time + 0.3 * measured_per_iter