import csv
import json
import os
import subprocess
from datetime import datetime
import numpy as np


def get_git_info():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
        status = subprocess.check_output(["git", "status", "--porcelain"], stderr=subprocess.DEVNULL).decode().strip()
        is_dirty = len(status) > 0
        diff = ""
        if is_dirty:
            diff = subprocess.check_output(["git", "diff", "HEAD"], stderr=subprocess.DEVNULL).decode(errors="replace")
        return {"commit": commit, "dirty": is_dirty, "diff": diff}
    except Exception:
        return {"commit": "no-git", "dirty": False, "diff": ""}


class RunTraceCollector:
    """In-memory trace collector for a single (instance, max_time, seed) run."""
    def __init__(self, instance_name, max_time, seed):
        self.instance_name = instance_name
        self.max_time = max_time
        self.seed = seed
        self.rows = []

    def record_trace(self, stage_idx, step_name, iter_num, elapsed_sec, objective):
        self.rows.append((
            self.instance_name,
            self.max_time,
            self.seed,
            stage_idx,
            step_name,
            iter_num,
            round(elapsed_sec, 6),
            objective,
        ))


class ExperimentStorage:
    def __init__(self, cfg, base_dir="experiments"):
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        exp_name = cfg["pipeline"].get("name", cfg["pipeline_name"])
        self.exp_folder = f"{ts}_{exp_name}"
        self.exp_dir = os.path.join(base_dir, self.exp_folder)
        os.makedirs(self.exp_dir, exist_ok=True)

        self.git_info = get_git_info()
        if self.git_info["dirty"] and self.git_info["diff"]:
            with open(os.path.join(self.exp_dir, "uncommitted.patch"), "w", encoding="utf-8") as fh:
                fh.write(self.git_info["diff"])

        meta = {
            "exp_folder": self.exp_folder,
            "timestamp": ts,
            "git_commit": self.git_info["commit"],
            "git_dirty": self.git_info["dirty"],
            "config": cfg,
        }
        with open(os.path.join(self.exp_dir, "meta.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)

        self.summary_rows = []
        self.trace_rows = []
        self.solutions = {}

    def add_run_result(self, instance_name, kind, N, max_time, seed, status, elapsed, init_obj, final_obj, total_iters, collector, x_final):
        self.summary_rows.append({
            "exp_folder": self.exp_folder,
            "instance": instance_name,
            "kind": kind,
            "N": N,
            "max_time": max_time,
            "seed": seed,
            "status": status,
            "elapsed_sec": round(elapsed, 4),
            "initial_objective": init_obj,
            "final_objective": final_obj,
            "total_iters": total_iters,
        })
        if collector is not None:
            for row in collector.rows:
                self.trace_rows.append((self.exp_folder,) + row)
        if x_final is not None:
            key = f"{instance_name.replace('.npz', '')}_t{int(max_time)}_s{seed}"
            self.solutions[key] = x_final

    def flush(self):
        # Save summary.csv
        if self.summary_rows:
            summary_path = os.path.join(self.exp_dir, "summary.csv")
            with open(summary_path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(self.summary_rows[0].keys()))
                writer.writeheader()
                writer.writerows(self.summary_rows)

        # Save traces.csv (can also be loaded directly by pandas.read_csv)
        if self.trace_rows:
            traces_path = os.path.join(self.exp_dir, "traces.csv")
            with open(traces_path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["exp_folder", "instance", "max_time", "seed", "stage_idx", "step", "iter", "time_sec", "objective"])
                writer.writerows(self.trace_rows)

        # Save solutions.npz
        if self.solutions:
            np.savez_compressed(os.path.join(self.exp_dir, "solutions.npz"), **self.solutions)