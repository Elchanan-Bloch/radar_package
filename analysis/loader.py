import glob
import json
import os
import pandas as pd


def resolve_experiment_dirs(exp_args=None, base_dir="experiments"):
    """
    If exp_args is provided, resolve each item (either full path or folder name under base_dir).
    If exp_args is None/empty, automatically pick the latest run for each distinct pipeline name.
    """
    all_dirs = sorted([d for d in glob.glob(os.path.join(base_dir, "*")) if os.path.isdir(d)])
    if exp_args:
        resolved = []
        for item in exp_args:
            if os.path.isdir(item):
                resolved.append(item)
            else:
                candidate = os.path.join(base_dir, item)
                if os.path.isdir(candidate):
                    resolved.append(candidate)
                else:
                    # Match by suffix / pipeline name (pick latest matching)
                    matches = [d for d in all_dirs if item in os.path.basename(d)]
                    if matches:
                        resolved.append(matches[-1])
                    else:
                        raise FileNotFoundError(f"Experiment not found: {item}")
        return resolved

    # Auto-select the latest run per pipeline name
    latest_by_name = {}
    for d in all_dirs:
        meta_path = os.path.join(d, "meta.json")
        if not os.path.exists(meta_path):
            continue
        with open(meta_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        pipe_name = meta.get("config", {}).get("pipeline", {}).get("name") or meta.get("config", {}).get("pipeline_name", os.path.basename(d))
        latest_by_name[pipe_name] = d

    return list(latest_by_name.values())


def load_experiments(exp_args=None, base_dir="experiments"):
    """Load summary and trace DataFrames for a list of experiment directories."""
    dirs = resolve_experiment_dirs(exp_args, base_dir=base_dir)
    experiments = []

    for d in dirs:
        meta_path = os.path.join(d, "meta.json")
        sum_path = os.path.join(d, "summary.csv")
        trc_path = os.path.join(d, "traces.csv")

        if not os.path.exists(sum_path):
            continue

        with open(meta_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)

        pipe_name = meta.get("config", {}).get("pipeline", {}).get("name") or os.path.basename(d)
        label = f"{pipe_name} ({meta.get('git_commit', '')})"

        df_sum = pd.read_csv(sum_path)
        df_trc = pd.read_csv(trc_path) if os.path.exists(trc_path) else pd.DataFrame()

        experiments.append({
            "dir": d,
            "folder": os.path.basename(d),
            "name": pipe_name,
            "label": label,
            "meta": meta,
            "summary": df_sum,
            "traces": df_trc,
        })

    return experiments


def compute_reference_minima(
    experiments,
    base_dir="experiments",
    ref_json="experiments/reference_optima/reference_optima.json",
    eps=1e-5,
):
    """
    Use precomputed pseudo-global optima from data/reference_optima.json if available,
    falling back to the lowest objective recorded across all experiments.
    """
    min_by_inst = {}
    if os.path.exists(ref_json):
        with open(ref_json, "r", encoding="utf-8") as fh:
            ref_data = json.load(fh)
        for inst, info in ref_data.items():
            min_by_inst[inst] = float(info["best_objective"])

    all_dirs = [d for d in glob.glob(os.path.join(base_dir, "*")) if os.path.isdir(d)]
    for d in all_dirs:
        sum_path = os.path.join(d, "summary.csv")
        if os.path.exists(sum_path):
            df = pd.read_csv(sum_path)
            for inst, grp in df.groupby("instance"):
                val = float(grp["final_objective"].min())
                if inst not in min_by_inst or val < min_by_inst[inst]:
                    min_by_inst[inst] = val

    for exp in experiments:
        for inst, grp in exp["summary"].groupby("instance"):
            val = float(grp["final_objective"].min())
            if inst not in min_by_inst or val < min_by_inst[inst]:
                min_by_inst[inst] = val

    return {inst: val - eps for inst, val in min_by_inst.items()}