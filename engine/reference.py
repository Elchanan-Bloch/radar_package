import json
import os
import numpy as np


def load_references(json_path="data/reference_optima.json", npz_path="data/reference_optima.npz"):
    meta = {}
    vecs = {}
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
    if os.path.exists(npz_path):
        with np.load(npz_path) as data:
            vecs = {k: data[k] for k in data.files}
    return meta, vecs


def save_references(meta, vecs, json_path="data/reference_optima.json", npz_path="data/reference_optima.npz"):
    os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    np.savez(npz_path, **vecs)


def update_reference_if_better(
    instance_name,
    objective_val,
    x_vec=None,
    source="",
    certified=None,
    search_time_sec=None,
    json_path="data/reference_optima.json",
    npz_path="data/reference_optima.npz",
):
    """Update reference_optima.json (and .npz if x_vec is provided) strictly if objective_val improves."""
    meta, vecs = load_references(json_path, npz_path)
    prev = meta.get(instance_name, {})
    prev_f = prev.get("best_objective", np.inf)

    if objective_val < prev_f - 1e-12:
        entry = {
            "best_objective": float(objective_val),
            "certified_optimal": bool(certified) if certified is not None else bool(prev.get("certified_optimal", False)),
            "source": source or prev.get("source", "unknown"),
        }
        if search_time_sec is not None:
            entry["search_time_sec"] = round(float(search_time_sec), 2)
        elif "search_time_sec" in prev:
            entry["search_time_sec"] = prev["search_time_sec"]

        meta[instance_name] = entry
        if x_vec is not None:
            vecs[instance_name] = np.asarray(x_vec, dtype=np.complex128)
        save_references(meta, vecs, json_path, npz_path)
        return True, prev_f

    return False, prev_f