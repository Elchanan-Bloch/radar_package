import glob
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.reference import update_reference_if_better


def sync_from_experiments(base_dir="experiments"):
    all_dirs = sorted(d for d in glob.glob(os.path.join(base_dir, "*")) if os.path.isdir(d))
    updates = 0

    for d in all_dirs:
        sum_path = os.path.join(d, "summary.csv")
        if not os.path.exists(sum_path):
            continue

        folder_name = os.path.basename(d)
        df = pd.read_csv(sum_path)
        sol_path = os.path.join(d, "solutions.npz")
        sol_npz = np.load(sol_path) if os.path.exists(sol_path) else None

        for _, row in df.iterrows():
            if row.get("status", "ok") != "ok":
                continue
            inst = str(row["instance"])
            obj = float(row["final_objective"])
            max_t = row.get("max_time", "")
            seed = row.get("seed", "")

            x_vec = None
            if sol_npz is not None:
                key = f"{inst}__t{max_t}__s{seed}"
                if key in sol_npz.files:
                    x_vec = sol_npz[key]
                elif inst in sol_npz.files:
                    x_vec = sol_npz[inst]

            improved, old_f = update_reference_if_better(
                instance_name=inst,
                objective_val=obj,
                x_vec=x_vec,
                source=f"{folder_name} (T={max_t}s, seed={seed})",
            )
            if improved:
                updates += 1
                print(f"[UPDATED] {inst}: {old_f:.6f} -> {obj:.6f} (from {folder_name})")

        if sol_npz is not None:
            sol_npz.close()

    print(f"\nSync complete. Total improvements applied: {updates}")


if __name__ == "__main__":
    sync_from_experiments()