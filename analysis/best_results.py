import argparse
import glob
import os
import pandas as pd


def print_best_per_instance(base_dir="experiments", max_time=None):
    all_dirs = sorted(d for d in glob.glob(os.path.join(base_dir, "*")) if os.path.isdir(d))
    dfs = []

    for d in all_dirs:
        sum_path = os.path.join(d, "summary.csv")
        if os.path.exists(sum_path):
            df = pd.read_csv(sum_path)
            if "exp_folder" not in df.columns:
                df["exp_folder"] = os.path.basename(d)
            dfs.append(df)

    if not dfs:
        print(f"No summary.csv files found under '{base_dir}'.")
        return

    full_df = pd.concat(dfs, ignore_index=True)

    if max_time is not None:
        full_df = full_df[full_df["max_time"].sub(max_time).abs() < 1e-6]
        if full_df.empty:
            print(f"No runs found with max_time={max_time}.")
            return

    # Keep only valid runs that did not exceed max_time (or fall back to all if none)
    ok_df = full_df[full_df["status"] == "ok"]
    if not ok_df.empty:
        full_df = ok_df

    best_idx = full_df.groupby("instance")["final_objective"].idxmin()
    best_df = full_df.loc[best_idx].sort_values(["kind", "instance"])

    cols = ["instance", "kind", "N", "final_objective", "max_time", "elapsed_sec", "total_iters", "exp_folder"]
    cols = [c for c in cols if c in best_df.columns]

    title = f"Best objective ever per instance (max_time={max_time}s)" if max_time else "Best objective ever per instance (all time limits)"
    print(f"\n=== {title} ===")
    print(best_df[cols].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Print the best recorded result per instance across all experiments.")
    ap.add_argument("--base-dir", default="experiments", help="Base experiments directory")
    ap.add_argument("--time", type=float, default=None, help="Optional filter for max_time (e.g. 5.0 or 20.0)")
    args = ap.parse_args()

    print_best_per_instance(base_dir=args.base_dir, max_time=args.time)