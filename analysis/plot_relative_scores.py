import argparse
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.loader import load_experiments


def compute_relative_improvement(f_algo, f_base):
    """Percentage improvement over baseline (positive = better / lower objective)."""
    denom = max(abs(f_base), 1e-12)
    return ((f_base - f_algo) / denom) * 100.0


def main():
    ap = argparse.ArgumentParser(description="Plot relative performance scores against a reference baseline.")
    ap.add_argument("exps", nargs="*", help="Experiments to compare (default: latest of each)")
    ap.add_argument("--baseline", default="baseline_gd", help="Pipeline name to use as 0% reference (default: baseline_gd)")
    ap.add_argument("--time", type=float, default=5.0, help="Target max_time budget (default: 5.0)")
    ap.add_argument("--out", default="analysis/out", help="Output directory")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    experiments = load_experiments(args.exps)

    # Locate baseline run
    base_exp = next((e for e in experiments if e["name"] == args.baseline), None)
    if base_exp is None:
        base_list = load_experiments([args.baseline])
        base_exp = base_list[0] if base_list else None
    if base_exp is None:
        print(f"Baseline '{args.baseline}' not found in experiments.")
        return

    df_base = base_exp["summary"]
    df_base = df_base[np.isclose(df_base["max_time"], args.time)].groupby("instance")["final_objective"].mean()

    records = []
    for exp in experiments:
        if exp["name"] == args.baseline:
            continue
        df = exp["summary"]
        sub = df[np.isclose(df["max_time"], args.time)]
        if sub.empty:
            continue
        for (inst, kind), grp in sub.groupby(["instance", "kind"]):
            if inst not in df_base:
                continue
            f_algo = float(grp["final_objective"].mean())
            f_b = float(df_base[inst])
            imp = compute_relative_improvement(f_algo, f_b)
            records.append({
                "algorithm": exp["name"],
                "instance": inst.replace(".npz", ""),
                "kind": kind,
                "improvement_pct": imp,
            })

    if not records:
        print("No matching runs found to compare against baseline.")
        return

    res_df = pd.DataFrame(records)
    algos = res_df["algorithm"].unique()
    insts = sorted(res_df["instance"].unique())

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8.5))

    # --- Panel 1: Per-instance grouped bar chart
    x = np.arange(len(insts))
    width = 0.8 / max(1, len(algos))
    for i, algo in enumerate(algos):
        sub = res_df[res_df["algorithm"] == algo].set_index("instance")
        vals = [sub.loc[inst, "improvement_pct"] if inst in sub.index else 0.0 for inst in insts]
        ax1.bar(x + (i - len(algos) / 2 + 0.5) * width, vals, width=width, label=algo)

    ax1.axhline(0, color="black", linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(insts, rotation=25)
    ax1.set_ylabel(f"Improvement vs {args.baseline} (%)")
    ax1.set_title(f"Per-Instance Relative Improvement (Budget = {args.time:g}s, higher is better)")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax1.legend()

    # --- Panel 2: Aggregated by Type (A, B, C, D) + Overall Mean
    kinds = sorted(res_df["kind"].unique()) + ["OVERALL"]
    xk = np.arange(len(kinds))
    for i, algo in enumerate(algos):
        sub = res_df[res_df["algorithm"] == algo]
        vals = []
        for k in kinds:
            if k == "OVERALL":
                vals.append(float(sub["improvement_pct"].mean()))
            else:
                k_sub = sub[sub["kind"] == k]
                vals.append(float(k_sub["improvement_pct"].mean()) if not k_sub.empty else 0.0)
        bars = ax2.bar(xk + (i - len(algos) / 2 + 0.5) * width, vals, width=width, label=algo)
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, v + (0.8 if v >= 0 else -2.2),
                     f"{v:.1f}%", ha="center", va="bottom", fontsize=8)

    ax2.axhline(0, color="black", linewidth=1.0)
    ax2.set_xticks(xk)
    ax2.set_xticklabels(kinds)
    ax2.set_ylabel(f"Mean Improvement vs {args.baseline} (%)")
    ax2.set_title(f"Summary by Instance Type & Overall (Budget = {args.time:g}s)")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax2.legend()

    fig.tight_layout()
    out_path = os.path.join(args.out, f"relative_scores_t{int(args.time)}.png")
    fig.savefig(out_path, dpi=140)
    print(f"Saved relative scores figure to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()