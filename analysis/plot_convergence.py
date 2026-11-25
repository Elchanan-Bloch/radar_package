import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.loader import load_experiments, compute_reference_minima


def plot_instance_ax(ax, experiments, instance_name, max_time, f_ref, seed=42):
    multi_algo = len(experiments) > 1
    cmap = plt.get_cmap("tab10")

    for idx, exp in enumerate(experiments):
        df = exp["traces"]
        if df.empty:
            continue
        sub = df[(df["instance"] == instance_name) & (np.isclose(df["max_time"], max_time)) & (df["seed"] == seed)].copy()
        if sub.empty:
            continue

        # Enforce monotone best-so-far envelope for clean visual comparison
        sub["best_obj"] = sub["objective"].cummin()
        y_vals = np.maximum(sub["best_obj"].values - f_ref, 1e-7)
        t_vals = sub["time_sec"].values

        if multi_algo:
            color = cmap(idx % 10)
            ax.plot(t_vals, y_vals, label=exp["name"], color=color, linewidth=1.8)
            # Mark stage transitions with dots
            stage_changes = sub[sub["stage_idx"].diff().fillna(0) != 0]
            if not stage_changes.empty:
                sy = np.maximum(stage_changes["best_obj"].values - f_ref, 1e-7)
                ax.scatter(stage_changes["time_sec"].values, sy, color=color, s=28, zorder=5)
        else:
            # Single algorithm: color segments by active step name
            steps_seen = {}
            for i in range(len(sub) - 1):
                st_name = str(sub.iloc[i + 1]["step"])
                if st_name not in steps_seen:
                    steps_seen[st_name] = cmap(len(steps_seen) % 10)
                lbl = st_name if st_name not in ax.get_legend_handles_labels()[1] else None
                ax.plot(t_vals[i:i + 2], y_vals[i:i + 2], color=steps_seen[st_name], label=lbl, linewidth=2.0)

    ax.set_yscale("log")
    ax.set_title(f"{instance_name} (T={max_time:g}s, ref={f_ref + 1e-5:.5g})", fontsize=10)
    ax.set_xlabel("Time (s)", fontsize=9)
    ax.set_ylabel("f(t) - f_ref (log)", fontsize=9)
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, loc="upper right")


def main():
    ap = argparse.ArgumentParser(description="Plot objective convergence over time on log-gap scale.")
    ap.add_argument("exps", nargs="*", help="Experiment folder names or pipeline names (default: latest of each)")
    ap.add_argument("--instance", help="Specific instance e.g. B_1.npz (default: plot all in grid)")
    ap.add_argument("--time", type=float, default=5.0, help="Target max_time budget to plot (default: 5.0)")
    ap.add_argument("--seed", type=int, default=42, help="Seed to filter (default: 42)")
    ap.add_argument("--out", default="analysis/out", help="Output directory for figures")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    experiments = load_experiments(args.exps)
    if not experiments:
        print("No experiments found.")
        return

    ref_minima = compute_reference_minima(experiments)

    if args.instance:
        insts = [args.instance if args.instance.endswith(".npz") else f"{args.instance}.npz"]
        fig, ax = plt.subplots(figsize=(8, 5))
        plot_instance_ax(ax, experiments, insts[0], args.time, ref_minima.get(insts[0], 0.0), seed=args.seed)
        fig.tight_layout()
        out_path = os.path.join(args.out, f"conv_{insts[0].replace('.npz', '')}_t{int(args.time)}.png")
        fig.savefig(out_path, dpi=140)
        print(f"Saved figure to {out_path}")
        plt.show()
    else:
        # Collect all unique instances across loaded experiments
        inst_set = set()
        for exp in experiments:
            inst_set.update(exp["summary"]["instance"].unique())
        insts = sorted(inst_set)

        n_inst = len(insts)
        ncols = 3
        nrows = int(np.ceil(n_inst / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.8 * nrows))
        axes = np.atleast_1d(axes).flatten()

        for i, inst in enumerate(insts):
            plot_instance_ax(axes[i], experiments, inst, args.time, ref_minima.get(inst, 0.0), seed=args.seed)
        for j in range(n_inst, len(axes)):
            axes[j].axis("off")

        fig.suptitle(f"Convergence Comparison (Budget = {args.time:g}s)", fontsize=13, y=1.01)
        fig.tight_layout()
        out_path = os.path.join(args.out, f"conv_all_t{int(args.time)}.png")
        fig.savefig(out_path, dpi=140, bbox_inches="tight")
        print(f"Saved grid figure to {out_path}")
        plt.show()


if __name__ == "__main__":
    main()