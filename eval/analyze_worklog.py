"""Real user study: manual vs assisted time and actions (from the app's worklog).

    curl -o eval/results/worklog.csv http://localhost:8000/api/worklog.csv
    python eval/analyze_worklog.py --csv eval/results/worklog.csv

Keeps only the LAST log entry per (image, annotator, mode) so that re-done images do not count twice.
Reports medians (robust to outliers), a Mann-Whitney U test, and saves a boxplot.
"""
import argparse

import matplotlib
import pandas as pd
from scipy.stats import mannwhitneyu

import common

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(common.RESULTS / "worklog.csv"))
    a = ap.parse_args()

    df = pd.read_csv(a.csv).sort_values("id").groupby(["image_id", "annotator", "mode"], as_index=False).last()
    df["seconds_per_annotation"] = df["seconds"] / df["n_annotations"].clip(lower=1)
    print(f"{len(df)} logged images, annotators: {sorted(df['annotator'].unique())}\n")
    g = df.groupby("mode").agg(n=("seconds", "size"), median_s=("seconds", "median"), mean_s=("seconds", "mean"),
                               median_actions=("n_actions", "median"), mean_annotations=("n_annotations", "mean"),
                               median_s_per_object=("seconds_per_annotation", "median"))
    print(g.round(2).to_string())

    if {"manual", "assisted"} <= set(df["mode"]):
        m, s = df[df["mode"] == "manual"], df[df["mode"] == "assisted"]
        for col in ("seconds", "n_actions"):
            u = mannwhitneyu(m[col], s[col], alternative="greater")
            print(f"\n{col}: median manual {m[col].median():.1f} vs assisted {s[col].median():.1f} "
                  f"-> {100 * (1 - s[col].median() / m[col].median()):.0f} % lower, Mann-Whitney p = {u.pvalue:.4f}")
        fig, ax = plt.subplots(1, 2, figsize=(8, 3.5))
        for axis, col, title in ((ax[0], "seconds", "Time per image (s)"), (ax[1], "n_actions", "Actions per image")):
            axis.boxplot([m[col], s[col]], tick_labels=["manual", "assisted"])
            axis.set_title(title)
        fig.tight_layout()
        fig.savefig(common.RESULTS / "worklog_boxplot.png", dpi=200)
        print("\nsaved", common.RESULTS / "worklog_boxplot.png")


if __name__ == "__main__":
    main()
