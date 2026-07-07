#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


PLOT_DIR = Path(__file__).resolve().parent
SOURCE_CSV = PLOT_DIR / "rekv_l40s_token_latency_mean_iqr_outlier_removed_and_mps_percentage_heatmap_source.csv"
OUTPUT_STEM = PLOT_DIR / "rekv_l40s_token_latency_relative_saving_grouped_bar_mps_variance"


def config_order(label: str) -> int:
    if label == "default":
        return -1
    return int(label.rstrip("%"))


def one_row(df: pd.DataFrame, mask: pd.Series, description: str) -> pd.Series:
    rows = df.loc[mask]
    if len(rows) != 1:
        raise ValueError(f"Expected one row for {description}, found {len(rows)}")
    return rows.iloc[0]


def saving_percent(baseline_ms: float, latency_ms: float) -> float:
    return (baseline_ms - latency_ms) / baseline_ms * 100.0


def main() -> None:
    df = pd.read_csv(SOURCE_CSV)
    df["output_tokens"] = df["output_tokens"].astype(int)

    line = df[df["panel"] == "line"].copy()
    heatmap = df[df["panel"] == "heatmap"].copy()

    tokens = sorted(line["output_tokens"].unique())
    baseline_ms = {}
    main_rows = []
    mini_rows = []

    for token in tokens:
        base = one_row(
            line,
            (line["output_tokens"] == token) & (line["series_or_percentage"] == "CPU ViT Baseline"),
            f"CPU baseline token={token}",
        )
        baseline = float(base["outlier_removed_mean_latency_ms"])
        baseline_ms[token] = baseline

        gpu = one_row(
            line,
            (line["output_tokens"] == token) & (line["series_or_percentage"] == "GPU ViT Process"),
            f"GPU ViT Process token={token}",
        )
        mps = one_row(
            line,
            (line["output_tokens"] == token) & (line["selected_best_for_outlier_removed_mean"] == "yes"),
            f"MPS best-per-length token={token}",
        )

        for series_name, row in (("GPU ViT Process", gpu), ("GPU MPS", mps)):
            latency = float(row["outlier_removed_mean_latency_ms"])
            main_rows.append(
                {
                    "row_type": "main_bar",
                    "output_tokens": token,
                    "series": series_name,
                    "mps_config": row["series_or_percentage"] if series_name == "GPU MPS" else "",
                    "baseline_latency_ms": baseline,
                    "latency_ms": latency,
                    "relative_latency_saving_percent": saving_percent(baseline, latency),
                    "additional_latency_vs_cpu_ms": latency - baseline,
                    "selected_mps_best": "yes" if series_name == "GPU MPS" else "",
                    "source_run_dir": row["run_dir"],
                }
            )

        configs = heatmap[heatmap["output_tokens"] == token].copy()
        configs["config_order"] = configs["series_or_percentage"].map(config_order)
        for _, row in configs.sort_values("config_order").iterrows():
            latency = float(row["outlier_removed_mean_latency_ms"])
            mini_rows.append(
                {
                    "row_type": "mps_config_mini_bar",
                    "output_tokens": token,
                    "series": "GPU MPS",
                    "mps_config": row["series_or_percentage"],
                    "baseline_latency_ms": baseline,
                    "latency_ms": latency,
                    "relative_latency_saving_percent": saving_percent(baseline, latency),
                    "additional_latency_vs_cpu_ms": latency - baseline,
                    "selected_mps_best": row["selected_best_for_outlier_removed_mean"],
                    "source_run_dir": row["run_dir"],
                }
            )

    main_df = pd.DataFrame(main_rows)
    mini_df = pd.DataFrame(mini_rows)
    pd.concat([main_df, mini_df], ignore_index=True).to_csv(
        OUTPUT_STEM.with_name(OUTPUT_STEM.name + "_source.csv"),
        index=False,
    )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 14,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
        }
    )

    fig, ax = plt.subplots(figsize=(10.4, 5.8))
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.22, top=0.84)
    fig.suptitle(
        "ReKV L40S Latency Saving vs CPU ViT Baseline",
        x=0.095,
        y=0.97,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    fig.text(
        0.095,
        0.925,
        "IQR outlier-removed mean; CPU ViT baseline = 0%, negative values mean added latency",
        ha="left",
        va="top",
        color="#4b5563",
        fontsize=9,
    )

    x = np.arange(len(tokens), dtype=float)
    group_width = 0.78
    bar_width = 0.31
    gpu_offset = -group_width / 4
    mps_offset = group_width / 4

    gpu_df = main_df[main_df["series"] == "GPU ViT Process"].set_index("output_tokens").loc[tokens]
    mps_df = main_df[main_df["series"] == "GPU MPS"].set_index("output_tokens").loc[tokens]

    gpu_vals = gpu_df["relative_latency_saving_percent"].to_numpy()
    mps_vals = mps_df["relative_latency_saving_percent"].to_numpy()

    gpu_bars = ax.bar(
        x + gpu_offset,
        gpu_vals,
        width=bar_width,
        color="#415a93",
        edgecolor="#1f2f57",
        linewidth=1.0,
        zorder=3,
        label="GPU ViT Process",
    )
    ax.bar(
        x + mps_offset,
        mps_vals,
        width=bar_width,
        color="#8bd3c7",
        alpha=0.34,
        edgecolor="#0b6f66",
        linewidth=1.4,
        zorder=2,
        label="GPU MPS best-per-length",
    )

    for idx, token in enumerate(tokens):
        rows = mini_df[mini_df["output_tokens"] == token].copy()
        rows["config_order"] = rows["mps_config"].map(config_order)
        rows = rows.sort_values("config_order")
        n = len(rows)
        span = bar_width * 0.9
        step = span / n
        mini_x = x[idx] + mps_offset + np.linspace(-span / 2 + step / 2, span / 2 - step / 2, n)
        colors = np.where(rows["selected_mps_best"].eq("yes"), "#006d5b", "#2a9d8f")
        alphas = np.where(rows["selected_mps_best"].eq("yes"), 0.92, 0.42)

        for xpos, value, color, alpha in zip(
            mini_x,
            rows["relative_latency_saving_percent"],
            colors,
            alphas,
        ):
            ax.bar(
                xpos,
                value,
                width=step * 0.68,
                color=color,
                alpha=float(alpha),
                edgecolor="#064a43",
                linewidth=0.25,
                zorder=4,
            )

    all_values = np.concatenate(
        [
            gpu_vals,
            mps_vals,
            mini_df["relative_latency_saving_percent"].to_numpy(),
        ]
    )
    y_min = float(np.floor(all_values.min() - 2.0))
    y_max = max(1.5, float(np.ceil(all_values.max() + 1.0)))

    ax.axhline(0, color="#202020", linewidth=1.0, zorder=1)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks(x)
    ax.set_xticklabels([str(token) for token in tokens])
    ax.set_xlabel("Output length (tokens)")
    ax.set_ylabel("Relative latency saving vs CPU ViT baseline (%)")
    ax.yaxis.grid(True, color="#d6d9df", linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    def add_labels(bar_x: np.ndarray, values: np.ndarray, diffs: np.ndarray) -> None:
        for xpos, value, diff in zip(bar_x, values, diffs):
            label = f"{diff:+.0f} ms"
            if value < 0:
                ypos = value - 0.45
                va = "top"
            else:
                ypos = value + 0.35
                va = "bottom"
            ax.text(
                xpos,
                ypos,
                label,
                ha="center",
                va=va,
                color="#111827",
                fontsize=8.5,
                fontweight="bold",
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.9},
                zorder=6,
            )

    add_labels(x + gpu_offset, gpu_vals, gpu_df["additional_latency_vs_cpu_ms"].to_numpy())
    add_labels(x + mps_offset, mps_vals, mps_df["additional_latency_vs_cpu_ms"].to_numpy())

    best_config_labels = [str(value).replace("MPS best-per-length ", "") for value in mps_df["mps_config"]]
    for xpos, label in zip(x + mps_offset, best_config_labels):
        ax.text(
            xpos,
            -0.55,
            label,
            ha="center",
            va="top",
            color="#064a43",
            fontsize=8,
            fontweight="bold",
            zorder=6,
        )

    legend_handles = [
        Patch(facecolor="#415a93", edgecolor="#1f2f57", label="GPU ViT Process"),
        Patch(facecolor="#8bd3c7", edgecolor="#0b6f66", alpha=0.5, label="GPU MPS best-per-length"),
        Patch(facecolor="#2a9d8f", edgecolor="#064a43", alpha=0.45, label="MPS configs: default, 5-100%"),
        Patch(facecolor="#006d5b", edgecolor="#064a43", alpha=0.92, label="Selected MPS config"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=4,
        columnspacing=1.1,
        handlelength=1.5,
        frameon=True,
        framealpha=0.95,
    )

    fig.savefig(OUTPUT_STEM.with_suffix(".png"), dpi=220)
    fig.savefig(OUTPUT_STEM.with_suffix(".pdf"))
    plt.close(fig)


if __name__ == "__main__":
    main()
