#!/usr/bin/env python3
"""Plot specialization noise against per-kernel GPU time for rocPRIM JSON results."""

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


DEFAULT_INPUT_DIR = Path(__file__).resolve().parents[1] / "build/dev/all_mod2"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"directory containing benchmark JSON files (default: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="output image path (default: benchmark_noise_vs_gpu_time.png in the input directory)",
    )
    args = parser.parse_args()

    files = sorted(args.input_dir.glob("*.json"))
    if not files:
        parser.error(f"no JSON result files found in {args.input_dir}")

    output = args.output or args.input_dir / "benchmark_noise_vs_gpu_time.png"
    colors = plt.colormaps["turbo"].resampled(len(files))
    fig, axis = plt.subplots(figsize=(18, 13))
    specialization_count = 0
    all_elapsed = []
    all_noise = []

    for file_index, path in enumerate(files):
        with path.open(encoding="utf-8") as result_file:
            result = json.load(result_file)

        specializations = result.get("specializations")
        if not isinstance(specializations, list):
            raise ValueError(f"{path}: expected a 'specializations' list")

        elapsed = []
        noise = []
        for index, specialization in enumerate(specializations):
            try:
                gpu_secs = float(specialization["elapsed_secs"]["gpu"])
                iteration_count = float(specialization["iteration_count"])
                noise_percent = float(specialization["noise_percent"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"{path}: specialization {index} is missing valid GPU elapsed time, "
                    "iteration_count, or noise_percent"
                ) from error

            gpu_secs_per_kernel = gpu_secs / iteration_count
            if (
                not math.isfinite(gpu_secs)
                or not math.isfinite(iteration_count)
                or not math.isfinite(noise_percent)
                or gpu_secs <= 0
                or iteration_count <= 0
                or not math.isfinite(gpu_secs_per_kernel)
                or gpu_secs_per_kernel <= 0
                or noise_percent <= 0
            ):
                raise ValueError(
                    f"{path}: specialization {index} must have finite, positive "
                    "GPU elapsed time, iteration_count, and noise_percent for logarithmic axes"
                )
            elapsed.append(gpu_secs_per_kernel)
            noise.append(noise_percent)

        axis.scatter(
            elapsed,
            noise,
            s=9,
            alpha=0.55,
            color=colors(file_index),
            label=path.name,
            edgecolors="none",
        )
        all_elapsed.extend(elapsed)
        all_noise.extend(noise)
        specialization_count += len(specializations)

    log_elapsed = np.log10(all_elapsed)
    log_noise = np.log10(all_noise)
    slope, intercept = np.polyfit(log_elapsed, log_noise, 1)
    trend_elapsed = np.logspace(log_elapsed.min(), log_elapsed.max(), 200)
    trend_noise = 10 ** (intercept + slope * np.log10(trend_elapsed))
    axis.plot(
        trend_elapsed,
        trend_noise,
        color="black",
        linestyle="--",
        linewidth=2,
        label="Overall log-log trendline",
    )

    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("GPU time per kernel (seconds)")
    axis.set_ylabel("Noise (%)")
    axis.set_title(
        f"rocPRIM benchmark noise vs. GPU time per kernel "
        f"({specialization_count:,} specializations, {len(files)} result files)"
    )
    axis.add_patch(
        Rectangle(
            (1e-3, 0.1),
            width=99e-3,
            height=9.9,
            fill=False,
            edgecolor="red",
            linewidth=2,
            zorder=5,
        )
    )
    axis.grid(True, which="both", alpha=0.2)
    handles, labels = axis.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=4,
        fontsize=7,
        frameon=False,
    )
    fig.subplots_adjust(bottom=0.35)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    print(f"Plotted {specialization_count:,} specializations from {len(files)} files to {output}")


if __name__ == "__main__":
    main()
