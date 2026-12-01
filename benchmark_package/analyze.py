#!/usr/bin/env python3
"""Summarize pWord2Vec benchmark results and create a Markdown report/plots."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No benchmark rows found in {path}")
    return rows


def fmt(value: float) -> str:
    return f"{value:.3f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze pWord2Vec benchmark CSV results.")
    parser.add_argument("--input", default="benchmark_results/results.csv", help="Raw results CSV")
    parser.add_argument("--output-dir", help="Output directory (defaults to the input CSV directory)")
    args = parser.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else input_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_rows(input_path)
    times: dict[int, list[float]] = defaultdict(list)
    throughputs: dict[int, list[float]] = defaultdict(list)
    repeats: dict[int, set[str]] = defaultdict(set)
    for row in rows:
        thread_count = int(row["threads"])
        times[thread_count].append(float(row["elapsed_seconds"]))
        throughputs[thread_count].append(float(row["estimated_tokens_per_second"]))
        repeats[thread_count].add(row.get("repeat", ""))

    if 1 not in times:
        raise ValueError("The CSV must contain a -threads 1 baseline to calculate speedup")

    baseline_mean = statistics.mean(times[1])
    summary_rows: list[dict[str, object]] = []
    for thread_count in sorted(times):
        samples = times[thread_count]
        mean_time = statistics.mean(samples)
        median_time = statistics.median(samples)
        stddev = statistics.stdev(samples) if len(samples) > 1 else 0.0
        speedup = baseline_mean / mean_time if mean_time > 0 else math.nan
        efficiency = speedup / thread_count * 100.0
        summary_rows.append({
            "threads": thread_count,
            "runs": len(samples),
            "mean_seconds": mean_time,
            "median_seconds": median_time,
            "stddev_seconds": stddev,
            "min_seconds": min(samples),
            "max_seconds": max(samples),
            "speedup_vs_1_thread": speedup,
            "parallel_efficiency_percent": efficiency,
            "mean_estimated_tokens_per_second": statistics.mean(throughputs[thread_count]),
        })

    summary_path = output_dir / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = list(summary_rows[0].keys())
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    best = min(summary_rows, key=lambda item: float(item["mean_seconds"]))
    best_threads = int(best["threads"])
    best_speedup = float(best["speedup_vs_1_thread"])

    report_lines = [
        "# pWord2Vec performance benchmark",
        "",
        f"Raw data: `{input_path.name}`",
        f"Measured configurations: {len(summary_rows)} thread counts; {len(rows)} total runs.",
        "",
        "## Summary",
        "",
        "| Threads | Runs | Mean (s) | Median (s) | Std. dev. (s) | Speedup | Efficiency | Est. tokens/s |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in summary_rows:
        report_lines.append(
            "| {threads} | {runs} | {mean:.3f} | {median:.3f} | {std:.3f} | {speedup:.2f}x | {eff:.1f}% | {throughput:,.0f} |".format(
                threads=int(item["threads"]),
                runs=int(item["runs"]),
                mean=float(item["mean_seconds"]),
                median=float(item["median_seconds"]),
                std=float(item["stddev_seconds"]),
                speedup=float(item["speedup_vs_1_thread"]),
                eff=float(item["parallel_efficiency_percent"]),
                throughput=float(item["mean_estimated_tokens_per_second"]),
            )
        )

    report_lines += [
        "",
        "## Interpretation",
        "",
        f"- Fastest measured configuration: **{best_threads} thread(s)**, mean runtime **{float(best['mean_seconds']):.3f} s**.",
        f"- Speedup of that configuration over the 1-thread baseline: **{best_speedup:.2f}x**.",
        f"- Parallel efficiency at that configuration: **{float(best['parallel_efficiency_percent']):.1f}%**.",
        "- Speedup is calculated as `mean_time(1 thread) / mean_time(N threads)`. ",
        "- Parallel efficiency is `speedup / N * 100%`; it measures how effectively additional threads are used.",
        "",
        "## Measurement notes",
        "",
        "- The 1-thread baseline uses the same OpenMP-enabled executable with `-threads 1`; it is a single-thread configuration, not a separately compiled non-OpenMP build.",
        "- Timing is process wall-clock time. It includes vocabulary loading, model initialization, corpus loading/training and writing the model to the operating system's null device.",
        "- The vocabulary is generated once before the measured runs and loaded with `-read-vocab` for every measured run, so the first measured configuration is not uniquely charged for vocabulary construction.",
        "- Estimated tokens/s is `(sum of vocabulary token counts after min-count × iterations) / elapsed time`; it is a comparable corpus-throughput estimate, not a count of non-subsampled SGD updates.",
        "- Use the same dataset, binary, hyperparameters, compiler flags, machine power mode and background-load conditions for all configurations.",
        "- Word2Vec uses stochastic updates and shared model state; identical embeddings are not expected across thread counts. This report measures runtime, not embedding quality.",
        "",
        "## Plots",
        "",
        "See `runtime.png` and `speedup.png` when Matplotlib is installed.",
        "",
    ]
    report_path = output_dir / "report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    try:
        import matplotlib.pyplot as plt  # Optional dependency

        x = [int(item["threads"]) for item in summary_rows]
        y_time = [float(item["mean_seconds"]) for item in summary_rows]
        y_speedup = [float(item["speedup_vs_1_thread"]) for item in summary_rows]

        plt.figure()
        plt.plot(x, y_time, marker="o")
        plt.xlabel("OpenMP threads")
        plt.ylabel("Mean wall-clock time (seconds)")
        plt.title("pWord2Vec runtime by thread count")
        plt.xticks(x)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / "runtime.png", dpi=160)
        plt.close()

        plt.figure()
        plt.plot(x, y_speedup, marker="o", label="Measured speedup")
        plt.plot(x, x, linestyle="--", label="Ideal linear speedup")
        plt.xlabel("OpenMP threads")
        plt.ylabel("Speedup vs 1 thread")
        plt.title("pWord2Vec parallel speedup")
        plt.xticks(x)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "speedup.png", dpi=160)
        plt.close()
        print("Plots saved: runtime.png, speedup.png")
    except ImportError:
        print("Matplotlib not installed; skipped PNG charts. Install with: python3 -m pip install matplotlib")

    print(f"Summary CSV: {summary_path}")
    print(f"Report:      {report_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as exc:
        raise SystemExit(f"ERROR: {exc}")

