#!/usr/bin/env python3
"""Benchmark pWord2Vec single-thread vs OpenMP multi-thread execution.

The benchmark uses the same pWord2Vec executable for every run.  The
-threads 1 configuration is the single-thread baseline; -threads N uses
OpenMP with N workers.  Timing is end-to-end process wall-clock time.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import platform
import random
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

CSV_FIELDS = [
    "timestamp",
    "run_id",
    "repeat",
    "threads",
    "mode",
    "elapsed_seconds",
    "estimated_tokens_per_run",
    "estimated_tokens_per_second",
    "train_file",
    "train_file_bytes",
    "iterations",
    "vector_size",
    "window",
    "negative",
    "sample",
    "min_count",
    "batch_size",
    "disk_streaming",
    "command",
]


def parse_thread_list(value: str) -> list[int]:
    try:
        values = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Threads must be comma-separated positive integers") from exc
    if not values or any(value < 1 for value in values):
        raise argparse.ArgumentTypeError("Provide at least one positive thread count")
    if 1 not in values:
        values.insert(0, 1)
    # Preserve order while removing duplicates.
    return list(dict.fromkeys(values))


def build_common_args(args: argparse.Namespace) -> list[str]:
    return [
        "-train", str(args.train),
        "-size", str(args.size),
        "-window", str(args.window),
        "-negative", str(args.negative),
        "-sample", str(args.sample),
        "-min-count", str(args.min_count),
        "-alpha", str(args.alpha),
        "-batch-size", str(args.batch_size),
        "-binary", "1",
        "-debug", "0",
    ]


def run_command(command: Sequence[str], log_path: Path, cwd: Path, env: dict[str, str]) -> float:
    """Run a command and return elapsed wall-clock seconds."""
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as log_file:
        completed = subprocess.run(
            list(command),
            cwd=str(cwd),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            check=False,
        )
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        tail = ""
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            tail = "\n".join(lines[-30:])
        except OSError:
            pass
        raise RuntimeError(
            f"Command failed with exit code {completed.returncode}:\n"
            f"{shlex.join(command)}\nLog: {log_path}\n{tail}"
        )
    return elapsed


def count_vocab_tokens(vocab_path: Path) -> int:
    """Sum token counts stored in pWord2Vec's 'word count' vocabulary format."""
    total = 0
    with vocab_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, start=1):
            parts = line.rsplit(maxsplit=1)
            if len(parts) != 2:
                continue
            try:
                total += int(parts[1])
            except ValueError:
                raise ValueError(
                    f"Cannot parse token count in {vocab_path} at line {line_number}: {line.rstrip()}"
                )
    if total <= 0:
        raise ValueError(f"Vocabulary file contains no positive token counts: {vocab_path}")
    return total


def append_result(csv_path: Path, row: dict[str, object]) -> None:
    is_new = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure pWord2Vec wall-clock runtime for 1 and multiple OpenMP threads."
    )
    parser.add_argument("--binary", required=True, help="Path to the compiled pWord2Vec executable")
    parser.add_argument("--train", required=True, help="Training text file, e.g. data/text8")
    parser.add_argument("--threads", type=parse_thread_list, default=parse_thread_list("1,2,4,8"),
                        help="Comma-separated thread counts; 1 is added automatically (default: 1,2,4,8)")
    parser.add_argument("--repeats", type=int, default=3, help="Measured runs per thread count (default: 3)")
    parser.add_argument("--iterations", type=int, default=2, help="Word2Vec training iterations (default: 2)")
    parser.add_argument("--size", type=int, default=100, help="Embedding dimension (default: 100)")
    parser.add_argument("--window", type=int, default=5, help="Context window (default: 5)")
    parser.add_argument("--negative", type=int, default=5, help="Negative samples (default: 5)")
    parser.add_argument("--sample", default="1e-4", help="Subsampling threshold (default: 1e-4)")
    parser.add_argument("--min-count", type=int, default=5, help="Minimum vocabulary frequency (default: 5)")
    parser.add_argument("--alpha", default="0.025", help="Initial learning rate (default: 0.025)")
    parser.add_argument("--batch-size", type=int, default=11, help="Mini-batch size (default: 11)")
    parser.add_argument("--vocab", help="Existing pWord2Vec vocabulary file; generated automatically when omitted")
    parser.add_argument("--output-dir", default="benchmark_results", help="Directory for CSV, logs and metadata")
    parser.add_argument("--seed", type=int, default=20261201, help="Seed used to shuffle run order")
    parser.add_argument("--no-shuffle", action="store_true", help="Run thread counts in the specified order")
    parser.add_argument("--disk", action="store_true", help="Pass -disk (stream the corpus from disk during training)")
    parser.add_argument("--rebuild-vocab", action="store_true", help="Regenerate the cached vocabulary")
    args = parser.parse_args()

    if args.repeats < 1 or args.iterations < 1:
        parser.error("--repeats and --iterations must both be >= 1")
    if min(args.size, args.window, args.batch_size) < 1 or args.negative < 0 or args.min_count < 1:
        parser.error("size, window, batch-size and min-count must be positive; negative must be >= 0")

    binary = Path(args.binary).expanduser().resolve()
    train = Path(args.train).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    logs_dir = output_dir / "logs"
    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    if not binary.is_file():
        parser.error(f"Binary does not exist: {binary}")
    if not train.is_file():
        parser.error(f"Training file does not exist: {train}")

    if args.vocab:
        vocab_path = Path(args.vocab).expanduser().resolve()
    else:
        vocab_path = output_dir / "vocab.txt"

    common = build_common_args(args)
    cwd = Path.cwd()
    env = os.environ.copy()
    # The program also calls mkl_set_num_threads(1); these settings prevent
    # accidental nested OpenMP/BLAS parallelism in the surrounding runtime.
    env.setdefault("OMP_DYNAMIC", "FALSE")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")

    if args.disk:
        disk_flag = ["-disk"]
    else:
        disk_flag = []

    # Create a shared vocabulary outside the measured runs.  This avoids
    # charging the first configuration for vocabulary construction only.
    if args.vocab and not vocab_path.is_file():
        parser.error(f"--vocab file does not exist: {vocab_path}")
    if not args.vocab and (args.rebuild_vocab or not vocab_path.is_file()):
        print(f"[setup] Creating vocabulary at {vocab_path}")
        vocab_command = [
            str(binary), *common,
            "-output", os.devnull,
            "-save-vocab", str(vocab_path),
            "-threads", "1",
            "-iter", "1",
            *disk_flag,
        ]
        run_command(vocab_command, logs_dir / "vocab_generation.log", cwd, env)
        if not vocab_path.is_file():
            raise RuntimeError(
                "Vocabulary generation finished but no vocab file was created. "
                f"Check {logs_dir / 'vocab_generation.log'}"
            )

    estimated_tokens = count_vocab_tokens(vocab_path)
    estimated_tokens_per_run = estimated_tokens * args.iterations
    train_bytes = train.stat().st_size

    metadata = {
        "created_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "binary": str(binary),
        "train_file": str(train),
        "train_file_bytes": train_bytes,
        "vocab_file": str(vocab_path),
        "estimated_tokens_after_min_count": estimated_tokens,
        "estimated_tokens_per_run": estimated_tokens_per_run,
        "threads": args.threads,
        "repeats": args.repeats,
        "iterations": args.iterations,
        "vector_size": args.size,
        "window": args.window,
        "negative": args.negative,
        "sample": args.sample,
        "min_count": args.min_count,
        "batch_size": args.batch_size,
        "disk_streaming": args.disk,
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "logical_cpu_count": os.cpu_count(),
        "hostname": socket.gethostname(),
        "python": sys.version.split()[0],
        "timing_scope": "end-to-end process wall-clock time; includes vocabulary read, initialization, corpus loading/training and model serialization to the OS null device",
        "baseline_definition": "-threads 1 on the same OpenMP-enabled pWord2Vec executable; not a separately compiled non-OpenMP implementation",
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    csv_path = output_dir / "results.csv"
    if csv_path.exists():
        csv_path.unlink()

    print("\nBenchmark configuration")
    print(f"  Binary:       {binary}")
    print(f"  Dataset:      {train} ({train_bytes:,} bytes)")
    print(f"  Threads:      {args.threads}")
    print(f"  Repeats:      {args.repeats}")
    print(f"  Iterations:   {args.iterations}")
    print(f"  Tokens/run:   {estimated_tokens_per_run:,} (estimated from cached vocabulary)")
    print(f"  Output:       {output_dir}\n")

    rng = random.Random(args.seed)
    run_id = 0
    for repeat in range(1, args.repeats + 1):
        thread_order = list(args.threads)
        if not args.no_shuffle:
            rng.shuffle(thread_order)
        print(f"[round {repeat}/{args.repeats}] thread order: {thread_order}")

        for thread_count in thread_order:
            run_id += 1
            command = [
                str(binary), *common,
                "-output", os.devnull,
                "-read-vocab", str(vocab_path),
                "-threads", str(thread_count),
                "-iter", str(args.iterations),
                *disk_flag,
            ]
            log_path = logs_dir / f"run_{run_id:03d}_threads_{thread_count}_repeat_{repeat}.log"
            print(f"  running threads={thread_count} ...", end=" ", flush=True)
            elapsed = run_command(command, log_path, cwd, env)
            throughput = estimated_tokens_per_run / elapsed if elapsed > 0 else 0.0
            mode = "sequential-baseline" if thread_count == 1 else "openmp-parallel"
            row = {
                "timestamp": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                "run_id": run_id,
                "repeat": repeat,
                "threads": thread_count,
                "mode": mode,
                "elapsed_seconds": f"{elapsed:.6f}",
                "estimated_tokens_per_run": estimated_tokens_per_run,
                "estimated_tokens_per_second": f"{throughput:.3f}",
                "train_file": str(train),
                "train_file_bytes": train_bytes,
                "iterations": args.iterations,
                "vector_size": args.size,
                "window": args.window,
                "negative": args.negative,
                "sample": args.sample,
                "min_count": args.min_count,
                "batch_size": args.batch_size,
                "disk_streaming": int(args.disk),
                "command": shlex.join(command),
            }
            append_result(csv_path, row)
            print(f"{elapsed:.3f} s | {throughput:,.0f} estimated tokens/s")

    print(f"\nDone. Raw measurements: {csv_path}")
    print("Next: python3 analyze.py --input " + shlex.quote(str(csv_path)))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)

