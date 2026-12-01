# pWord2Vec performance benchmark

- Raw samples: `results.csv` (50 measured runs).
- Thread configurations: 1, 2, 4, 8, 16.
- Baseline: mean runtime at 1 thread = **0.362 s**.

## Results

| Threads | Runs | Mean (s) | Median (s) | SD (s) | CV (%) | Speedup | Efficiency (%) | Reduction (%) | Est. tokens/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 0.362 | 0.361 | 0.006 | 1.57 | 1.00x | 100.0 | 0.0 | 17 |
| 2 | 10 | 0.366 | 0.361 | 0.009 | 2.53 | 0.99x | 49.5 | -1.1 | 16 |
| 4 | 10 | 0.368 | 0.364 | 0.014 | 3.81 | 0.99x | 24.6 | -1.5 | 16 |
| 8 | 10 | 0.373 | 0.368 | 0.015 | 4.13 | 0.97x | 12.1 | -2.9 | 16 |
| 16 | 10 | 0.367 | 0.365 | 0.006 | 1.74 | 0.99x | 6.2 | -1.2 | 16 |

## Initial interpretation

- Fastest tested point: **1 threads**, mean runtime **0.362 s**.
- Speedup at that point: **1.00x**; parallel efficiency: **100.0%**.
- Runtime coefficient of variation for the fastest point: **1.57%**.
- A low efficiency at higher thread counts can indicate synchronization/contention, memory-bandwidth limits, oversubscription, or a workload too small to amortize parallel overhead; runtime plots alone do not identify which cause applies.
- The CPU model detected inside a VM is the guest-visible virtual CPU description, not necessarily the exact physical processor installed in the Windows host.

## Measurement caveats

- `-threads 1` is the one-thread configuration of the same OpenMP-enabled binary, not a separately compiled serial-only binary.
- Wall-clock timing covers the complete process, not only the SGD kernel.
- Throughput is estimated from vocabulary counts × iterations; it is not an exact count of tokens surviving subsampling or SGD updates.
- For a defensible comparison, use the same binary, compiler flags, dataset, hyperparameters, VM vCPU/RAM allocation, OMP settings and host power profile across all runs.
- Compare means together with standard deviation/CV and the individual-run plots. A single fastest run is not a reliable estimate.

## Hardware/configuration

See `system_profile.md` for the collected guest CPU, RAM, OS, virtualization, compiler, binary hash and experiment settings.

## Generated figures

- `runtime_mean_sd.png`: mean runtime with standard-deviation error bars.
- `runtime_boxplot.png`: runtime distribution per thread count.
- `runtime_per_run.png`: each measured sample, grouped by repeat.
- `speedup.png`: measured speedup vs ideal linear scaling.
- `efficiency.png`: parallel efficiency vs thread count.
- `throughput.png`: estimated tokens per second.
- `runtime_reduction.png`: percentage runtime reduction vs one thread.
- `variability_cv.png`: coefficient of variation by thread count.
