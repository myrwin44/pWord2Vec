# pWord2Vec performance benchmark

- Raw samples: `results.csv` (6 measured runs).
- Thread configurations: 1, 2.
- Baseline: mean runtime at 1 thread = **1086.988 s**.

## Results

| Threads | Runs | Mean (s) | Median (s) | SD (s) | CV (%) | Speedup | Efficiency (%) | Reduction (%) | Est. tokens/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 1086.988 | 1079.837 | 17.077 | 1.57 | 1.00x | 100.0 | 0.0 | 76,917 |
| 2 | 3 | 448.047 | 452.439 | 18.758 | 4.19 | 2.43x | 121.3 | 58.8 | 186,796 |

## Initial interpretation

- Fastest tested point: **2 threads**, mean runtime **448.047 s**.
- Speedup at that point: **2.43x**; parallel efficiency: **121.3%**.
- Runtime coefficient of variation for the fastest point: **4.19%**.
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
