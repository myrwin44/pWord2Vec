# pWord2Vec performance benchmark

Raw data: `results.csv`
Measured configurations: 4 thread counts; 20 total runs.

## Summary

| Threads | Runs | Mean (s) | Median (s) | Std. dev. (s) | Speedup | Efficiency | Est. tokens/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 0.367 | 0.356 | 0.018 | 1.00x | 100.0% | 16 |
| 2 | 5 | 0.369 | 0.359 | 0.027 | 1.00x | 49.8% | 16 |
| 4 | 5 | 0.383 | 0.359 | 0.054 | 0.96x | 24.0% | 16 |
| 8 | 5 | 0.391 | 0.368 | 0.058 | 0.94x | 11.8% | 16 |

## Interpretation

- Fastest measured configuration: **1 thread(s)**, mean runtime **0.367 s**.
- Speedup of that configuration over the 1-thread baseline: **1.00x**.
- Parallel efficiency at that configuration: **100.0%**.
- Speedup is calculated as `mean_time(1 thread) / mean_time(N threads)`. 
- Parallel efficiency is `speedup / N * 100%`; it measures how effectively additional threads are used.

## Measurement notes

- The 1-thread baseline uses the same OpenMP-enabled executable with `-threads 1`; it is a single-thread configuration, not a separately compiled non-OpenMP build.
- Timing is process wall-clock time. It includes vocabulary loading, model initialization, corpus loading/training and writing the model to the operating system's null device.
- The vocabulary is generated once before the measured runs and loaded with `-read-vocab` for every measured run, so the first measured configuration is not uniquely charged for vocabulary construction.
- Estimated tokens/s is `(sum of vocabulary token counts after min-count × iterations) / elapsed time`; it is a comparable corpus-throughput estimate, not a count of non-subsampled SGD updates.
- Use the same dataset, binary, hyperparameters, compiler flags, machine power mode and background-load conditions for all configurations.
- Word2Vec uses stochastic updates and shared model state; identical embeddings are not expected across thread counts. This report measures runtime, not embedding quality.

## Plots

See `runtime.png` and `speedup.png` when Matplotlib is installed.
