# BondEngine Benchmark Results

Measured with `benchmarks/bench.py` on synthetic bonds (`seed=42`, mixed day counts, frequencies `0/1/2/4/12`, stubs, and BDCs).

## Environment

- **OS:** `Windows-11-10.0.26300-SP0`
- **CPU:** `AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD` (16 logical cores)
- **Python:** `3.12.2`
- **NumPy:** `2.5.5`
- **Pydantic:** `2.14.4`

## Scalar Reference Latency (10,000 single-bond calls, 50% yield / 50% clean-price)

| Metric | Value |
|---|---:|
| Total elapsed (10,000 calls) | 3.6952 s |
| Scalar throughput | 2,706.2 bonds/s |
| Mean latency | 367.9 us |
| p50 latency | 168.1 us |
| p95 latency | 1,255.5 us |
| p99 latency | 2,626.4 us |

## Schedule Build & Batch Throughput (cached schedules)

| N bonds | Remaining flows | Schedule build (s) | Schedule (bonds/s) | Batch Price-from-Yield (bonds/s) | Kernel Price-from-Yield (bonds/s) | Batch Yield-from-Price (bonds/s) | Kernel Yield-from-Price (bonds/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 11,834 | 0.3933 | 2,542.5 | 14,310.8 | 1,072,041.2 | 13,762.6 | 235,721.2 |
| 10,000 | 121,474 | 3.7770 | 2,647.6 | 13,424.7 | 641,251.7 | 11,439.0 | 155,157.8 |
| 100,000 | 1,209,670 | 43.0765 | 2,321.5 | 12,305.7 | 588,682.7 | 11,182.3 | 114,865.6 |

## Vectorised-vs-Scalar Speed-up (relative to scalar 10k mixed throughput)

| N bonds | Batch Price-from-Yield speed-up | Kernel Price-from-Yield speed-up | Batch Yield-from-Price speed-up | Kernel Yield-from-Price speed-up |
|---:|---:|---:|---:|---:|
| 1,000 | 5.29x | 396.14x | 5.09x | 87.10x |
| 10,000 | 4.96x | 236.96x | 4.23x | 57.33x |
| 100,000 | 4.55x | 217.53x | 4.13x | 42.45x |
