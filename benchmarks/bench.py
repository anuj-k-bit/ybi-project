"""Benchmark runner measuring schedule, batch, and scalar performance (SPEC §12)."""

from __future__ import annotations

from datetime import date
import os
from pathlib import Path
import platform
import time

import numpy as np
import pydantic

from bondengine.batch import (
    _pack_valid_quotes,
    _price_packed_batch,
    build_schedule_cache,
    price_batch,
)
from bondengine.generate import _DEFAULT_HOLIDAYS, generate_bonds_and_quotes
from bondengine.models import Quote, QuoteType
from bondengine.pricer import price_bond

RESULTS_PATH = Path(__file__).resolve().parent / "results.md"


def _default_holidays() -> dict[str, frozenset[date]]:
    buckets: dict[str, set[date]] = {}
    for cal, d_str in _DEFAULT_HOLIDAYS:
        buckets.setdefault(cal, set()).add(date.fromisoformat(d_str))
    return {cal: frozenset(ds) for cal, ds in buckets.items()}


def run_benchmarks() -> str:
    """Run SPEC §12 benchmarks at N = 1k, 10k, 100k and return markdown report."""
    holidays = _default_holidays()
    bonds_all, yield_quotes_all = generate_bonds_and_quotes(
        n=100_000, seed=42, quote_mode="YIELD"
    )

    # Warm up schedule + batch once on 1k bonds to avoid cold import overhead.
    warm_cache = build_schedule_cache(bonds_all[:1_000], holidays)
    _ = price_batch(bonds_all[:1_000], yield_quotes_all[:1_000], holidays=holidays, cache=warm_cache)

    # 1) N = 1k, 10k, 100k schedule build, price-from-yield, and yield-from-price
    rows: list[dict[str, float | int]] = []
    clean_quotes_10k: list[Quote] = []

    for n in (1_000, 10_000, 100_000):
        b_sub = bonds_all[:n]
        qy_sub = yield_quotes_all[:n]

        t0 = time.perf_counter()
        cache = build_schedule_cache(b_sub, holidays)
        sched_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        packed_y, _ = _pack_valid_quotes(qy_sub, cache, None)
        pack_y_s = time.perf_counter() - t0
        assert packed_y is not None

        t0 = time.perf_counter()
        outputs_y, _, _ = _price_packed_batch(packed_y)
        kernel_y_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = price_batch(b_sub, qy_sub, holidays=holidays, cache=cache)
        batch_y_s = time.perf_counter() - t0

        # Derive exact matching CLEAN_PRICE quotes from the measured yield prices
        clean_arr = outputs_y["clean_price"]
        qp_sub = [
            Quote.model_construct(
                bond_id=qy_sub[i].bond_id,
                settlement_date=qy_sub[i].settlement_date,
                quote_type=QuoteType.CLEAN_PRICE,
                quote_value=float(clean_arr[i]),
            )
            for i in range(n)
        ]
        if n == 10_000:
            clean_quotes_10k = qp_sub

        t0 = time.perf_counter()
        packed_p, _ = _pack_valid_quotes(qp_sub, cache, None)
        assert packed_p is not None
        _ = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = _price_packed_batch(packed_p)
        kernel_p_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = price_batch(b_sub, qp_sub, holidays=holidays, cache=cache)
        batch_p_s = time.perf_counter() - t0

        rows.append(
            {
                "n": n,
                "n_flows": int(packed_y.amounts.shape[0]),
                "sched_s": sched_s,
                "sched_bps": n / sched_s,
                "pack_s": pack_y_s,
                "batch_y_s": batch_y_s,
                "batch_y_bps": n / batch_y_s,
                "kernel_y_s": kernel_y_s,
                "kernel_y_bps": n / kernel_y_s,
                "batch_p_s": batch_p_s,
                "batch_p_bps": n / batch_p_s,
                "kernel_p_s": kernel_p_s,
                "kernel_p_bps": n / kernel_p_s,
            }
        )

    # 2) Scalar single-bond latency over 10,000 calls (5k yield + 5k clean price)
    scalar_latencies_us: list[float] = []
    mixed_scalar_quotes = [
        yield_quotes_all[i] if i % 2 == 0 else clean_quotes_10k[i]
        for i in range(10_000)
    ]
    t_scalar_start = time.perf_counter()
    for i in range(10_000):
        b = bonds_all[i]
        q = mixed_scalar_quotes[i]
        cal_hols = holidays.get(b.calendar, frozenset())
        t0 = time.perf_counter_ns()
        _ = price_bond(b, q, holidays=cal_hols)
        t1 = time.perf_counter_ns()
        scalar_latencies_us.append((t1 - t0) / 1_000.0)
    scalar_total_s = time.perf_counter() - t_scalar_start
    scalar_throughput = 10_000 / scalar_total_s

    lat_arr = np.asarray(scalar_latencies_us, dtype=np.float64)
    p50_us = float(np.percentile(lat_arr, 50))
    p95_us = float(np.percentile(lat_arr, 95))
    p99_us = float(np.percentile(lat_arr, 99))
    mean_us = float(np.mean(lat_arr))

    cpu_info = platform.processor() or "unknown"
    os_info = platform.platform()
    py_ver = platform.python_version()
    np_ver = np.__version__
    pyd_ver = pydantic.__version__
    cores = os.cpu_count() or 1

    lines = [
        "# BondEngine Benchmark Results",
        "",
        "Measured with `benchmarks/bench.py` on synthetic bonds (`seed=42`, mixed day counts, frequencies `0/1/2/4/12`, stubs, and BDCs).",
        "",
        "## Environment",
        "",
        f"- **OS:** `{os_info}`",
        f"- **CPU:** `{cpu_info}` ({cores} logical cores)",
        f"- **Python:** `{py_ver}`",
        f"- **NumPy:** `{np_ver}`",
        f"- **Pydantic:** `{pyd_ver}`",
        "",
        "## Scalar Reference Latency (10,000 single-bond calls, 50% yield / 50% clean-price)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Total elapsed (10,000 calls) | {scalar_total_s:.4f} s |",
        f"| Scalar throughput | {scalar_throughput:,.1f} bonds/s |",
        f"| Mean latency | {mean_us:,.1f} us |",
        f"| p50 latency | {p50_us:,.1f} us |",
        f"| p95 latency | {p95_us:,.1f} us |",
        f"| p99 latency | {p99_us:,.1f} us |",
        "",
        "## Schedule Build & Batch Throughput (cached schedules)",
        "",
        "| N bonds | Remaining flows | Schedule build (s) | Schedule (bonds/s) | Batch Price-from-Yield (bonds/s) | Kernel Price-from-Yield (bonds/s) | Batch Yield-from-Price (bonds/s) | Kernel Yield-from-Price (bonds/s) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['n']:,} | {r['n_flows']:,} | {r['sched_s']:.4f} | {r['sched_bps']:,.1f} | "
            f"{r['batch_y_bps']:,.1f} | {r['kernel_y_bps']:,.1f} | "
            f"{r['batch_p_bps']:,.1f} | {r['kernel_p_bps']:,.1f} |"
        )

    lines.extend(
        [
            "",
            "## Vectorised-vs-Scalar Speed-up (relative to scalar 10k mixed throughput)",
            "",
            "| N bonds | Batch Price-from-Yield speed-up | Kernel Price-from-Yield speed-up | Batch Yield-from-Price speed-up | Kernel Yield-from-Price speed-up |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for r in rows:
        lines.append(
            f"| {r['n']:,} | {r['batch_y_bps'] / scalar_throughput:.2f}x | "
            f"{r['kernel_y_bps'] / scalar_throughput:.2f}x | "
            f"{r['batch_p_bps'] / scalar_throughput:.2f}x | "
            f"{r['kernel_p_bps'] / scalar_throughput:.2f}x |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    report = run_benchmarks()
    RESULTS_PATH.write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
