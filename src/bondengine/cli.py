"""Command-line interface for ``python -m bondengine`` (SPEC §10)."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import sys
import time
from typing import Sequence

from bondengine.batch import build_schedule_cache, price_batch
from bondengine.errors import BondEngineError
from bondengine.generate import generate_dataset
from bondengine.io import (
    load_bonds,
    load_curve,
    load_holidays,
    load_quotes,
    write_results,
)
from bondengine.models import CashFlow, PricingResult, ResultStatus, TermSheet, ZeroCurve
from bondengine.schedule import generate_schedule


def _format_schedule_table(bond: TermSheet, flows: Sequence[CashFlow]) -> str:
    """Format a human-readable cash-flow schedule table for ``bond``."""
    lines = [
        f"Bond: {bond.bond_id} | Face: {bond.face:.2f} | Coupon: {bond.coupon_rate * 100:.4f}% | "
        f"Freq: {bond.frequency} | DayCount: {bond.day_count.value} | Calendar: {bond.calendar}",
        f"Issue: {bond.issue_date} | Maturity: {bond.maturity_date} | "
        f"Coupon BDC: {bond.coupon_bdc.value} | Maturity BDC: {bond.maturity_bdc.value} | "
        f"EOM: {bond.end_of_month}",
        "",
        f"{'#':>3}  {'Kind':<21}  {'Accrual Start':<13}  {'Accrual End':<11}  "
        f"{'Ref Start':<10}  {'Ref End':<10}  {'Payment Date':<12}  {'Amount':>16}",
        "-" * 108,
    ]
    for idx, cf in enumerate(flows, start=1):
        lines.append(
            f"{idx:>3}  {cf.kind.value:<21}  {cf.accrual_start.isoformat():<13}  "
            f"{cf.accrual_end.isoformat():<11}  {cf.ref_start.isoformat():<10}  "
            f"{cf.ref_end.isoformat():<10}  {cf.payment_date.isoformat():<12}  "
            f"{cf.amount:>16.6f}"
        )
    return "\n".join(lines)


def _run_schedule(
    bonds_path: Path,
    bond_id: str,
    holidays_path: Path | None,
) -> int:
    bonds_res = load_bonds(bonds_path)
    bonds_by_id = {b.bond_id: b for b in bonds_res.items}

    if bond_id not in bonds_by_id:
        matching_err = next((e for e in bonds_res.errors if e.identifier == bond_id), None)
        if matching_err is not None:
            print(f"Error in bond {bond_id!r}: {matching_err.error}", file=sys.stderr)
        else:
            print(f"Error: bond_id {bond_id!r} not found in {bonds_path}", file=sys.stderr)
        return 1

    bond = bonds_by_id[bond_id]
    cal_holidays: frozenset[date] = frozenset()
    if holidays_path is not None:
        hol_res = load_holidays(holidays_path)
        if not hol_res.ok:
            print(
                f"Error loading holidays from {holidays_path}: {hol_res.errors[0].error}",
                file=sys.stderr,
            )
            return 1
        cal_holidays = hol_res.holidays.get(bond.calendar, frozenset())

    flows = generate_schedule(bond, cal_holidays)
    print(_format_schedule_table(bond, flows))
    return 0


def _run_price(
    bonds_path: Path,
    quotes_path: Path,
    curve_path: Path | None,
    holidays_path: Path | None,
    out_path: Path,
) -> int:
    t0 = time.perf_counter()

    bonds_res = load_bonds(bonds_path)
    holidays: dict[str, frozenset[date]] = {}
    if holidays_path is not None:
        hol_res = load_holidays(holidays_path)
        if not hol_res.ok:
            print(
                f"Error loading holidays from {holidays_path}: {hol_res.errors[0].error}",
                file=sys.stderr,
            )
            return 1
        holidays = hol_res.holidays

    curve: ZeroCurve | None = None
    if curve_path is not None:
        curve_res = load_curve(curve_path)
        if not curve_res.ok or curve_res.curve is None:
            err_msg = str(curve_res.errors[0].error) if curve_res.errors else "Invalid curve"
            print(f"Error loading curve from {curve_path}: {err_msg}", file=sys.stderr)
            return 1
        curve = curve_res.curve

    # Load quotes structurally first so per-row quote errors don't abort the batch.
    quotes_res = load_quotes(quotes_path, bonds=None)

    bond_err_by_id: dict[str, str] = {}
    all_results: list[PricingResult] = []
    for err in bonds_res.errors:
        b_id = err.identifier or f"__ROW_{err.row_number}__"
        if err.identifier and err.identifier not in bond_err_by_id:
            bond_err_by_id[err.identifier] = str(err.error)
        all_results.append(
            PricingResult(
                bond_id=b_id,
                settlement_date=None,
                status=ResultStatus.ERROR,
                error=str(err.error),
            )
        )

    for err in quotes_res.errors:
        q_id = err.identifier or f"__QUOTE_ROW_{err.row_number}__"
        all_results.append(
            PricingResult(
                bond_id=q_id,
                settlement_date=None,
                status=ResultStatus.ERROR,
                error=str(err.error),
            )
        )

    valid_quotes = []
    for q in quotes_res.items:
        if q.bond_id in bond_err_by_id:
            # Already recorded an ERROR row for the malformed term sheet.
            continue
        valid_quotes.append(q)

    cache = build_schedule_cache(bonds_res.items, holidays)
    batch_results = price_batch(
        bonds_res.items,
        valid_quotes,
        curve=curve,
        holidays=holidays,
        cache=cache,
    )
    all_results.extend(batch_results)

    write_results(out_path, all_results)
    elapsed = max(time.perf_counter() - t0, 1e-9)

    priced = [r for r in all_results if r.status == ResultStatus.OK]
    rejected = [r for r in all_results if r.status == ResultStatus.ERROR]
    total = len(all_results)
    throughput = total / elapsed

    print(f"Bonds priced:   {len(priced)}")
    print(f"Bonds rejected: {len(rejected)}")
    for r in rejected:
        print(f"  - {r.bond_id}: {r.error}")
    print(f"Elapsed time:   {elapsed:.4f}s")
    print(f"Bonds/second:   {throughput:,.1f}")
    return 0


def _run_generate(n: int, seed: int, out_dir: Path) -> int:
    t0 = time.perf_counter()
    generate_dataset(n=n, seed=seed, out_dir=out_dir)
    elapsed = max(time.perf_counter() - t0, 1e-9)
    print(f"Generated {n} synthetic bonds and quotes (seed={seed}) in {out_dir} ({elapsed:.2f}s)")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bondengine", description="Bond pricing and risk engine")
    subparsers = parser.add_subparsers(dest="command", required=True)

    sched = subparsers.add_parser("schedule", help="Print cash-flow schedule for a bond")
    sched.add_argument("--bonds", type=Path, required=True, help="Path to bonds.csv")
    sched.add_argument("--bond-id", required=True, help="Bond identifier to display")
    sched.add_argument(
        "--holidays",
        type=Path,
        default=None,
        help="Optional path to holidays.csv",
    )

    price_p = subparsers.add_parser("price", help="Price bonds from CSV inputs")
    price_p.add_argument("--bonds", type=Path, required=True)
    price_p.add_argument("--quotes", type=Path, required=True)
    price_p.add_argument("--curve", type=Path, default=None)
    price_p.add_argument("--holidays", type=Path, default=None)
    price_p.add_argument("--out", type=Path, required=True)

    gen_p = subparsers.add_parser("generate", help="Generate synthetic bond dataset")
    gen_p.add_argument("--n", type=int, required=True)
    gen_p.add_argument("--seed", type=int, required=True)
    gen_p.add_argument("--out", type=Path, required=True)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m bondengine`` (SPEC §10)."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.command == "schedule":
            return _run_schedule(args.bonds, args.bond_id, args.holidays)
        if args.command == "price":
            return _run_price(args.bonds, args.quotes, args.curve, args.holidays, args.out)
        if args.command == "generate":
            return _run_generate(args.n, args.seed, args.out)
    except BondEngineError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 1
