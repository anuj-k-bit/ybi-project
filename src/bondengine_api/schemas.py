"""Request and response Pydantic schemas for the FastAPI layer (SPEC §16)."""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from bondengine.models import (
    CashFlowKind,
    CurvePoint,
    PricingResult,
    TermSheet,
)

_SAMPLE_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "sample"


def _build_sample_examples() -> dict[str, Any]:
    """Build OpenAPI example payloads directly from ``data/sample/`` when available."""
    fallback_bond: dict[str, Any] = {
        "bond_id": "BOND_02",
        "face": 1000.0,
        "coupon_rate": 0.0825,
        "frequency": 2,
        "issue_date": "2024-07-26",
        "maturity_date": "2029-01-26",
        "first_coupon_date": None,
        "day_count": "ACT/ACT-SEBI",
        "coupon_bdc": "FOLLOWING",
        "maturity_bdc": "FOLLOWING",
        "end_of_month": False,
        "calendar": "IN_NSE",
        "redemption": 100.0,
    }
    fallback_quote: dict[str, Any] = {
        "bond_id": "BOND_02",
        "settlement_date": "2026-03-16",
        "quote_type": "YIELD",
        "quote_value": 0.081,
    }

    if not (_SAMPLE_DIR / "bonds.csv").exists():
        return {
            "price": {
                "bonds": [fallback_bond],
                "quotes": [fallback_quote],
                "curve": [
                    {"tenor_years": 0.5, "zero_rate": 0.0545},
                    {"tenor_years": 5.0, "zero_rate": 0.0645},
                ],
                "holidays": {"IN_NSE": ["2026-01-26", "2027-01-26"]},
            },
            "price_csv": {
                "bonds_csv": "bond_id,face,coupon_rate,frequency,issue_date,maturity_date,first_coupon_date,day_count,coupon_bdc,maturity_bdc,end_of_month,calendar,redemption\nBOND_02,1000,0.0825,2,2024-07-26,2029-01-26,,ACT/ACT-SEBI,FOLLOWING,FOLLOWING,false,IN_NSE,100\n",
                "quotes_csv": "bond_id,settlement_date,quote_type,quote_value\nBOND_02,2026-03-16,YIELD,0.081\n",
                "curve_csv": "tenor_years,zero_rate\n0.50,0.0545\n5.00,0.0645\n",
                "holidays_csv": "calendar,date\nIN_NSE,2026-01-26\n",
            },
            "schedule": {
                "bond": fallback_bond,
                "holidays": ["2026-01-26", "2027-01-26"],
            },
            "price_yield": {
                "bond": fallback_bond,
                "settlement_date": "2026-03-16",
                "yield_value": 0.081,
                "holidays": ["2026-01-26", "2027-01-26"],
            },
        }

    with (_SAMPLE_DIR / "bonds.csv").open("r", encoding="utf-8", newline="") as fh:
        bond_rows = list(csv.DictReader(fh))[:2]
    with (_SAMPLE_DIR / "quotes.csv").open("r", encoding="utf-8", newline="") as fh:
        quote_rows = list(csv.DictReader(fh))[:2]
    with (_SAMPLE_DIR / "curve.csv").open("r", encoding="utf-8", newline="") as fh:
        curve_rows = [
            {"tenor_years": float(r["tenor_years"]), "zero_rate": float(r["zero_rate"])}
            for r in csv.DictReader(fh)
        ]
    hol_map: dict[str, list[str]] = {}
    with (_SAMPLE_DIR / "holidays.csv").open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            hol_map.setdefault(r["calendar"], []).append(r["date"])

    sample_bonds = [
        {
            "bond_id": r["bond_id"],
            "face": float(r["face"]),
            "coupon_rate": float(r["coupon_rate"]),
            "frequency": int(r["frequency"]),
            "issue_date": r["issue_date"],
            "maturity_date": r["maturity_date"],
            "first_coupon_date": r["first_coupon_date"] or None,
            "day_count": r["day_count"],
            "coupon_bdc": r["coupon_bdc"],
            "maturity_bdc": r["maturity_bdc"],
            "end_of_month": r["end_of_month"].lower() == "true",
            "calendar": r["calendar"],
            "redemption": float(r["redemption"]),
        }
        for r in bond_rows
    ]
    sample_quotes = [
        {
            "bond_id": r["bond_id"],
            "settlement_date": r["settlement_date"],
            "quote_type": r["quote_type"],
            "quote_value": float(r["quote_value"]),
        }
        for r in quote_rows
    ]

    sebi_bond = sample_bonds[1] if len(sample_bonds) > 1 else sample_bonds[0]
    sebi_quote = sample_quotes[1] if len(sample_quotes) > 1 else sample_quotes[0]
    in_holidays = hol_map.get(sebi_bond["calendar"], [])

    return {
        "price": {
            "bonds": sample_bonds,
            "quotes": sample_quotes,
            "curve": curve_rows,
            "holidays": {"IN_NSE": in_holidays},
        },
        "price_csv": {
            "bonds_csv": (_SAMPLE_DIR / "bonds.csv").read_text(encoding="utf-8"),
            "quotes_csv": (_SAMPLE_DIR / "quotes.csv").read_text(encoding="utf-8"),
            "curve_csv": (_SAMPLE_DIR / "curve.csv").read_text(encoding="utf-8"),
            "holidays_csv": (_SAMPLE_DIR / "holidays.csv").read_text(encoding="utf-8"),
        },
        "schedule": {
            "bond": sebi_bond,
            "holidays": in_holidays,
        },
        "price_yield": {
            "bond": sebi_bond,
            "settlement_date": sebi_quote["settlement_date"],
            "yield_value": sebi_quote["quote_value"],
            "holidays": in_holidays,
        },
    }


_EXAMPLES = _build_sample_examples()


class HealthResponse(BaseModel):
    """Health check response."""

    model_config = ConfigDict(frozen=True)
    status: str = "ok"
    version: str


class ConventionsResponse(BaseModel):
    """Supported conventions sourced directly from ``bondengine.models`` enums."""

    model_config = ConfigDict(frozen=True)
    day_counts: list[str]
    frequencies: list[int]
    business_day_conventions: list[str]
    quote_types: list[str]


class PriceSummary(BaseModel):
    """Batch pricing execution summary."""

    model_config = ConfigDict(frozen=True)
    priced: int
    rejected: int
    elapsed_ms: float


class PriceRequest(BaseModel):
    """JSON batch pricing request; malformed per-bond entries return ``status=ERROR``."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        json_schema_extra={"example": _EXAMPLES["price"]},
    )

    bonds: list[dict[str, Any]]
    quotes: list[dict[str, Any]]
    curve: list[CurvePoint] | None = None
    holidays: dict[str, list[date]] | None = None


class PriceCsvRequest(BaseModel):
    """CSV-text batch pricing request parsed via ``bondengine.io``."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        json_schema_extra={"example": _EXAMPLES["price_csv"]},
    )

    bonds_csv: str
    quotes_csv: str
    curve_csv: str | None = None
    holidays_csv: str | None = None


class PriceResponse(BaseModel):
    """Batch pricing response mirroring ``results.csv`` fields plus summary."""

    model_config = ConfigDict(frozen=True)
    results: list[PricingResult]
    summary: PriceSummary


class ScheduleRequest(BaseModel):
    """Single-bond cash-flow schedule request."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        json_schema_extra={"example": _EXAMPLES["schedule"]},
    )

    bond: TermSheet
    holidays: list[date] = Field(default_factory=list)


class ScheduleCashFlowItem(BaseModel):
    """Cash-flow schedule row with accrual days, DCF, and holiday-shift flag."""

    model_config = ConfigDict(frozen=True)
    accrual_start: date
    accrual_end: date
    ref_start: date
    ref_end: date
    payment_date: date
    days: int
    day_count_fraction: float
    amount: float
    kind: CashFlowKind
    holiday_shifted: bool


class ScheduleResponse(BaseModel):
    """Cash-flow schedule response for one bond."""

    model_config = ConfigDict(frozen=True)
    bond_id: str
    cash_flows: list[ScheduleCashFlowItem]


class PriceYieldRequest(BaseModel):
    """Single-bond price-yield curve request (-300 bp to +300 bp around ``yield_value``)."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        json_schema_extra={"example": _EXAMPLES["price_yield"]},
    )

    bond: TermSheet
    settlement_date: date
    yield_value: float
    holidays: list[date] = Field(default_factory=list)


class PriceYieldPoint(BaseModel):
    """Single point on the price-yield curve and its first-order duration tangent."""

    model_config = ConfigDict(frozen=True)
    shift_bp: int
    yield_value: float
    dirty_price: float
    tangent_price: float


class PriceYieldResponse(BaseModel):
    """61-point price-yield profile and duration tangent around ``base_yield``."""

    model_config = ConfigDict(frozen=True)
    bond_id: str
    settlement_date: date
    base_yield: float
    base_dirty_price: float
    base_clean_price: float
    modified_duration: float
    convexity: float
    points: list[PriceYieldPoint]
