# SPEC.md — Yubi Challenge, Problem 1: High-Precision Bond Pricing Engine

This file is the single source of truth for the project. Read it in full before every task.
If a prompt conflicts with this file, stop and ask.

---

## 0. Working rules for the AI agent (apply to every task)

1. Python 3.12. All dependencies pinned exactly in `pyproject.toml` and locked in a committed `uv.lock`. No unpinned installs, ever.
2. Never hardcode expected outputs, answer lookup tables, or special cases for the sample data. The engine will be run by evaluators on unseen term sheets, stress workloads and modified constraints.
3. Never delete, skip or weaken a test to make it pass. When a test fails: show the failing case, state whether the code or the test is wrong and why, then fix the right one. Never loosen a numerical tolerance without stating the reason.
4. Small, pure, typed functions. Every financial function has a docstring stating the exact formula and its source convention.
5. Invalid input raises a typed error (`TermSheetError`, `MarketDataError`, `ConvergenceError`) with a clear message. Never silently return NaN, zero or a guessed value.
6. After each task: run `uv run pytest -q`, show the output, then give a 5-bullet summary of what changed, the key design decisions, and anything you were unsure about.
7. Commit after each green task with a descriptive message. Never rewrite git history or force-push.
8. When this spec is ambiguous, ask instead of guessing.

---

## 1. Goal and interpretation

A deterministic, high-throughput engine: bond term sheets + market data in → prices and risk measures out, with automated proof of correctness.

**"Price elasticity" interpretation.** The brief lists "price elasticity of demand". We implement price sensitivity to yield rigorously: Macaulay duration is exactly the (negative) elasticity of the bond price with respect to the gross yield per period `g = 1 + y/f`, measured in coupon periods. We also report modified duration, DV01 and convexity. An empirical demand-elasticity estimator is stretch goal S2.

---

## 2. Repository layout (Yubi-mandated top level)

```
yubi-challenge-<name>/
├── README.md            # quick start (one command), architecture & execution flow
├── SUBMISSION.md        # Yubi template, max 800 words
├── SPEC.md              # this file
├── Dockerfile
├── Makefile
├── pyproject.toml
├── uv.lock
├── .gitignore
├── data/sample/         # bonds.csv, quotes.csv, curve.csv, holidays.csv
├── src/bondengine/
│   ├── __init__.py
│   ├── __main__.py      # enables `python -m bondengine`
│   ├── errors.py        # TermSheetError, MarketDataError, ConvergenceError
│   ├── models.py        # frozen pydantic v2 models: TermSheet, CashFlow, Quote, CurvePoint, PricingResult
│   ├── daycount.py      # all day-count conventions
│   ├── calendar.py      # holiday sets + business-day adjustment
│   ├── schedule.py      # cash-flow schedule generation
│   ├── curve.py         # zero curve, interpolation, discount factors
│   ├── pricer.py        # scalar REFERENCE pricer (clarity first)
│   ├── solver.py        # safeguarded Newton/bisection for yield and Z-spread
│   ├── risk.py          # durations, DV01, convexity, elasticity
│   ├── batch.py         # vectorised NumPy engine (throughput)
│   ├── io.py            # CSV loading/validation, output writing
│   ├── generate.py      # seeded synthetic term-sheet + quote generator
│   └── cli.py           # price / generate / schedule commands
├── benchmarks/bench.py  # writes benchmarks/results.md
└── tests/               # unit, invariant, edge-case, QuantLib-parity suites
```

---

## 3. Inputs

### 3.1 Term sheets — `bonds.csv` (one row per bond)

| field | type | rules |
|---|---|---|
| bond_id | str | unique, non-empty |
| face | float | > 0, finite |
| coupon_rate | float | annual decimal (0.0895 = 8.95%), ≥ 0; must be 0 when frequency = 0 |
| frequency | int | one of 0 (zero-coupon), 1, 2, 4, 12 |
| issue_date | ISO date | < maturity_date |
| maturity_date | ISO date | |
| first_coupon_date | ISO date, optional | issue < first_coupon ≤ maturity; must lie on the grid rolled back from maturity, else TermSheetError |
| day_count | enum | `ACT/360`, `ACT/365F`, `30/360`, `30E/360`, `ACT/ACT-ISDA`, `ACT/ACT-ICMA`, `ACT/ACT-SEBI` |
| coupon_bdc | enum | `UNADJUSTED`, `FOLLOWING`, `MODIFIED_FOLLOWING`, `PRECEDING` (default `FOLLOWING`) |
| maturity_bdc | enum | same set (default `FOLLOWING`) |
| end_of_month | bool | default false |
| calendar | str | holiday-set name from holidays.csv; weekends are always non-business days |
| redemption | float | % of face repaid at maturity, default 100, > 0 |

### 3.2 Quotes — `quotes.csv`
`bond_id, settlement_date, quote_type, quote_value` where `quote_type ∈ {YIELD, CLEAN_PRICE}`; yield is an annual decimal, clean price is per 100 face. Settlement must satisfy issue_date ≤ settlement < final payment date.

### 3.3 Zero curve — `curve.csv` (optional)
`tenor_years, zero_rate` — continuously compounded decimals, ≥ 2 points, strictly increasing positive tenors. The curve is taken as of each quote's settlement date.

### 3.4 Holidays — `holidays.csv`
`calendar, date`. The sample file is illustrative, not an official exchange calendar (say so in README).

---

## 4. Day-count conventions (implement exactly these)

Notation: dates d1 ≤ d2 with components (Y, M, D); `days(d1, d2)` = actual calendar days; DCF = day-count fraction in years. Day-count functions accept an optional context: reference period `[R1, R2)`, frequency `f`, issue date.

- **ACT/360:** days / 360
- **ACT/365F:** days / 365
- **30/360 (Bond Basis, ISDA 2006 §4.16(f)):** if D1 = 31 → D1 = 30; if D2 = 31 and D1 ≥ 30 (after adjustment) → D2 = 30. DCF = [360(Y2−Y1) + 30(M2−M1) + (D2−D1)] / 360. If d1 > d2, apply the formula directly; do not negate.
- **30E/360 (Eurobond, ISDA 2006 §4.16(g)):** if D1 = 31 → 30; if D2 = 31 → 30. Same formula. If d1 > d2, apply the formula directly; do not negate.
- **ACT/ACT-ISDA:** split [d1, d2) at 1 January boundaries; days in leap years / 366 + days in non-leap years / 365.
- **ACT/ACT-ICMA (ICMA Rule 251):** For any interval [d1, d2], split it at the notional coupon dates obtained by rolling the reference period [R1, R2) forward and backward in steps of 12/f months. Each piece contributes days_in_piece / (f × days in its own notional period). A regular period has DCF exactly 1/f; short and long front stubs are handled identically by this splitting.
- **ACT/ACT-SEBI** (Indian listed corporate bonds; SEBI circular CIR/IMD/DF-1/122/2016, 11 Nov 2016): divide the tenor into consecutive one-year periods anchored at the issue date (anniversaries). Any accrual inside a one-year period uses denominator 366 if that period [anniv_k, anniv_k+1) contains a 29 February, else 365. An accrual straddling an anniversary is split at it and summed. DCF = Σ days / denominator.
  - Golden test from the circular: issue 2016-01-01, semi-annual coupons on 1 Jan / 1 Jul → both 2016 half-years use 366: DCFs 182/366 and 184/366, summing to exactly 1.

### Business-day conventions (weekends + calendar holidays)
`UNADJUSTED` no change · `FOLLOWING` next business day · `MODIFIED_FOLLOWING` following unless it changes the month, then preceding · `PRECEDING` previous business day.

---

## 5. Schedule generation

- Roll **unadjusted** coupon dates backward from maturity in steps of 12/f months until the next step would be ≤ issue_date (or reach first_coupon_date if given). Month arithmetic clamps the day to the month length.
- `end_of_month = true` and maturity on the last day of its month → every generated date is a month-end.
- The first period [issue, first coupon) is a regular period if issue lies on the grid, otherwise a short front stub; with `first_coupon_date` it can be a long front stub.
- **Accrual dates stay unadjusted** (SEBI rule: interest is computed to the original coupon date and the schedule is never shifted by a holiday). Payment date = coupon date adjusted by `coupon_bdc`; the final payment is adjusted by `maturity_bdc`.
- **Maturity exception:** when `maturity_bdc = PRECEDING` moves the redemption earlier, the final accrual ends on the actual redemption date (interest until, but excluding, the date principal is repaid). Document this as an assumption.
- Coupon amount_k = face × coupon_rate × DCF(A_start_k, A_end_k) (with reference period). The final cash flow also carries face × redemption / 100. Zero-coupon: one principal flow at maturity.
- Each `CashFlow` records: accrual_start, accrual_end, ref_start, ref_end, payment_date, amount, kind.

---

## 6. Pricing

Settlement S. **Remaining flows** = cash flows with payment_date > S (a flow paid on S belongs to the seller).

- **Accrued interest:** take the first remaining coupon (accrual start A, accrual end E): AI = face × coupon_rate × DCF(A, min(S, E)), and AI = 0 if S ≤ A. (If S falls between an unadjusted accrual end and its later payment date, the buyer receives that whole coupon and AI equals the full coupon — consistent with QuantLib.)
- **Dirty price from yield y** (compounded f times a year; zero-coupon bonds use annual compounding, f = 1):

  P_dirty = Σ_k CF_k · (1 + y/f)^(−f·T_k)

  with **stepwise discount times** (QuantLib-compatible): set P_0 = S; for remaining flow k with accrual start A_k and payment date P_k,
  τ_k = DCF(A_k, P_k) − DCF(A_k, P_{k−1}) (each with that coupon's reference period), and T_k = τ_1 + … + τ_k.
  For ACT/ACT-ICMA with regular periods this reduces to the textbook exponent (w + k − 1) periods. For zero-coupon bonds T = DCF(S, P_final) using reference period [P_final − 1 year, P_final).
- **Clean = Dirty − AI.** Report prices per 100 face.
- **Yield from clean price:** solve P_dirty(y) = clean + AI. Safeguarded Newton–Raphson with the analytic derivative, starting at y0 = coupon rate (5% for zeros), inside the bracket y ∈ [−0.99·f, 10.0] (keeps 1 + y/f > 0); take a bisection step whenever Newton leaves the bracket or fails to shrink the residual. Converge when |residual| ≤ 1e-10 per 100 face; max 100 iterations, else `ConvergenceError`. P is strictly decreasing in y, so the root is unique; a target outside [P(10.0), P(−0.99f)] raises `ConvergenceError` explaining that the price implies an out-of-range yield.
- **Curve pricing:** t_k = ACT/365F(S, P_k) (curve time, independent of the bond's day count — document this); z(t) = linear interpolation of zero rates in t with flat extrapolation; DF_k = exp(−(z(t_k) + s)·t_k). `curve_clean_price` uses s = 0. **Z-spread** s solves Σ CF_k·DF_k = quoted dirty price with the same safeguarded solver; report in bp.

---

## 7. Risk measures (yield-based)

With n_k = f·T_k periods and g = 1 + y/f:

- Macaulay duration (years): D_mac = (1/P_dirty) · Σ T_k · CF_k · g^(−n_k)
- Modified duration: D_mod = D_mac / g  (= −(1/P) dP/dy)
- DV01 per 100 face: D_mod × dirty_price_per_100 × 0.0001
- Convexity: C = (1/P_dirty) · Σ CF_k · T_k · (T_k + 1/f) · g^(−n_k − 2)  (= (1/P) d²P/dy²)
- Elasticity w.r.t. gross periodic yield: E = (dP/P)/(dg/g) = −f · D_mac
- Tests must show each analytic measure agrees with a central finite difference.

---

## 8. Throughput design (`batch.py`)

- **Separate static from dynamic data.** Schedules depend only on term sheets → build once, cache by a hash of the term sheet. Prices depend on market data → recompute on every tick.
- Pack all remaining cash flows into flat NumPy arrays (amount, T, bond index, per-bond f). Compute discount factors in one vectorised expression; aggregate per bond with a deterministic segmented sum (`np.add.reduceat` on contiguous segments).
- Vectorised yield/Z-spread solver: Newton for all bonds at once with per-bond convergence masks and the bracket/bisection safeguard.
- A bad bond yields an output row with `status = ERROR` and a message; the batch never crashes.
- Batch results must match the scalar reference for every bond within 1e-10 per 100 face (tested).

---

## 9. Determinism and precision policy

- Same inputs → byte-identical output files (tested by hashing two runs).
- Output sorted by bond_id; floats written with a fixed format (`%.10f`); no timestamps or randomness in outputs; generators take an explicit seed.
- float64 throughout (≈15–16 significant digits; target error ≤ 1e-10 per 100 face). Scalar path sums with `math.fsum`. Round only when writing output. Decimal is rejected for the hot path (much slower and not vectorisable); the error bound is demonstrated by QuantLib parity tests instead.

---

## 10. CLI and outputs

```
python -m bondengine price --bonds data/sample/bonds.csv --quotes data/sample/quotes.csv \
    [--curve data/sample/curve.csv] [--holidays data/sample/holidays.csv] --out out/results.csv
python -m bondengine generate --n 100000 --seed 42 --out data/stress/
python -m bondengine schedule --bonds data/sample/bonds.csv --bond-id <id>
```

`results.csv` columns: bond_id, settlement_date, status, error, clean_price, dirty_price, accrued_interest, ytm, macaulay_duration, modified_duration, dv01_per_100, convexity, elasticity_gross_yield, z_spread_bp, curve_clean_price, n_cashflows.
`price` also prints: bonds priced, bonds rejected (with reasons), elapsed time, bonds/second.

---

## 11. Tests

**Unit** — day counts (ISDA 2006 / ICMA known values, 30/360 month-end cases, ACT/ACT-ISDA across a leap year, the SEBI golden example); every business-day convention including MODIFIED_FOLLOWING at month-end; schedules (regular, short stub, long stub, end-of-month, zero-coupon); SEBI holiday case: issue 2016-07-01, maturity 2018-07-01, semi-annual — the 2017-01-01 coupon (a Sunday) is paid 2017-01-02, while accrual still ends 2017-01-01 and the next period starts 2017-01-01.

**Pricing** — par bond (settle on a coupon date, yield = coupon, 30/360 or ACT/ACT-ICMA) prices at exactly 100; zero-coupon matches its closed form.

**QuantLib parity** (`tests/test_quantlib_parity.py`; QuantLib is a dev/test dependency only, an independent oracle) — ≥ 200 seeded random term sheets across ACT/360, ACT/365F, 30/360 (Thirty360 BondBasis), 30E/360 (Thirty360 European), ACT/ACT-ISDA, ACT/ACT-ICMA (plain ActualActual ISMA using each coupon's reference period, falling back to schedule-based ISMA only if plain ISMA raises `d1 < refPeriodStart < refPeriodEnd < d2` on a long front stub whose first coupon is a holiday; skip if both raise) and QuantLib-supported business-day conventions. Build FixedRateBond with an Unadjusted schedule plus paymentConvention (for PRECEDING weekend/holiday maturities, model the §5 accrual-end rule in the oracle via an explicit-date schedule), or ZeroCouponBond. Compare accrued, dirty, clean, yield-from-price, Macaulay and modified duration, and convexity. Tolerance: 1e-8 per 100 face for prices, 1e-10 for yields.

**Invariants** (`tests/test_invariants.py`, Hypothesis with a fixed profile):
- I1 dirty = clean + accrued (|Δ| < 1e-12)
- I2 price strictly decreasing in yield
- I3 convexity > 0
- I4 round trips: yield→price→yield within 1e-10; price→yield→price within 1e-9
- I5 0 ≤ AI ≤ current coupon amount; AI = 0 at an accrual start
- I6 schedule: payment dates strictly increasing; accrual periods contiguous; first accrual starts at issue; last ends at maturity (or at the actual redemption date under the PRECEDING maturity exception); principal paid exactly once
- I7 ACT/ACT-ICMA regular periods sum to exactly the number of years; ACT/ACT-SEBI accruals within each anniversary year sum to 1
- I8 D_mac ≤ time to final payment (equality for zero-coupon); D_mod = D_mac / g
- I9 analytic DV01 and convexity agree with finite differences
- I10 batch = scalar for every bond
- I11 determinism: two runs produce identical output hashes
- I12 homogeneity: scaling face by k scales currency amounts by k and leaves per-100 prices, yields and durations unchanged

**Edge / adversarial** (`tests/test_edge_cases.py`) — settlement on issue date, on a coupon date, one day before maturity, and in the gap between an unadjusted accrual end and its holiday-shifted payment; 100-year monthly bond; 3-day stub; long first stub; negative yields; yields near the bracket edges; deep-discount and premium prices; 29 Feb issue or maturity; end-of-month rolls (31 Jan → 28/29 Feb → 31 Mar); invalid inputs rejected with typed errors (maturity ≤ issue, settlement outside range, unknown day count, frequency 3, negative or NaN/inf face, duplicate bond_id, clean price ≤ 0, out-of-range implied yield, unsorted or duplicate curve tenors); one malformed row in a batch fails only that bond.

Whole suite must run in under 60 seconds.

---

## 12. Benchmarks (`benchmarks/bench.py` → `benchmarks/results.md`)

Synthetic bonds (seed 42) at N = 1k, 10k, 100k: schedule-build time, batch price-from-yield throughput, batch yield-from-price throughput, scalar single-bond latency p50/p95/p99 over 10k calls, vectorised-vs-scalar speed-up. Record CPU, OS, Python and NumPy versions. Report measured numbers only.

---

## 13. Reproducibility and the one-command run

- Dockerfile: exact-patch pinned `python:3.12.x-slim` base, `uv` at a pinned version, `uv sync --frozen` (include dev deps so tests run in the container), non-root user, no network needed at runtime.
- `make run` → build the image and price the sample data with a printed summary, in under 3 minutes on a laptop.
- `make test`, `make bench`, and `make price BONDS=... QUOTES=... [CURVE=...]` for evaluators' own files.

---

## 14. Stretch goals (only after everything above is green)

- S1 Ex-coupon (record-date) period: settlement inside it → buyer does not receive the next coupon and AI is negative (QuantLib's exCouponPeriod gives parity).
- S2 Demand-side elasticity: log-log regression of volume on price from trade data, with a confidence interval.
- S3 Bootstrapping a zero curve from par yields.

---

## 15. Assumptions to state in SUBMISSION.md

Curve time is ACT/365F from settlement; zero-coupon yields compound annually; accrual uses unadjusted dates except the PRECEDING-maturity exception; the holiday calendar is illustrative; settlement date is supplied per quote; Z-spread is a parallel shift of the continuously compounded zero curve.

---

## 16. Service and UI layers

Layered architecture: **core engine (`src/bondengine/`) → FastAPI service (`src/bondengine_api/`) → Streamlit UI**.

- **Strict separation of concerns:** `src/bondengine/` stays unmodified and must never import `fastapi` or `streamlit`. The API and UI layers never re-implement financial math or convention lists; all calculations, validations, and enum values come from `bondengine`. The UI never performs financial arithmetic locally—it only calls the FastAPI endpoints and renders the returned values.
- **Packaging & dependency isolation:** `fastapi`, `uvicorn`, and `httpx` live in a pinned `app` dependency group in `pyproject.toml` and `uv.lock`. `make run` remains core-only and unchanged; `make test` syncs all dependency groups (`uv sync --frozen --all-groups`) and runs the full test suite; `make api` runs `uvicorn` on `127.0.0.1:8000`.
- **Service design (`src/bondengine_api/`):**
  - `main.py` (app factory with request-ID / bond-count / elapsed-ms logging middleware and OpenAPI `/docs`), `routes.py`, `schemas.py`, `errors.py`, `settings.py` (env-configurable limits such as `BONDENGINE_MAX_BONDS`, default `100_000`).
  - Endpoints: `GET /health`, `GET /conventions`, `POST /price`, `POST /price/csv`, `POST /schedule`, `POST /price-yield` (61-point curve from `-300 bp` to `+300 bp` with dirty price and duration tangent `P0 - D_mod * P0 * (y - y0)`).
  - CPU-bound pricing endpoints are synchronous `def` routes so FastAPI executes them in its worker threadpool without blocking the event loop.
  - Typed error mapping: domain/validation errors (`TermSheetError`, `MarketDataError`, `ConvergenceError`, Pydantic `ValidationError`) map to HTTP `422` with clear error details; requests exceeding `max_bonds` return HTTP `413`; malformed rows inside batch `/price` or `/price/csv` return as per-bond `status = ERROR` rows without failing the request.
