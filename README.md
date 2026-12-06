# BondEngine — High-Precision Deterministic Bond Pricing & Risk Engine

## Quick Start (One Command)

Run the containerized build and price the sample portfolio offline (`--network=none`):

```bash
make run
```

Or run locally with pinned Python 3.12 via `uv`:

```bash
uv sync --frozen
uv run python -m bondengine price \
  --bonds data/sample/bonds.csv \
  --quotes data/sample/quotes.csv \
  --curve data/sample/curve.csv \
  --holidays data/sample/holidays.csv \
  --out out/results.csv
```

---

## Architecture

Layered design with one core pricing engine (`src/bondengine/`)—the CLI, FastAPI service, and Streamlit UI never implement financial maths. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for full component, data-flow, sequence, deployment, and 10× scaling details.

```mermaid
flowchart LR
    UI["Streamlit UI (src/bondengine_ui/)"] -->|"HTTP / JSON via httpx"| API["FastAPI Service (src/bondengine_api/)"]
    API -->|"Python imports"| CORE["Core Engine (src/bondengine/)"]
    CLI["CLI (src/bondengine/cli.py)"] -->|"Python imports"| CORE
```

---

## Architecture & Execution Flow

```mermaid
flowchart LR
    CSV["Inputs: bonds.csv, quotes.csv, curve.csv, holidays.csv"] --> IO["io.py + models.py (Frozen Pydantic v2 validation & per-row error collection)"]
    IO -->|"Valid TermSheets + Holidays"| SCHED["schedule.py + daycount.py + calendar.py (Static ScheduleCache)"]
    IO -->|"Valid Quotes + ZeroCurve"| PACK["batch.py (Packed NumPy float64 arrays)"]
    SCHED --> PACK
    PACK -->|"Vectorised Engine (np.add.reduceat + masked Newton)"| OUT["io.py write_results (Sorted deterministic results.csv)"]
    IO -->|"Malformed rows"| OUT
    SCHED --> SCALAR["pricer.py + solver.py + risk.py + curve.py (Scalar Reference Oracle)"]
```

- **Static / dynamic separation (`batch.py`):** Cash-flow schedules depend only on static term sheets and holiday sets; they are built once into `ScheduleCache`. Market quotes and curves pack remaining flows (`payment_date > settlement_date`) into contiguous `float64` NumPy arrays aggregated via `np.add.reduceat`.
- **Precision & determinism:** `float64` throughout, `math.fsum` in the scalar reference path, safeguarded Newton–Raphson with bisection fallback (`|residual| <= 1e-10` per 100 face and `|dx| <= 1e-12`), deterministic sorting by `(bond_id, settlement_date)`, and fixed `%.10f` output formatting.

---

## Input & Output Schemas

### 1. `bonds.csv` (one row per bond)

| Field | Rules |
|---|---|
| `bond_id` | unique, non-empty string |
| `face` | float `> 0`, finite |
| `coupon_rate` | annual decimal (e.g. `0.0895` = 8.95%), `>= 0`; must be `0` when `frequency = 0` |
| `frequency` | integer in `{0, 1, 2, 4, 12}` (`0` = zero-coupon) |
| `issue_date`, `maturity_date` | ISO `YYYY-MM-DD`, `issue_date < maturity_date` |
| `first_coupon_date` | optional ISO date; `issue < first_coupon <= maturity`, on backward grid |
| `day_count` | `ACT/360`, `ACT/365F`, `30/360`, `30E/360`, `ACT/ACT-ISDA`, `ACT/ACT-ICMA`, `ACT/ACT-SEBI` |
| `coupon_bdc`, `maturity_bdc` | `UNADJUSTED`, `FOLLOWING`, `MODIFIED_FOLLOWING`, `PRECEDING` (default `FOLLOWING`) |
| `end_of_month` | `true` / `false` (default `false`) |
| `calendar` | holiday-set name from `holidays.csv` (weekends always non-business) |
| `redemption` | `%` of face repaid at maturity (default `100`, `> 0`) |

Example:
```csv
bond_id,face,coupon_rate,frequency,issue_date,maturity_date,first_coupon_date,day_count,coupon_bdc,maturity_bdc,end_of_month,calendar,redemption
BOND_01,1000,0.065,2,2024-01-15,2029-01-15,,ACT/ACT-ICMA,FOLLOWING,FOLLOWING,false,IN_NSE,100
```

### 2. `quotes.csv`
Columns: `bond_id,settlement_date,quote_type,quote_value` where `quote_type` ∈ `{YIELD, CLEAN_PRICE}`, `settlement_date` ∈ `[issue_date, final_payment_date)`, yield is annual decimal, and clean price is per 100 face (`> 0`).

```csv
bond_id,settlement_date,quote_type,quote_value
BOND_01,2026-07-15,YIELD,0.068
```

### 3. `curve.csv` (optional)
Columns: `tenor_years,zero_rate` — continuously compounded zero rates, `>= 2` points, strictly increasing positive tenors.

```csv
tenor_years,zero_rate
0.25,0.0520
0.50,0.0545
```

### 4. `holidays.csv` (optional)
Columns: `calendar,date`. **Note:** `data/sample/holidays.csv` is an **illustrative** calendar for testing and demonstration only, not an official exchange calendar.

```csv
calendar,date
IN_NSE,2026-01-26
```

### 5. `results.csv` (output)
Sorted by `(bond_id, settlement_date)` with `%.10f` float formatting:
`bond_id, settlement_date, status, error, clean_price, dirty_price, accrued_interest, ytm, macaulay_duration, modified_duration, dv01_per_100, convexity, elasticity_gross_yield, z_spread_bp, curve_clean_price, n_cashflows`

---

## Running on New Data

```bash
make price BONDS=path/to/bonds.csv QUOTES=path/to/quotes.csv CURVE=path/to/curve.csv HOLIDAYS=path/to/holidays.csv OUT=out/results.csv
```

Additional CLI subcommands:

```bash
# Inspect a single bond's cash-flow schedule
uv run python -m bondengine schedule --bonds data/sample/bonds.csv --bond-id BOND_02 --holidays data/sample/holidays.csv

# Generate a deterministic synthetic dataset
uv run python -m bondengine generate --n 100000 --seed 42 --out data/stress/
```

---

## Web app

```mermaid
flowchart LR
    UI["Streamlit UI (src/bondengine_ui/) — no local math, st.cache_data"] -->|"HTTP / JSON via httpx (API_URL)"| API["FastAPI Service (src/bondengine_api/) — threadpool routes, /docs, 413/422 errors"]
    API -->|"Validates & prices"| CORE["Core Engine (src/bondengine/) — Pydantic models, schedules, NumPy batch pricer"]
```

With `make` (run `make app` to launch both and stop both on `Ctrl+C`):

```bash
make app    # Starts FastAPI on 127.0.0.1:8000 and Streamlit on 127.0.0.1:8501
make api    # Starts FastAPI backend only on 127.0.0.1:8000 (/docs)
make ui     # Starts Streamlit UI only on 127.0.0.1:8501
```

Without `make` (two terminals):

```bash
# Terminal 1 — FastAPI backend (syncs app group and serves Swagger UI at http://127.0.0.1:8000/docs)
uv run --group app uvicorn bondengine_api.main:create_app --factory --host 127.0.0.1 --port 8000

# Terminal 2 — Streamlit frontend (opens at http://127.0.0.1:8501)
uv run --group app streamlit run src/bondengine_ui/app.py --server.address 127.0.0.1 --server.port 8501
```

---

## Testing & Benchmarks

```bash
make test    # Runs `uv sync --frozen --all-groups && uv run --all-groups pytest -q` (core, FastAPI, Streamlit UI)
make bench   # Runs `uv run python benchmarks/bench.py` and writes benchmarks/results.md
```

---

## Key Assumptions (SPEC §15)

1. **Curve time:** Always `ACT/365F` from settlement date (`t = days(S, P) / 365`), independent of the bond's accrual day-count convention.
2. **Zero-coupon compounding:** Zero-coupon bonds (`frequency = 0`) use annual compounding (`f = 1`) for yield and risk measures, with reference period `[P_final - 1 year, P_final)`.
3. **Accrual & PRECEDING maturity exception:** Coupon accrual dates remain unadjusted (SEBI rule), except when `maturity_bdc = PRECEDING` moves redemption earlier—the final accrual then ends on the actual redemption date.
4. **Holiday calendar:** `data/sample/holidays.csv` is illustrative, not an official exchange calendar; Saturdays and Sundays are always non-business days.
5. **Settlement date:** Supplied per quote row; cash flows with `payment_date > settlement_date` are remaining flows.
6. **Z-spread:** Defined as a constant parallel shift `s` added to the continuously compounded zero curve `z(t)`.
