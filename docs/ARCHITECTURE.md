# BondEngine Architecture

## 1. Overview

BondEngine is a deterministic fixed-income pricing and risk engine that converts bond term sheets, market quotes, optional zero curves, and holiday calendars into clean/dirty prices, accrued interest, yield to maturity, Z-spreads, and analytical risk measures (`D_mac`, `D_mod`, DV01, convexity, and gross-yield elasticity). Its central design principle is **one pricing engine**: all date arithmetic, schedule generation, root finding, and valuation live exclusively inside `src/bondengine/`. The CLI (`src/bondengine/cli.py`), FastAPI service (`src/bondengine_api/`), and Streamlit application (`src/bondengine_ui/`) are thin transport and presentation layers that perform zero financial mathematics. Every layer preserves deterministic `float64` computation and per-bond error isolation so malformed inputs never crash valid workloads.

---

## 2. Layered Component Diagram

```mermaid
flowchart TB
    subgraph UI["Presentation Layer (src/bondengine_ui/)"]
        APP["app.py (sidebar & routing)"]
        PAGES["pages_calculator.py, pages_portfolio.py, pages_schedule.py, pages_about.py"]
        CHARTS["charts.py (Altair & table styling)"]
        CLIENT["client.py (httpx + st.cache_data)"]
        RUNNER["runner.py (local API+UI supervisor)"]
        APP --> PAGES
        PAGES --> CHARTS
        PAGES --> CLIENT
        RUNNER --> APP
    end

    subgraph API["HTTP Service Layer (src/bondengine_api/)"]
        MAIN["main.py (create_app + request logging)"]
        ROUTES["routes.py (/health, /conventions, /price, /price/csv, /schedule, /price-yield)"]
        SCHEMAS["schemas.py (OpenAPI models & sample examples)"]
        APIERR["errors.py (413 / 422 HTTP mapping)"]
        SETTINGS["settings.py (BONDENGINE_MAX_BONDS)"]
        MAIN --> ROUTES
        MAIN --> APIERR
        MAIN --> SETTINGS
        ROUTES --> SCHEMAS
    end

    subgraph CLI_PKG["CLI Entrypoint"]
        MAINMOD["__main__.py"]
        CLI["cli.py (price, generate, schedule)"]
        MAINMOD --> CLI
    end

    subgraph CORE["Core Pricing Engine (src/bondengine/)"]
        ERRORS["errors.py (TermSheetError, MarketDataError, ConvergenceError)"]
        MODELS["models.py (Frozen Pydantic v2 models & enums)"]
        IO["io.py (CSV validation & deterministic results writer)"]
        CAL["calendar.py (weekends + holiday BDCs)"]
        DC["daycount.py (7 conventions)"]
        SCHED["schedule.py (cash-flow generation)"]
        CURVE["curve.py (linear zero interp & DF)"]
        SOLVER["solver.py (safeguarded Newton / bisection)"]
        RISK["risk.py (D_mac, D_mod, DV01, convexity, elasticity)"]
        PRICER["pricer.py (scalar reference engine)"]
        BATCH["batch.py (ScheduleCache + NumPy reduceat engine)"]
        GEN["generate.py (seeded synthetic workloads)"]

        MODELS --> ERRORS
        CAL --> MODELS
        DC --> MODELS
        DC --> ERRORS
        SCHED --> CAL
        SCHED --> DC
        SCHED --> MODELS
        CURVE --> DC
        CURVE --> MODELS
        SOLVER --> ERRORS
        RISK --> ERRORS
        PRICER --> SCHED
        PRICER --> CURVE
        PRICER --> SOLVER
        PRICER --> RISK
        BATCH --> SCHED
        BATCH --> PRICER
        IO --> CAL
        IO --> MODELS
        GEN --> MODELS
    end

    CLIENT -->|"HTTP / JSON via httpx"| MAIN
    ROUTES -->|"Python imports"| BATCH
    ROUTES -->|"Python imports"| PRICER
    ROUTES -->|"Python imports"| SCHED
    ROUTES -->|"Python imports"| IO
    SCHEMAS -->|"Reuses models"| MODELS
    APIERR -->|"Maps exceptions"| ERRORS
    CLI --> BATCH
    CLI --> IO
    CLI --> SCHED
    CLI --> GEN
```

**Allowed dependency direction:** `bondengine_ui` → (HTTP only) → `bondengine_api` → `bondengine`, and `cli.py` → `bondengine`. Reverse imports and `bondengine_ui` → `bondengine` imports are strictly forbidden.

---

## 3. Pricing Data Flow

```mermaid
flowchart LR
    subgraph STATIC["Static Path (Built Once per Term Sheet)"]
        IN_B["bonds.csv / JSON + holidays.csv"] --> VAL_B["models.py TermSheet validation (io.py / routes.py)"]
        VAL_B -->|"Valid bonds"| S_GEN["schedule.py + daycount.py + calendar.py"]
        S_GEN --> CACHE["batch.py ScheduleCache (keyed by term-sheet + holiday tuple)"]
    end

    subgraph DYNAMIC["Dynamic Path (Re-run per Market Update)"]
        IN_Q["quotes.csv / JSON + optional curve.csv"] --> VAL_Q["models.py Quote & ZeroCurve validation"]
        CACHE --> PACK["batch.py _pack_valid_quotes (remaining flows payment_date > S -> flat float64 arrays)"]
        VAL_Q --> PACK
        PACK --> KERNEL["batch.py _price_packed_batch (np.add.reduceat segmented sums)"]
        KERNEL --> SOLVE["_vectorised_safeguarded_newton (YTM & Z-spread with per-bond masks)"]
        SOLVE --> RSK["Analytic risk measures (D_mac, D_mod, DV01, convexity, elasticity)"]
    end

    VAL_B -->|"RowError / TermSheetError"| ERR_MERGE["Per-bond status=ERROR rows"]
    VAL_Q -->|"MarketDataError"| ERR_MERGE
    SOLVE -->|"ConvergenceError"| ERR_MERGE
    RSK --> OUT["io.py write_results (sorted CSV %.10f) / PriceResponse JSON"]
    ERR_MERGE --> OUT
```

---

## 4. Request Sequence (`/price` via Streamlit & FastAPI)

```mermaid
sequenceDiagram
    actor User
    participant UI as "Streamlit UI (src/bondengine_ui/)"
    participant API as "FastAPI /price (src/bondengine_api/routes.py)"
    participant Engine as "Core Batch Engine (src/bondengine/batch.py)"

    User->>UI: "Check API health or submit portfolio"
    alt "API is sleeping or unreachable"
        UI->>API: "GET /health (timeout 2s)"
        API-->>UI: "httpx.RequestError -> ApiConnectionError"
        UI-->>User: "Sidebar: API Offline; page banner: Start the API with make api"
    else "API is online"
        UI->>API: "POST /price {bonds, quotes, curve?, holidays?}"
        Note over API: "main.py middleware assigns X-Request-ID & times request"
        alt "Bond/quote count > settings.max_bonds"
            API-->>UI: "413 PayloadTooLargeError"
        else "Within max_bonds limit"
            API->>API: "Validate each bond & quote; isolate malformed rows"
            API->>Engine: "build_schedule_cache(valid_bonds, holidays)"
            API->>Engine: "price_batch(valid_bonds, valid_quotes, curve, holidays, cache)"
            Engine-->>API: "PricingResult tuple (OK rows + ConvergenceError/MarketDataError ERROR rows)"
            API-->>UI: "200 OK PriceResponse {results sorted by bond_id, summary}"
            UI-->>User: "Render summary metrics, status=ERROR highlights, & downloadable results.csv"
        end
    end
```

---

## 5. Deployment Diagram

```mermaid
flowchart LR
    REPO["GitHub Repository (target remote)"] -->|"Target CI: make run + make test"| CI["GitHub Actions CI (Docker build + uv sync --frozen --all-groups + pytest)"]
    REPO -->|"Target PaaS Deploy"| RENDER_API["Render Web Service: bondengine-api (uvicorn)"]
    REPO -->|"Target PaaS Deploy"| RENDER_UI["Render Web Service: bondengine-ui (streamlit)"]
    BROWSER["User Browser"] -->|"HTTPS"| RENDER_UI
    RENDER_UI -->|"API_URL (HTTPS)"| RENDER_API

    EVAL["Evaluator Laptop (Independent of Render)"] -->|"make run (local)"| DOCKER["Dockerfile (python:3.12.2-slim + uv:0.13.12 + --network=none)"]
```

> [!NOTE]
> Evaluators run `make run` locally using [Dockerfile](../Dockerfile) and [Makefile](../Makefile), completely independent of Render. The GitHub Actions and Render nodes represent the target cloud deployment topology (not currently committed under `.github/workflows/` in this local repository).

---

## 6. Dependency Rules

| Package / Directory | Allowed Imports | Forbidden Imports | Enforced By |
|---|---|---|---|
| `src/bondengine/` | Python stdlib, `numpy`, `pydantic` | `fastapi`, `uvicorn`, `httpx`, `streamlit`, `bondengine_api`, `bondengine_ui`, `QuantLib` | `tests/test_api.py::test_core_engine_never_imports_fastapi_or_streamlit` |
| `src/bondengine_api/` | Python stdlib, `fastapi`, `pydantic`, `bondengine` | `streamlit`, `bondengine_ui`, `QuantLib` | Module separation & `app` dependency group |
| `src/bondengine_ui/` | Python stdlib, `httpx`, `streamlit`, `altair`, `pandas` | `bondengine`, `bondengine_api`, `fastapi`, `QuantLib` | `tests/test_ui.py::test_ui_never_imports_bondengine` |
| `tests/` | `pytest`, `hypothesis`, `QuantLib`, `fastapi.testclient`, `httpx`, `streamlit.testing.v1`, all `src/` packages | — | `make test` (`uv sync --frozen --all-groups`) |

---

## 7. Key Design Decisions

| Decision | Why | Trade-off |
|---|---|---|
| **Static / dynamic split with `ScheduleCache`** | Schedules depend only on static term sheets and holidays (`batch.py`); market ticks only change quotes and curves. | Extra memory to retain cached `CashFlow` tuples across ticks (`~12–43 s` one-time build for `100k` bonds). |
| **Flat NumPy arrays with `np.add.reduceat`** | Contiguous `float64` arrays eliminate per-bond Python loops during discounting and Newton iterations (`588k+` bonds/s kernel price-from-yield). | Requires an initial Python packing pass (`_pack_valid_quotes`) before C-level vector execution. |
| **`float64` + `math.fsum` instead of `Decimal`** | `Decimal` cannot be vectorised in NumPy and is orders of magnitude slower; `float64` + `math.fsum` meets `< 1e-10` accuracy verified against QuantLib. | Subject to IEEE-754 ULP limits on extreme synthetic prices (`~1e12+`), handled via `x_tol` + bracket guards. |
| **Stepwise discount times (`tau_k`)** | `tau_k = DCF(A_k, P_k) - DCF(A_k, P_{k-1})` matches QuantLib `CashFlows::npv` across all conventions including `30/360` reversed pairs (`~1e-13`–`1e-14`). | Slightly more complex time-grid setup than naive `DCF(S, P_k)`. |
| **Accrual on unadjusted dates (SEBI rule)** | SEBI circular CIR/IMD/DF-1/122/2016 keeps accrual boundaries unadjusted when holidays shift payment dates (with the §5 `PRECEDING`-maturity exception). | Requires an explicit-date QuantLib oracle schedule when `maturity_bdc = PRECEDING` shifts a weekend/holiday maturity. |
| **Safeguarded Newton / bisection solver** | Analytic derivative gives quadratic convergence while bracketing (`[-0.99*f, 10.0]` overflow-clamped) + bisection fallback guarantees convergence on monotone bond prices. | Up to `100` iterations on near-vertical edge brackets vs unconstrained Newton. |
| **Per-bond error isolation** | `io.py`, `batch.py`, and `routes.py` capture invalid rows as `status=ERROR` records instead of aborting an entire portfolio batch. | Callers must inspect `status` / `summary.rejected` rather than relying on exceptions for partial-batch failures. |
| **Plain `def` endpoints for pricing routes** | CPU-bound NumPy/Pydantic work in `routes.py` runs in FastAPI's worker threadpool without blocking the asyncio event loop. | Limited by Python GIL for pure-Python packing; true multi-core scaling requires multiple `uvicorn` worker processes. |
| **UI never does financial maths** | Guarantees 100% numeric consistency across CLI, API, and UI (`src/bondengine_ui/` only displays API outputs and unit-converts `%` form inputs). | Requires an active FastAPI backend; mitigated by offline `"Start the API with make api"` guards on every page. |
| **Exact `uv.lock` alongside `Dockerfile`** | Reproducible local runs (`uv sync --frozen`) on Windows/macOS/Linux without requiring Docker, while `Dockerfile` consumes the exact same `uv.lock`. | Requires maintaining pinned `==` entries in `pyproject.toml` and regenerating `uv.lock` on upgrades. |

---

## 8. Scaling at 10× (`N = 1,000,000` Bonds)

Measured baseline from [benchmarks/results.md](../benchmarks/results.md) (`seed=42`, Windows 11, 16 logical cores, Python `3.12.2`, NumPy `2.5.5`, Pydantic `2.14.4`):
- **Scalar latency (10k calls):** `2,706.2 bonds/s` (`p50 = 168.1 us`, `p95 = 1,255.5 us`, `p99 = 2,626.4 us`).
- **At `N = 100,000` (`1,209,670` remaining flows):**
  - Schedule build (`build_schedule_cache`): `43.0765 s` (`2,321.5 bonds/s`).
  - Cached batch price-from-yield: `12,305.7 bonds/s` (`~8.13 s` end-to-end; pure NumPy kernel `588,682.7 bonds/s`, `~0.17 s`).
  - Cached batch yield-from-price: `11,182.3 bonds/s` (`~8.94 s` end-to-end; pure NumPy kernel `114,865.6 bonds/s`, `~0.87 s`).

At **10× scale (`N = 1,000,000` bonds, `~12.1M` remaining flows)**, the NumPy math kernel itself still finishes in `~1.7 s` (price-from-yield) to `~8.7 s` (yield-from-price), while three non-kernel bottlenecks dominate:
1. **Single-threaded schedule generation (`~431 s` extrapolated):** Pure-Python date loops and constructing `~12M` frozen Pydantic `CashFlow` instances dominate cold-start time.
   - *Remediation:* Parallelize `build_schedule_cache` across cores (`ProcessPoolExecutor` / worker pool) or emit compact tuple/NumPy struct arrays directly for `batch.py` without instantiating per-flow Pydantic objects on the hot path.
2. **Python packing & `PricingResult` materialisation (`~81–89 s` extrapolated) + single `uvicorn` worker:** Converting `1M` results into Python/JSON objects saturates one GIL-bound process and hits `BONDENGINE_MAX_BONDS` (`100,000`).
   - *Remediation:* Run multiple `uvicorn --workers` behind a reverse proxy, shard batches into `50k–100k` chunks, and keep `PackedMarketBatch` buffers persistent across market ticks.
3. **Row-wise CSV / JSON I/O:** Parsing and serializing `1M+` rows via `csv.DictReader` and JSON arrays creates large text-parsing and memory overhead.
   - *Remediation:* Support columnar binary I/O (Apache Arrow IPC / Parquet) for high-volume batch endpoints and CLI workloads.
