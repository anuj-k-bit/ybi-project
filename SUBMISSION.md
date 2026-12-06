# SUBMISSION.md

> [!NOTE]
> Yubi template placeholders marked `TODO` await the official header fields and section 1–2 / 4–8 headings. Hard limit: 800 words (`SPEC.md`).

- **Header Block:** `TODO` (Candidate details, repository link, problem ID)
- **1. Problem & Approach:** `TODO`
- **2. System Architecture:** `TODO`

## 3. User Interface Design

The web layer strictly separates presentation from pricing math (`bondengine`). `src/bondengine_api/` exposes synchronous FastAPI endpoints (`/health`, `/conventions`, `/price`, `/price/csv`, `/schedule`, `/price-yield`) in worker threads, mapping domain errors to HTTP `422`/`413` with Swagger docs at `/docs`. `src/bondengine_ui/` provides a 4-page Streamlit app (Bond Calculator, Portfolio Pricing, Schedule Explorer, About) communicating solely via `httpx` with `st.cache_data` response caching, Altair price-yield charts, and offline API guards.

- **4. Mathematical & Financial Model:** `TODO` — See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete system architecture, dependency boundaries, design trade-offs, and 10× scaling analysis.
- **5. Verification, Invariants & Parity:** `TODO`
- **6. Performance & Benchmarks:** `TODO`
- **7. Trade-offs & 10x Scale Bottlenecks:** `TODO`
- **8. Conclusion & Future Work:** `TODO`
