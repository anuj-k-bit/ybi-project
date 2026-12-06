# Exact-patch pinned Python 3.12 slim base (SPEC §13)
FROM python:3.12.2-slim

# Pinned uv binary (exact match to project toolchain)
COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /uvx /usr/local/bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

# Non-root runtime user
RUN groupadd --system appuser && useradd --system --gid appuser --create-home appuser

WORKDIR /app

# Install frozen dependencies first for Docker layer caching
COPY --chown=appuser:appuser pyproject.toml uv.lock .python-version ./
COPY --chown=appuser:appuser src ./src
RUN uv sync --frozen --no-install-project

# Copy remaining project files (tests, sample data, benchmarks, docs)
COPY --chown=appuser:appuser . .
RUN uv sync --frozen --offline && mkdir -p /app/out && chown -R appuser:appuser /app

USER appuser

# Guarantee zero network calls at runtime
ENV UV_OFFLINE=1

CMD ["python", "-m", "bondengine", "price", "--bonds", "data/sample/bonds.csv", "--quotes", "data/sample/quotes.csv", "--curve", "data/sample/curve.csv", "--holidays", "data/sample/holidays.csv", "--out", "out/results.csv"]
