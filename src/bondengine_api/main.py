"""FastAPI application factory with request logging and OpenAPI docs (SPEC §16)."""

from __future__ import annotations

import logging
import time
import uuid

from fastapi import FastAPI, Request, Response

from bondengine_api.errors import register_exception_handlers
from bondengine_api.routes import router
from bondengine_api.settings import Settings

logger = logging.getLogger("bondengine_api")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the BondEngine FastAPI application."""
    resolved = settings or Settings.from_env()
    logging.basicConfig(
        level=getattr(logging, resolved.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    app = FastAPI(
        title="BondEngine API",
        description="High-precision deterministic bond pricing and risk HTTP service.",
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )
    app.state.settings = resolved
    register_exception_handlers(app)
    app.include_router(router)

    @app.middleware("http")
    async def _request_logging_middleware(request: Request, call_next: object) -> Response:
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.state.request_id = req_id
        request.state.bond_count = 0
        t0 = time.perf_counter()
        response: Response = await call_next(request)  # type: ignore[operator]
        elapsed_ms = (time.perf_counter() - t0) * 1_000.0
        bond_count = getattr(request.state, "bond_count", 0)
        response.headers["X-Request-ID"] = req_id
        logger.info(
            "request_id=%s method=%s path=%s status=%d bond_count=%d elapsed_ms=%.2f",
            req_id,
            request.method,
            request.url.path,
            response.status_code,
            bond_count,
            elapsed_ms,
        )
        return response

    return app
