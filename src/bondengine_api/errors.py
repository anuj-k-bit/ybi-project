"""Mapping between bondengine domain exceptions and HTTP error responses (SPEC §16)."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from bondengine.errors import (
    BondEngineError,
    ConvergenceError,
    MarketDataError,
    TermSheetError,
)


class PayloadTooLargeError(Exception):
    """Raised when a request exceeds the configured ``max_bonds`` limit (HTTP 413)."""


def register_exception_handlers(app: FastAPI) -> None:
    """Register HTTP status mappers for core domain errors and validation failures."""

    @app.exception_handler(PayloadTooLargeError)
    async def _handle_payload_too_large(
        _request: Request, exc: PayloadTooLargeError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=413,
            content={"detail": str(exc), "error_type": "PayloadTooLargeError"},
        )

    @app.exception_handler(TermSheetError)
    async def _handle_term_sheet_error(
        _request: Request, exc: TermSheetError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": str(exc), "error_type": "TermSheetError"},
        )

    @app.exception_handler(MarketDataError)
    async def _handle_market_data_error(
        _request: Request, exc: MarketDataError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": str(exc), "error_type": "MarketDataError"},
        )

    @app.exception_handler(ConvergenceError)
    async def _handle_convergence_error(
        _request: Request, exc: ConvergenceError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": str(exc), "error_type": "ConvergenceError"},
        )

    @app.exception_handler(BondEngineError)
    async def _handle_bond_engine_error(
        _request: Request, exc: BondEngineError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": str(exc), "error_type": type(exc).__name__},
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_request_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": str(exc), "error_type": "RequestValidationError"},
        )

    @app.exception_handler(ValidationError)
    async def _handle_pydantic_validation_error(
        _request: Request, exc: ValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": str(exc), "error_type": "ValidationError"},
        )
