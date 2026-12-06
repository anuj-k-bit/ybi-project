"""Typed domain exceptions for the bond pricing engine (SPEC §0.5, §2)."""


class BondEngineError(Exception):
    """Base exception for all bond pricing engine domain errors."""


class TermSheetError(BondEngineError):
    """Raised when a bond term sheet violates schema or business validation rules."""


class MarketDataError(BondEngineError):
    """Raised when market data (quotes, zero curve, or holidays) is invalid."""


class ConvergenceError(BondEngineError):
    """Raised when yield or Z-spread root-finding fails or implies an out-of-range value."""
