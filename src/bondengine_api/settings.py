"""Environment-configurable settings for the BondEngine FastAPI service (SPEC §16)."""

from __future__ import annotations

import os

from pydantic import BaseModel, ConfigDict, Field


class Settings(BaseModel):
    """Runtime configuration for ``bondengine_api``."""

    model_config = ConfigDict(frozen=True)

    max_bonds: int = Field(default=100_000, ge=1)
    log_level: str = Field(default="INFO")

    @classmethod
    def from_env(cls) -> Settings:
        """Load settings from ``BONDENGINE_*`` environment variables."""
        raw_max = os.getenv("BONDENGINE_MAX_BONDS", "100000")
        raw_log = os.getenv("BONDENGINE_LOG_LEVEL", "INFO")
        return cls(max_bonds=int(raw_max), log_level=raw_log.upper())
