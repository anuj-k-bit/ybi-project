"""Entrypoint enabling ``python -m bondengine`` (SPEC §2, §10)."""

from __future__ import annotations

from bondengine.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
