"""Shared helper for pytest tests that require the competition data pack."""

from __future__ import annotations

from pathlib import Path

import pytest

import data as data_mod


def resolve_pack_or_skip() -> Path:
    """Resolve the competition pack via data.resolve_data_dir(), or skip the test."""
    try:
        return data_mod.resolve_data_dir()
    except FileNotFoundError as exc:
        pytest.skip(f"Competition pack CSVs not found by data.resolve_data_dir(): {exc}")
