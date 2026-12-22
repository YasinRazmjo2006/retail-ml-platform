"""Smoke tests for package metadata."""

from retail_intel import __version__


def test_version_is_string() -> None:
    assert isinstance(__version__, str)


def test_version_format() -> None:
    parts = __version__.split('.')
    assert len(parts) == 3
    assert all(p.isdigit() for p in parts)
