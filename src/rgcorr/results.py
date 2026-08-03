"""Portable access to the checked-in paper-scale result tables."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def find_repo_root(start: str | Path | None = None) -> Path:
    """Find the repository root from either the root or ``notebooks/``."""
    here = Path.cwd() if start is None else Path(start)
    here = here.expanduser().resolve()
    for candidate in (here, *here.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "data").is_dir():
            return candidate
    raise FileNotFoundError("Could not locate the repository root containing pyproject.toml and data/.")


def data_path(*parts: str, root: str | Path | None = None) -> Path:
    """Return a path below the repository's tracked ``data`` directory."""
    return find_repo_root(root) / "data" / Path(*parts)


def load_csv(*parts: str, root: str | Path | None = None, **kwargs) -> pd.DataFrame:
    """Load one of the archived CSV tables."""
    return pd.read_csv(data_path(*parts, root=root), **kwargs)
