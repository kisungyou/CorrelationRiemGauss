#!/usr/bin/env python3
"""Fetch and cache fixed-date adjusted-close data for Application 1.

The script deliberately writes an immutable CSV and companion metadata JSON.
Subsequent runs reuse the cache unless ``--refresh`` is supplied.  This keeps
the empirical application reproducible even though the upstream vendor may
revise its historical data.  ``--synthetic`` is an offline test mode; it has
the same output schema as the downloaded data and never contacts a service.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_TICKERS = ("SPY", "EFA", "IEF", "GLD")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def synthetic_prices(tickers: list[str], start: str, end: str, seed: int) -> pd.DataFrame:
    """Generate a fixed, two-regime correlated-price panel for offline tests."""
    # Match the end-exclusive convention of the market-data API.
    dates = pd.bdate_range(start, end, inclusive="left")
    if len(dates) < 200:
        raise ValueError("Synthetic range must contain at least 200 business days.")
    p = len(tickers)
    if p != 4:
        raise ValueError("Offline synthetic mode is defined for four assets only.")
    calm = np.array([[1.00, .58, -.12, .08], [.58, 1.00, -.18, .11],
                     [-.12, -.18, 1.00, -.05], [.08, .11, -.05, 1.00]])
    stress = np.array([[1.00, .84, -.42, .28], [.84, 1.00, -.37, .22],
                       [-.42, -.37, 1.00, -.15], [.28, .22, -.15, 1.00]])
    vol = np.array([.011, .012, .006, .010])
    rng = np.random.default_rng(seed)
    split = len(dates) // 2
    eps = np.empty((len(dates), p))
    eps[:split] = rng.multivariate_normal(np.zeros(p), calm, size=split)
    eps[split:] = rng.multivariate_normal(np.zeros(p), stress, size=len(dates) - split)
    returns = .0002 + eps * vol
    prices = 100.0 * np.exp(np.cumsum(returns, axis=0))
    frame = pd.DataFrame(prices, columns=tickers, index=dates)
    frame.index.name = "Date"
    return frame


def download_adjusted_close(
    tickers: list[str],
    start: str,
    end: str,
    retries: int,
    timeout: float,
) -> tuple[pd.DataFrame, str]:
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - depends on optional package
        raise SystemExit(
            "Automatic download requires yfinance. Install it with `pip install yfinance`, "
            "or use --synthetic for an offline pipeline test."
        ) from exc
    raw = None
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            raw = yf.download(
                tickers=tickers,
                start=start,
                end=end,
                auto_adjust=True,
                actions=False,
                progress=False,
                threads=False,
                group_by="column",
                keepna=False,
                timeout=timeout,
            )
            if raw is not None and not raw.empty:
                break
            raise RuntimeError("the download returned no rows")
        except Exception as exc:  # pragma: no cover - requires a network failure
            last_error = exc
            if attempt + 1 < retries:
                delay = min(2 ** attempt, 8)
                print(f"Download attempt {attempt + 1} failed ({exc}); retrying in {delay}s.")
                time.sleep(delay)
    if raw is None or raw.empty:
        raise RuntimeError(
            f"Market download failed after {retries} attempts. "
            "Check the connection, ticker availability, or upstream rate limits."
        ) from last_error
    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" not in raw.columns.get_level_values(0):
            raise RuntimeError("Downloaded data do not contain adjusted Close prices.")
        prices = raw["Close"].copy()
    else:
        prices = raw[["Close"]].copy()
        prices.columns = tickers
    prices = prices.reindex(columns=tickers).dropna(how="any")
    if len(prices) < 100:
        raise RuntimeError("Fewer than 100 complete aligned price rows were downloaded.")
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices.index.name = "Date"
    return prices, getattr(yf, "__version__", "unknown")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", default="data/local/finance")
    parser.add_argument("--tickers", default=",".join(DEFAULT_TICKERS))
    parser.add_argument("--start", default="2006-01-03")
    parser.add_argument("--end", default="2026-01-01",
                        help="End-exclusive date passed to yfinance; default includes 2025-12-31.")
    parser.add_argument("--refresh", action="store_true", help="Replace an existing cached panel.")
    parser.add_argument("--synthetic", action="store_true", help="Create an offline test panel instead of downloading.")
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()
    if args.retries < 1 or args.timeout <= 0:
        raise SystemExit("--retries must be positive and --timeout must be greater than zero.")

    tickers = [item.strip().upper() for item in args.tickers.split(",") if item.strip()]
    if len(tickers) != 4 or len(set(tickers)) != 4:
        raise SystemExit("Application 1 requires exactly four distinct tickers.")
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / "adjusted_close.csv"
    metadata_path = outdir / "adjusted_close_metadata.json"

    if csv_path.exists() and not args.refresh:
        if not metadata_path.exists():
            raise SystemExit("Cached prices lack metadata. Use --refresh to recreate an audited cache.")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        checks = {
            "tickers": metadata.get("tickers") == tickers,
            "requested_start": metadata.get("requested_start") == args.start,
            "requested_end": metadata.get("requested_end") == args.end,
            "synthetic_mode": bool(metadata.get("synthetic")) == bool(args.synthetic),
            "synthetic_seed": (not args.synthetic) or metadata.get("synthetic_seed") == int(args.seed),
            "sha256": metadata.get("sha256") == sha256(csv_path),
        }
        if not all(checks.values()):
            failed = ", ".join(key for key, value in checks.items() if not value)
            raise SystemExit(f"Cached prices do not match this request ({failed}). Use --refresh to replace them.")
        print(f"Using verified cached data: {csv_path}")
        return

    if args.synthetic:
        prices = synthetic_prices(tickers, args.start, args.end, args.seed)
        source = "deterministic synthetic two-regime panel"
        yfinance_version = None
    else:
        prices, yfinance_version = download_adjusted_close(
            tickers, args.start, args.end, retries=args.retries, timeout=args.timeout,
        )
        source = "Yahoo Finance via yfinance; auto_adjust=True"

    prices.to_csv(csv_path, float_format="%.12g")
    metadata = {
        "application": "Application 1: rolling financial correlation matrices",
        "source": source,
        "tickers": tickers,
        "requested_start": args.start,
        "requested_end": args.end,
        "observed_start": str(prices.index.min().date()),
        "observed_end": str(prices.index.max().date()),
        "n_rows": int(len(prices)),
        "columns": list(prices.columns),
        "synthetic": bool(args.synthetic),
        "synthetic_seed": int(args.seed) if args.synthetic else None,
        "yfinance_version": yfinance_version,
        "download_retries": int(args.retries),
        "download_timeout_seconds": float(args.timeout),
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
        "sha256": sha256(csv_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {csv_path}")
    print(f"Wrote {metadata_path}")


if __name__ == "__main__":
    main()
