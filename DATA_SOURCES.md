# Data sources and redistribution

The four simulation studies and the centered-prior application use synthetic
data generated from fixed seeds. Their compact paper-scale result tables are
included under `data/`.

The rolling-finance application used adjusted daily closes for SPY, EFA, IEF,
and GLD requested from 2006-01-03 through the end-exclusive date 2026-01-01.
The original cache contained 5,031 observations and had SHA-256 digest
`5a42c3f5199d4b30e87bef55c16aff660d99a8ae209a92a6381a255932bedc46`.
It was obtained with `yfinance` 0.2.66 using `auto_adjust=True` and
`threads=False`.

The raw adjusted-close file is deliberately not redistributed here. The
`yfinance` documentation says that downloaded Yahoo Finance data are intended
for personal use and directs users to Yahoo's terms for their rights in the
data. This repository instead includes derived numerical summaries and a
deterministic synthetic panel for offline testing.

To request a fresh local cache, install `requirements-online.txt` and run:

```sh
python scripts/download_finance_data.py --outdir data/local/finance
```

Users are responsible for reviewing the applicable terms before downloading,
using, or redistributing market data:

- https://ranaroussi.github.io/yfinance/index.html
- https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html
