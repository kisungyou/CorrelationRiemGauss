# Riemannian Gaussian models for correlation matrices

This repository provides a notebook-first companion to *Exact Likelihood and
Sampling for Riemannian Gaussian Distributions on Correlation Matrices*. It
contains the released quotient-affine implementation, compact paper-scale
result tables, and executable examples for the four simulations and two
applications.

The public release is intentionally smaller than the research workspace. It
does not include manuscript sources, build files, logs, duplicate figure
formats, or thousands of individual Markov-chain archives.

## Quick start

Use Python 3.10 or newer:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[notebooks]"
jupyter lab
```

Open the notebooks in numerical order. Each notebook finds the repository root
whether Jupyter starts here or inside `notebooks/`.

## Notebook map

| Notebook | Manuscript study |
|---|---|
| `00_quickstart.ipynb` | Geometry, chart, distance, normalizer, and sampling API |
| `01_exact_p2_validation.ipynb` | Simulation 1: exact two-dimensional validation |
| `02_normalizing_constant.ipynb` | Simulation 2: normalizing-constant computation |
| `03_likelihood_vs_frechet.ipynb` | Simulation 3: normalized likelihood versus Frechet estimation |
| `04_sampler_comparison.ipynb` | Simulation 4: sampler performance |
| `05_financial_application.ipynb` | Application 1: rolling financial correlations |
| `06_centered_prior_application.ipynb` | Application 2: QA and LKJ prior comparison |
| `99_reproducibility_audit.ipynb` | Row counts, failures, configurations, and deterministic checks |

The notebooks distinguish two kinds of output:

- **Fresh quick runs** exercise the released implementation with deterministic
  seeds and small settings suitable for an interactive kernel.
- **Archived paper-scale results** reproduce the reported summaries without
  rerunning multi-hour or multi-day Monte Carlo grids.

The complete simulation pipeline took approximately nine days on eight worker
processes; the smoke suite took about 75 seconds. The two full applications
took about 37 minutes together. These runtimes are why the notebooks default
to quick runs plus archived paper-scale tables.

The release was executed end to end with Python 3.11.15, NumPy 2.3.5, SciPy
1.17.0, pandas 2.2.3, Matplotlib 3.10.8, nbclient 0.11.0, and nbformat 5.10.4.

## Package layout

- `src/rgcorr` contains the public model implementation and notebook helpers.
- `data` contains compact paper-scale results and sanitized configurations.
- `notebooks` contains the executable examples.
- `scripts/download_finance_data.py` provides the optional network-dependent
  market-data request.
- `tests` contains deterministic quotient-distance stability checks.

## Finance data

The repository does not redistribute the raw Yahoo Finance cache. The finance
notebook runs offline using derived paper results and a deterministic synthetic
panel. Exact market-data retrieval is optional:

```sh
python -m pip install -r requirements-online.txt
python scripts/download_finance_data.py --outdir data/local/finance
```

See `DATA_SOURCES.md` before downloading or redistributing market data.

## Numerical scope

Exact quotient distance and volume calculations are computationally demanding.
The released implementation targets correctness and reproducibility in small
to moderate dimensions. Near-boundary matrices can produce explicitly retained
numerical failures; the audit notebook reports them before completed-replicate
summaries are formed.

## Before publication

Add the final author list and article identifier to a citation file, and select
the code license before creating the public GitHub repository. These legal and
bibliographic choices are deliberately not guessed in this draft folder.
