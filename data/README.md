# Archived numerical results

This directory contains compact paper-scale result tables used by the public
notebooks. It intentionally excludes logs, duplicate figure formats, temporary
files, LaTeX sources, and individual Markov-chain archives.

## Simulations

- `sim1_results.csv`: 1,000 exact two-dimensional validation replications.
- `sim2_results.csv`: normalizing-constant grid, including retained failures.
- `sim3_laplace_results.csv`: broad likelihood-versus-Frechet grid.
- `sim3_importance_results.csv`: smaller importance-normalizer grid.
- `sim4_results.csv`: sampler comparison grid.
- Matching JSON files record the paper-scale settings.

The simulation tables retain 105 failed stress-cell rows rather than silently
dropping them. Notebook summaries display the failure accounting before using
completed replications.

## Applications

The finance directory contains derived window diagnostics, model summaries,
and held-out scores, but not the underlying Yahoo Finance price cache. See
`../DATA_SOURCES.md` for provenance and the reason for this separation.

The prior directory contains replication summaries, corrected strict-lower-
triangle coverage, chain diagnostics, and prior summaries. The public notebook
replaces the historical coverage column with `corrected_coverage.csv` before
reporting coverage.
