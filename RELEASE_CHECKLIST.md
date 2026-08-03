# Release checklist

- Add the final authors, article status, DOI or preprint URL, and preferred
  citation in `CITATION.cff`.
- Choose and add the code license after confirming ownership with all authors.
- Confirm that `data/local/` and any raw market-data cache remain untracked.
- Create the GitHub repository from this folder rather than from the full
  research workspace.
- Run all notebooks and `python tests/test_distance_stability.py` in a fresh
  environment.
- Tag the first public release and, if desired, archive that tag with a DOI.
