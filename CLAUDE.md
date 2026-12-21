# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

`modverif` is a Python package for evaluating model outputs (e.g., comparing WRF weather model runs). It follows MET/METplus standards for meteorological verification. It uses UV for environment management, hatchling for the build system, and targets Python >= 3.10.

All inputs/outputs use the [cfdb](https://github.com/mullenkamp/cfdb) format. Station observation data uses the `ts_ortho` dataset type. Grid model data uses the `grid` dataset type.

## Code Style

- **Line length**: 120 characters (both black and ruff)
- **Formatter**: black with `skip-string-normalization`
- **Linter**: ruff (bounded `~=0.15.0`; target inferred from `requires-python`), relative imports banned (`ban-relative-imports = "all"`)
- **Imports**: Use absolute imports (e.g., `from modverif.module import X`, not relative)
- **Indent**: 4 spaces, UTF-8, LF line endings

## Architecture

- `modverif/` — Main package. Version defined in `__init__.py`.
- `modverif/metrics.py` — All metric implementations (continuous, categorical, domain-aggregated, FSS, vector wind, diurnal).
- `modverif/evaluator.py` — `Evaluator` class for grid-to-grid comparison. Methods: `evaluate_cell`, `evaluate_domain`, `evaluate_fss`, `evaluate_wind`, `evaluate_diurnal`.
- `modverif/station.py` — `StationEvaluator` class for grid-to-point (model vs station) comparison. Methods: `evaluate`, `evaluate_aggregate`, `evaluate_wind`, `evaluate_diurnal`.
- `modverif/evaluate.py` — Convenience wrapper functions for all evaluator classes.
- `modverif/cyclone.py` — Cyclone tracking and cyclone-region evaluation.
- `modverif/plots.py` — Verification plots (scatter, station map, timeseries, performance diagram, Taylor diagram, diurnal cycle, FSS, wind rose).
- `modverif/window.py` — Rolling-window accumulation maxima. Three functions, not one with a flag:
  the three missing-value conventions are not interchangeable, and tie-breaking is load-bearing.
- `modverif/match.py` — Point-to-grid neighbourhood matching plus the selection-bias null, vector
  coherence and field-shift objective. A neighbourhood search flatters even a skill-less model, so
  `null_improvement` is not optional decoration. `nearest_cells` is the guarded point-to-cell matcher (exact
  nearest centre, MET's NEAREST at ties and edges, checked against frozen MET output in `tests/reference/`); the
  other functions still use `nearest_indices`' first-step arithmetic. `displaced_cells` gives `null_improvement`'s
  displaced networks as cells, for any statistic; its random stream equals `null_improvement`'s attempts, and its
  docstring's warning (over-rejection on smooth fields) carries measured sizes.
- `modverif/spatial.py` — Variogram (nugget-fixed fit + bootstrap), Moran's I with permutation
  inference, k-means regionalisation.
- `modverif/stats.py` — Permutation p-values, Holm correction, `maxt_adjust` (family-wise control for tests that share their
  null draws, checked against frozen GET output in `tests/reference/`), eta-squared. Separate from `spatial` because none of
  it is spatial.
- `modverif/crossval.py` — Out-of-sample assessment: leave-one-out, leave-one-group-out, and a
  hold-out-high extrapolation test.
- `modverif/flow.py` — Water-balance checks for river gauges: water years, coverage, the implied P multiplier, Pettitt step tests;
  and the baseflow index (Lyne–Hollick as Ladson et al. 2013 standardise it), with `bfi_pair` for sim and obs on the same days.
- `modverif/flowskill.py` — Skill scores on the scored hours only: KGE′, the low-flow score with β_low, ε, the climatology benchmark.
- `modverif/flowsig.py` — Flow signatures that explain, not judge: FHV and FMS (Yilmaz et al. 2008), decile bias, annual maxima,
  top peaks, the centre of timing (Stewart et al. 2005). One `valid` mask for both series; every NaN carries a reason.
- `modverif/stagegate.py` — Whether a change to a flow model is kept: a jackknife interval across water years and a rule with three
  verdicts. Deterministic, and its numbers come from the caller (`Rules` has no defaults). Built for thalweg (`docs/evaluation.md` §2.3).

The legacy `wrfio.py` (raw wrfout reading with h5py) was removed after 0.8.0: read WRF output through cfdb-ingest.

⚠ **Two cross-correlation functions coexist in `metrics.py` with OPPOSITE sign conventions**
(`compute_lagged_correlation`: positive = model leads; `compute_xcorr_best_lag`: positive = model
later). Deliberate — they answer different questions and published results depend on both. Both take
`(model, obs)`; swapping the series returns the negated lag with an identical correlation.

⚠ **Random-generator contracts are load-bearing.** Some functions take a generator;
`bootstrap_variogram_params` takes a *seed* and builds its own (per-call reproducibility);
`null_improvement` consumes its generator in a rejection loop, so the draw count is data-dependent.
Reordering, batching or vectorising any of these changes published numbers. Read the docstrings
before "tidying".
- `modverif/tests/` — Test directory (pytest). Tests are excluded from sdist builds.
- `docs/` — MkDocs documentation with Material theme and mkdocstrings for API reference.
- `conda/meta.yaml` — Conda package recipe.
- `plans/` — Feature plans and TODO lists.

**Adding a verification method** (its name, the reference test that earns a published name, and whether to implement,
depend or point elsewhere): `docs/development.md`, "Adding a verification method". Small scores checkable against a
reference are owned here; a reference test reads frozen values (`modverif/tests/reference/`) and never skips.

## Key Dependencies

- `cfdb` — CF-conventions database for data I/O
- `numpy` — Numerical computation
- `scipy` — FSS neighborhood filtering (`scipy.ndimage.uniform_filter`)
- `matplotlib` — Plotting
- `cartopy` — Geographic map projections (optional, graceful fallback)
- `pyproj` — CRS transformations

## Running Tests

```bash
uv run pytest modverif/tests/
```

Integration tests requiring real cfdb datasets are skipped by default. Use `--source-dataset` and `--test-dataset` flags to enable them.
