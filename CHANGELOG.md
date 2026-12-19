# Changelog

Notable changes to `modverif`, newest first. Versions follow [semantic versioning](https://semver.org):
a **breaking** change to anything importable bumps the minor while below 1.0.

Releases are published manually, so an entry stays marked `unreleased` until the version is actually
on PyPI — a changelog that claims a release which is not installable is worse than none.

Entries record *why* a change was made where the reason is not obvious from the name. Anything that
can change a number a user has already published is called out explicitly.

## [Unreleased]

No importable change; nothing that can change a published number.

### Documentation

- **`docs/development.md`, "Adding a verification method":** when a method takes the literature's name, how a published name
  is earned by a reference test, and when modverif owns the code, depends on an outside package, or only points to one.

### Tests

- **`test_pettitt_matches_pyhomogeneity` reads frozen reference values** instead of importing pyhomogeneity. The values and
  the script that generated them are in `modverif/tests/reference/`. It had been a live `importorskip`, so it skipped wherever the `dev`
  group was not installed, CI included. pyhomogeneity is no longer a `dev` dependency.

## [0.8.0] — 2026-12-08

The baseflow index and flow signatures, for thalweg's comparison report. **Purely additive:** nothing that shipped in
0.7.0 changed behaviour; `stagegate` gains documentation only.

### Added

- **`modverif.flow`: the baseflow index** (`lyne_hollick`, `daily_means`, `flow_segments`, `water_year_of_days`,
  `bfi`, `bfi_pair`). The Lyne–Hollick filter as Ladson et al. (2013) standardise it: three passes, negative quickflow
  carried, 30 reflected values, filtered only on runs of valid days at least `min_segment_days` long. Moved from
  wrf-model-eval's gorge-catchment lab, where it reproduced Ladson et al.'s worked example; the local-day offset, the
  water-year month and the validity mask are now arguments, with no defaults for the offset or α.
  - A day's water year is its local calendar date's, whatever the offset (the lab's rule was wrong west of Greenwich).
  - `bfi_pair` filters simulated and observed flow over the same days, and refuses a non-finite value of either at a
    valid hour rather than invalidating a day for one series only.
  - A NaN BFI always carries a `reason`; a water year with no flow over its used days is in `per_year_dropped`, with
    its reason, instead of `per_year`.
- **`modverif.flowsig`:** FHV and FMS (Yilmaz, Gupta and Wagener 2008, Appendix A, checked against the paper), bias by
  observed-flow decile, annual maxima, the top observed peaks, and the centre of timing (Stewart, Cayan and Dettinger
  2005). Every result carries its counts, and every NaN a reason. Yilmaz's FLV is deliberately absent: it does not
  change when a series is scaled, and `flowskill.beta_low` measures the low segment's volume instead.
  - Annual maxima drop, and count, a year whose flood the gauge missed or whose observed or simulated maximum is the
    edge of a flood in the neighbouring year; the lag is summarised only over years whose two maxima fall within the
    window.
  - A peak must top its whole window, every hour of which is valid, and rise from the hour before; `separation_h` may
    not be shorter than `window_h`.
  - The centre of timing takes its own year start, which should be the low-flow season, and lists the covered years it
    leaves out (no flow in one series) with their reasons.

### Documentation

- **`stagegate`:** the outcome table for choosing between two stages that do not nest, including the trade-off row
  ("confidently worse" both ways goes to a person, not to the tie rule).

## [0.7.0] — 2026-11-05

The stage gate, built for thalweg's ladder of model stages. **Purely additive.**

### Added

- **`modverif.stagegate`:** whether a change to a river-flow model is kept, judged on split-sample validation scores at
  several gauges (`compare`, `verdict`).
  - Three verdicts with a reason: keep, decide (it helps, but a person looks) and leave out ("confidently worse", "no clear
    benefit" or "could not tell").
  - The interval is a t interval on a delete-one-water-year jackknife, left out jointly across gauges within each direction
    and recomputed directly from the hours. There are no random numbers: the same inputs give the same verdict.
  - A year-resampling percentile interval was rejected because it covered 73–90 % against a 90 % target. The jackknife
    reads 86–96 % on the same synthetic worlds, and it still assumes independent years.

## [0.6.0] — 2026-10-06

River-flow skill scores, built for thalweg's stage-comparison gate. **Purely additive.**

### Added

- **`modverif.flowskill`:**
  - **KGE′** (Kling, Fuchs and Paulin 2012), with its components. It uses the CV ratio, not the σ ratio of the
    2009 KGE.
  - **A low-flow score:** r and α on log(Q + ε), with α = σ_sim/σ_obs, because a CV of log flows depends on
    the flow unit. Plus **β_low**, the ratio of the sums of the lowest 30 % of each series, each sorted on its
    own.
  - **ε,** the calibration half's observed mean divided by 100, fixed so that per-year bootstrap statistics
    stay exact.
  - **A 31-day day-of-year climatology benchmark,** wrapping at the year end, with 29 February pooled with the
    28th.
  - Inputs are the scored hours only. NaN, a negative flow, a length mismatch or a constant observed series
    raises. A constant is detected exactly (max equals min), never by a small standard deviation.

## [0.5.0] — 2026-10-02

### Added

- **`modverif.flow`:** water years, calendar-based coverage, annual volumes, the implied precipitation
  multiplier, Pettitt step tests with permutation p-values, a regional common-step test, and a pre-registered
  green, amber and red verdict, for thalweg's step-0 water-balance gate. Coverage is measured against the
  calendar, never against the timestamps supplied.

## [0.4.0] — 2026-08-01

Five new modules of spatial-verification methods, graduated from a private analysis codebase where
they had been in production use on real storm assessments. **Purely additive**: nothing that shipped
in 0.3.0 changed behaviour, so no existing code needs updating.

### Added

- **`modverif.window`** — rolling-window accumulation maxima over series and gridded fields, the
  basis of *n*-hour-maximum precipitation verification. Three functions rather than one with a
  `nan_policy` flag, because the three missing-value conventions are genuinely not interchangeable:
  gaps-as-zero for gap-free model output, gaps-disqualify-the-window for observations, and a
  both-conventions primitive so a model series and an observation series can be reduced by the *same*
  code.
- **`modverif.match`** — point-to-grid neighbourhood matching, and the selection-bias null that keeps
  it honest. A neighbourhood search improves the apparent fit *even for a model with no skill*, so
  `null_improvement` re-runs the same search at deliberately wrong locations to price that. Also
  `vector_coherence` and `field_shift_objective`, the other two guards against the same bias.
- **`modverif.spatial`** — empirical variogram with a nugget-fixed exponential fit, bootstrap
  uncertainty on the fitted range, Moran's I with permutation inference, and *k*-means regionalisation.
- **`modverif.stats`** — permutation p-values (one-sided, with the add-one correction), Holm–Bonferroni
  correction, and eta-squared. Deliberately separate from `spatial`: none of it is spatial, and the
  next code to need a family-wise correction is as likely to be a teleconnection analysis.
- **`modverif.crossval`** — out-of-sample assessment of candidate predictors: leave-one-out,
  leave-one-group-out, and a hold-out-high **extrapolation** test for the case where the correction is
  wanted beyond the range the observations cover.
- **`metrics.compute_residual_skill_score`** — skill from two sets of *residuals* rather than
  model/obs pairs, for baselines with no per-point prediction to subtract. An **RMSE** ratio, not the
  more common MSE-ratio skill score.
- **`metrics.compute_xcorr_best_lag`** — best-correlating lag with the finite mask recomputed **at each
  lag**. See the note below.
- Reference documentation for each new module.

### Changed

- `metrics.compute_lagged_correlation` — **documentation only, no behaviour change.** Its docstring now
  warns that non-finite pairs are dropped *before* lagging, which compacts the series: on a gappy
  record the returned lag is counted in surviving samples rather than in time.

### Notes for users

**Two cross-correlation functions now coexist, with opposite sign conventions.** This is deliberate —
they were written for different questions and unifying them would change results that have already
been published.

| | positive lag means | gaps |
|---|---|---|
| `compute_lagged_correlation` | the **model leads** | dropped before lagging (lag is in surviving samples) |
| `compute_xcorr_best_lag` | the **model is later** | re-masked per lag (lag stays in real time) |

Use `compute_xcorr_best_lag` for displaced-timing work on gappy observations. Both take
`(model, obs)`, so habit gives the right answer — **swapping the two series returns the negated lag
with a bitwise-identical correlation, and no output reveals the mistake.**

**Coordinates must be projected.** Everything in `match`, `spatial` and `crossval` works in a
projected, metric CRS: radii and lags are in the axis's own units, and search boxes are built by
`searchsorted` per axis. Passing degrees produces boxes whose east–west extent varies with latitude.

## [0.3.0] — 2026-07-31

### Added

- `cyclone.read_latlon_2d` — latitude/longitude for three dataset layouts, including **projected
  grids** (`y`/`x` plus a CRS), which previously could not be tracked at all.
- `cyclone.match_cyclone_positions`, `cyclone.compare_cyclone_tracks`, `cyclone.plot_cyclone_comparison`
  — a track-comparison layer with neutral A/B metric names, so it is not tied to one model pairing.
- `cyclone.haversine_distance` and `composite.pyproj_to_cartopy` promoted from private helpers to
  public API; downstream code had been importing the private forms.
- `track_cyclone` accepts `start_time` / `end_time`, so a track can be confined to an event window.
  Deliberately **not** plumbed through `track_cyclone_multi_file`, whose index bookkeeping assumes one
  position per timestep.

### Fixed

- `plot_cyclone_timestep` now raises `NotImplementedError` on projected grids rather than emitting a
  wrong map: the longitude wrap produced contour artefacts and `set_extent` clipped the eastern edge
  of a dateline-crossing domain.
- Two `zip()` calls in `plots.py` silently truncated when given unequal-length inputs.

### Changed

- CI gained a lint gate alongside the 3.10/3.11/3.12 test matrix.

---

Releases before 0.3.0 predate this changelog; see the git history.
