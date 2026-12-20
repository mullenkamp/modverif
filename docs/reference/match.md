# Point-to-Grid Matching

Comparing a model against point observations at the model's own nearest cell punishes a forecast that
is *displaced* just as hard as one that is *wrong*. Relaxing the comparison to "the best-matching cell
within R" separates those two failures — the model got the amount right but put it in the wrong place,
versus the model got the amount wrong.

!!! danger "A neighborhood search is a biased estimator, always"

    In a 3 km box on a 1 km grid there are roughly 50 candidate cells. A near-matching value exists
    almost regardless of whether the model has any skill at that location, so **best-matching always
    improves the apparent fit**, including for a model with no skill at all.

    An improvement figure quoted on its own is therefore not a result. It has to be compared against
    [`null_improvement`](#modverif.match.null_improvement) — the same search re-run with the whole
    point set displaced to deliberately wrong locations. If the real improvement sits inside that
    distribution, what you measured was the search's optimism, not the model.

## Which function answers which question

| function | question |
|---|---|
| [`nearest_cells`](#modverif.match.nearest_cells) | Which cell does each point fall in, and which points are off the grid or in its edge zone? |
| [`neighborhood_match`](#modverif.match.neighborhood_match) | Could the model have been right nearby? How intense does it get nearby at all? |
| [`best_match_locate`](#modverif.match.best_match_locate) | **Where** is the match, and **when** did it fall there? |
| [`grid_best_match`](#modverif.match.grid_best_match) | Values only, for a whole point set — the null's workhorse |
| [`logvar_improvement`](#modverif.match.logvar_improvement) | How much scatter did the search remove? |
| [`null_improvement`](#modverif.match.null_improvement) | How much of that was luck? |

`best_match_locate` is the one that turns matching into a *measurement*: knowing a matching value sits
4 km away is weaker than knowing the match sits consistently northwest of every gauge. The first is a
scatter; the second is a displacement vector.

## Matching points to cells

`nearest_cells` takes points already projected into the grid's CRS. The projection is yours to get right: a WRF
grid lies on a 6,370 km sphere, and the same Lambert parameters on the WGS84 ellipsoid move points by up to about
1.5 km over New Zealand.

```python
import pyproj
from modverif.match import cell_id, nearest_cells

to_grid = pyproj.Transformer.from_crs('EPSG:4326', grid_crs, always_xy=True)
sx, sy = to_grid.transform(lon, lat)
iy, ix, keep, report = nearest_cells(gx, gy, sx, sy, edge_cells=5)   # 5: e.g. a model's relaxation zone
print(report)                                                          # n_points, outside_grid, in_edge_zone, usable
values = field[iy[keep], ix[keep]]
cells = cell_id(iy[keep], ix[keep], len(gx))                          # to group points that share a cell
```

- **Index with `keep`.** A point off the grid still gets the nearest edge cell, so the indices are always valid, and
  only `keep` says the point is usable. A NaN, infinite, or masked point is off the grid.
- **Ties and edges follow MET Point-Stat's `NEAREST`** on an exactly regular grid: a point halfway between two
  centres goes to the higher coordinate, and the grid ends half a cell beyond the outer centres, the low end included
  and the high end excluded. On a nearly regular axis MET extrapolates the first step and can pick the neighbouring
  cell, but `nearest_cells` still returns the exact nearest centre. On a regional latitude-longitude grid MET also
  rejects every point west of the first column's centre (it takes longitude modulo 360). `nearest_cells` keeps that
  half cell like the other three.
- **Longitudes are not wrapped**, so on a geographic grid that crosses the antimeridian, project first.
- **The other functions here use `nearest_indices`,** which takes its step from the first two coordinates. On an axis
  rebuilt from float32 latitudes and longitudes, `grid_best_match`, `null_improvement` and `field_shift_objective` can
  therefore pick the neighbouring cell for a point that `nearest_cells` places correctly.

## Why the null uses one common offset

`null_improvement` displaces **every** point by the *same* random offset each trial, rather than
jittering each point independently. That preserves the network's geometry and its relationship to the
field's spatial structure, and destroys only the correspondence — which is what makes it a null for
*displacement* specifically.

!!! warning "Do not restructure the null's sampling loop"

    The generator is consumed inside a rejection loop, so **the number of draws depends on the data**.
    Each attempt takes exactly a bearing then a distance, *including attempts later discarded* for
    landing off-footprint. Batching the draws with a `size=` argument, reordering them, or
    precomputing the offsets changes every downstream number while looking like a speed-up.

## Example

```python
import numpy as np
from modverif.match import grid_best_match, logvar_improvement, null_improvement

radius_m = 3000.0
point_vals, best_vals = grid_best_match(field, gx, gy, sx, sy, obs, radius_m)
real, n_used = logvar_improvement(point_vals, best_vals, obs)

null = null_improvement(field, gx, gy, sx, sy, obs, radius_m,
                        n_trials=999, rng=np.random.default_rng(0))

if len(null):                       # may be empty -- percentile of an empty array raises
    p = (np.sum(null >= real) + 1) / (len(null) + 1)
    print(f'improvement {real:.3f} vs null median {np.median(null):.3f}, p = {p:.3f}')
```

!!! note "Coordinates must be projected"

    All coordinates and radii are in a **projected, metric CRS** — the boxes are built by
    `searchsorted` on each axis in the axis's own units. Passing degrees produces a box whose
    east–west extent varies with latitude.

    Boxes are square (Chebyshev), not circular. That is deliberate: it makes each search a pair of
    cheap axis slices rather than a distance computation over every candidate cell.

## API

::: modverif.match
    options:
      show_root_heading: false
      show_source: false
