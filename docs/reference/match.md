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
| [`displaced_cells`](#modverif.match.displaced_cells) | Where does the network land when moved, for pricing any other statistic? |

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

## A displacement null for any statistic

`displaced_cells` gives the same displaced networks as cells, so any statistic can be priced: a correlation, a CRPS, a
box fraction. Its draws are `null_improvement`'s attempts, in the same order from the same seed. It can draw them in one
batch because it rejects none. Every point of a draw moves by one offset; a point that lands off the grid or in the edge
zone has `keep` False.

```python
import numpy as np
from modverif.match import displaced_cells, nearest_cells
from modverif.stats import permutation_pvalue

iy0, ix0, keep0, _ = nearest_cells(gx, gy, sx, sy, edge_cells=5)
iy, ix, keep, offsets = displaced_cells(gx, gy, sx, sy, 5, 999, np.random.default_rng(1), (30.0, 80.0))

def r(model, obs):
    return np.corrcoef(model, obs)[0, 1]

real = r(field[iy0[keep0], ix0[keep0]], obs[keep0])     # only the points the real network keeps
n = keep0.sum()
draws = []
for b in range(len(iy)):
    k = keep[b] & keep0                       # keep describes the displaced place only
    if k.sum() < 0.8 * n:
        continue                              # too few points left to score fairly
    # the real's footing: score the real network on this draw's points too
    draws.append(real - (r(field[iy0[k], ix0[k]], obs[k]) - r(field[iy[b, k], ix[b, k]], obs[k])))
p = permutation_pvalue(real, np.array(draws))
```

Both masks matter. A point off the grid at its real place has `keep0` False, but a draw that moves it onto the grid
has `keep` True there, so a draw's points are `keep[b] & keep0`. Without `keep0`, the real network is scored at clipped
edge cells.

The example combines the two treatments of draws that lose points. The comparison on the real's footing scores the
real network on the same points as each draw, so a draw that lost points is not compared with the whole network.
Dropping the draws that keep under 80 % of the points also held its level alone, but it favours shifts away from the
grid's edges and leaves fewer draws. Footing alone, down to the 3 points a correlation needs, made the test
conservative for a network near the grid's edge: draws left with a handful of points are close to coin flips. For a
family of tests (`modverif.stats.maxt_adjust`), make one call for every test, and drop a draw from every test or from
none.

!!! warning "The test is approximate, and the band decides which way it errs"

    The draws all lie at least the band's minimum from the real network but can lie close to each other, so they are
    correlated with each other more than with the real statistic. Measured with Pearson's r on stationary Gaussian
    fields unrelated to 64 real gauges on a 219 × 213 km grid, band 30–80 km, 2,000 fields per row:

    | field's correlation falls to 1/e at | rejected at 0.05 (199 draws) | at 0.01 (199 draws) | at 0.001 (999 draws) |
    |---|---|---|---|
    | under 1 km | 4.3–4.5 % | 0.7–1.0 % | 0 % |
    | 10 km | 4.7–5.2 % | 1.0–1.4 % | 0.1 % |
    | about 20 km | 5.9–7.5 % | 1.4–3.2 % | 0.35–0.4 % |
    | 35–40 km | 6.9–7.9 % | 2.4–3.8 % | 1.5–1.6 % |

    **The excess grows toward small p**, to 16 times nominal at 0.001, so do not read p-values below about 0.01
    literally. A max-T family over such draws (`modverif.stats.maxt_adjust`) inherits the excess, by an amount not
    measured. The ranges span the ways of treating draws that lose points: three at 199 draws, and two at 0.001,
    because the complete draws alone (about 540 of 999) cannot give a p that small.

    The band's minimum causes it. On a 600 km grid where no draw loses a point, the band 30–80 km gave 6.4 % at 0.05
    for the 20 and 35–40 km fields. With no minimum and distances uniform over the area of a 0–80 km disc, the law of
    the published random shift test, the same fields gave 4.3–5.0 %. This function's own law with no minimum,
    `null_dist_km=(0, 80)`, takes the distance uniform, so it crowds the draws near the real place, and it gave
    1.1–1.2 %. Mrkvička et al. (2021, *Spatial Statistics* 42, 100430) state that no random shift test is exactly
    exchangeable.

    Before trusting a p-value, calibrate: run the whole test on fields unrelated to the points but with the model's
    own structure. A field whose climatology changes across the band (a coast, terrain), or a network placed where
    the field is unusual, adds a bias of its own.

A rejection means the statistic is better at the real places than at the band's distances, not that the model has
skill at the grid scale. The band is part of the hypothesis: set it from the displacement you are pricing, such as how
far the model's storms are seen to be misplaced.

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
