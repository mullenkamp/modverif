"""
Point-to-grid neighborhood matching, and the selection-bias null that keeps it honest.

When a model is compared against point observations at the model's own nearest cell, a spatially
displaced but otherwise correct forecast scores badly. Relaxing the comparison to "the best-matching
cell within R" separates an *amplitude* error from a *placement* error -- but only if you also price
what that search buys by luck, which is what `null_improvement` is for. `displaced_cells` gives the same displaced
networks as cells, to price any other statistic.

**NOTE:**
   **This is the point-based neighborhood family. The grid-based one lives in**
   `modverif.metrics` -- ``compute_fss``, ``compute_fraction_field``,
   ``compute_fss_multi_scale``. The fractions skill score compares two *fields* by the fraction of
   each neighborhood exceeding a threshold; the functions here match *scattered points* against a
   field by value. Related ideas, different inputs, different answers.

**WARNING:**
   **Searching a neighborhood for the closest value is a biased estimator, always.** In a 3 km box
   on a 1 km grid there are ~50 candidate cells, so a near-matching value exists almost regardless of
   whether the model has any real skill at that location. Any improvement from best-matching must be
   compared against `null_improvement` -- the same search re-run at deliberately wrong
   locations -- or it means nothing. Reporting the improvement alone overstates the model.

Coordinates are in a **projected, metric CRS**; radii are in the same units (metres). Boxes are
square (Chebyshev), not circular, and that is deliberate: it makes the search a cheap
``searchsorted`` slice on each axis.
"""
import numpy as np

# Distance band for the common-offset null, km. Far enough that a displaced gauge set lands on
# genuinely unrelated cells, close enough to stay on the model footprint.
NULL_DIST_KM = (30.0, 80.0)

# Minimum number of usable gauges before a log-variance ratio means anything.
MIN_GAUGES_FOR_IMPROVEMENT = 8

# How far an axis may stray from a straight line, end to end, as a fraction of one cell, before `nearest_cells` refuses
# it. The nearest centre is found by search, so it is exact on any monotone axis; this bound only defines "regular" for
# the half-cell edge and the edge zone, which then move by at most 1 % of a cell. Measured on real WRF axes: 0 on cfdb
# x/y, 9.2e-5 on axes rebuilt from projected float32 lat/lon. A geographic axis stored as float32 strays in inverse
# proportion to its step: 3.9e-3 at 0.0025 degrees near 170 E, and more than 1e-2 below about 0.001 degrees.
REGULAR_RTOL = 1e-2


def nearest_indices(coords: np.ndarray, points: np.ndarray) -> np.ndarray:
    """
    Nearest index per point on an ascending, **regularly spaced** axis.

    Computed arithmetically from the first two coordinates rather than by search, so it is O(1) per
    point -- and therefore assumes even spacing. On an irregular axis use ``np.searchsorted``.

    Parameters
    ----------
    coords : np.ndarray
        1-D ascending, regularly spaced axis.
    points : np.ndarray
        Positions to locate, same units.

    Returns
    -------
    np.ndarray
        Integer indices, clipped to the axis bounds -- a point outside the axis snaps to the nearest
        end rather than raising.

    Notes
    -----
    The step comes from the first two coordinates, so on an axis that is only nearly regular (one
    rebuilt from projected float32 latitudes and longitudes, for example) the error grows along the
    axis: 1.4 % of a cell at the far end of a real 3 km WRF nest, which put 8 of about 765 gauges in
    the neighbouring cell. `grid_best_match`, `null_improvement` and `field_shift_objective` use this
    arithmetic. To match points to cells, use `nearest_cells`, which finds the exact nearest centre,
    refuses an irregular axis and flags points off the grid instead of clipping them silently.
    """
    return np.clip(np.round((points - coords[0]) / (coords[1] - coords[0])).astype(int),
                   0, len(coords) - 1)


def _regular_axis(a, name: str) -> tuple[np.ndarray, float]:
    """The axis as float64, and its step, after refusing anything `nearest_cells` cannot use."""
    if np.ma.is_masked(a):
        raise ValueError(f'{name} has masked coordinates')
    a = np.asarray(a, dtype=np.float64)        # before any arithmetic: an int16 axis overflows its own midpoints
    if a.ndim != 1 or len(a) < 2:
        raise ValueError(f'{name} must be a 1-D axis of at least 2 coordinates, got shape {a.shape}')
    if not np.isfinite(a).all():
        raise ValueError(f'{name} holds a non-finite coordinate')
    d = np.diff(a)
    if not ((d > 0).all() or (d < 0).all()):
        raise ValueError(f'{name} must be strictly monotone')
    h = (a[-1] - a[0]) / (len(a) - 1)
    dev = float(np.abs(a - (a[0] + h * np.arange(len(a)))).max() / abs(h))
    if not dev <= REGULAR_RTOL:
        raise ValueError(f'{name} is not regular: it strays {dev:.2e} of a cell from a straight line, more than '
                         f'REGULAR_RTOL = {REGULAR_RTOL}. (Storage alone can do this: a regular geographic axis '
                         f'kept as float32 strays more than 1e-2 of a cell below a step of about 0.001 degrees, so '
                         f'rebuild such an axis in float64 or project it.)')
    return a, h


def _nearest_and_inside(a: np.ndarray, h: float, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest index on one axis (a tie goes to the higher coordinate) and whether p lies in [lo - h/2, hi + h/2)."""
    asc = h > 0
    up = a if asc else a[::-1]
    i = np.searchsorted((up[1:] + up[:-1]) / 2, p, side='right')
    if not asc:
        i = len(a) - 1 - i
    half = abs(h) / 2
    inside = (p >= up[0] - half) & (p < up[-1] + half)
    return i, inside


def nearest_cells(gx, gy, sx, sy, edge_cells: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    Each point's nearest cell centre on a regular grid, with the points off the grid or in its edge zone flagged.

    The same rule as MET Point-Stat's ``NEAREST`` interpolation on an exactly regular grid (checked against MET
    12.2.2 in ``modverif/tests/reference/``). A point exactly halfway between two centres goes to the higher
    coordinate, and a point is on the grid when it lies within half a cell of the outer centres, the low end included
    and the high end excluded: ``lo - h/2 <= p < hi + h/2``. On a descending axis both rules follow the coordinate,
    not the index. On an axis that is only nearly regular, MET extrapolates the first step and can pick the
    neighbouring cell, but this function still returns the exact nearest centre. On a regional latitude-longitude
    grid MET also rejects every point west of the first column's centre (it takes longitude modulo 360). This
    function keeps that half cell like the other three.

    The nearest cell, not an interpolated value, is the honest default for comparing a field with gauges. Bilinear
    interpolation smooths a sharp field more than a broad one, so it penalises the sharper of two models at the heavy
    end, and on a 1-D test case the two methods disagreed about which model was better.

    Parameters
    ----------
    gx, gy : array_like
        The grid's x (column) and y (row) axes, 1-D, strictly monotone and regular to ``REGULAR_RTOL`` of a cell,
        in a projected CRS. Ascending or descending.
    sx, sy : array_like
        Point coordinates **already projected into the grid's CRS**, of one shape. The projection is the caller's
        job, and so is its exact definition: a WRF grid lies on a 6,370 km sphere, and the same Lambert parameters
        on the WGS84 ellipsoid move points by up to about 1.5 km over New Zealand. Longitudes are not wrapped. A
        masked point counts as off the grid.
    edge_cells : int
        How many outer rows and columns to exclude, for example a model's lateral relaxation zone. Required, with
        no default: 0 keeps every cell on the grid. It must leave at least one interior cell on each axis.

    Returns
    -------
    iy, ix : np.ndarray
        Row and column of each point's nearest centre, always within the grid, in the shape of ``sx`` (a numpy
        scalar for a 0-d point). A point off the grid gets the nearest edge cell, as `nearest_indices` gives it, so
        index with ``keep``: ``field[iy[keep], ix[keep]]``.
    keep : np.ndarray
        True where the point is on the grid and outside the edge zone. A NaN, infinite, or masked coordinate is off
        the grid.
    report : dict
        ``n_points``, ``outside_grid``, ``in_edge_zone`` and ``usable``. The last three sum to ``n_points``;
        print them beside any result.

    Raises
    ------
    ValueError
        An axis that is not 1-D with at least 2 finite, unmasked, strictly monotone, regular coordinates; points whose
        x and y differ in shape; an ``edge_cells`` that is negative or leaves no interior cell.
    TypeError
        An ``edge_cells`` that is not an integer.

    Examples
    --------
    >>> import pyproj
    >>> to_grid = pyproj.Transformer.from_crs('EPSG:4326', grid_crs, always_xy=True)  # doctest: +SKIP
    >>> sx, sy = to_grid.transform(lon, lat)                                           # doctest: +SKIP
    >>> iy, ix, keep, report = nearest_cells(gx, gy, sx, sy, edge_cells=5)             # doctest: +SKIP
    >>> values = field[iy[keep], ix[keep]]                                             # doctest: +SKIP
    """
    gx, hx = _regular_axis(gx, 'gx')
    gy, hy = _regular_axis(gy, 'gy')
    # a masked point becomes NaN, so it is off the grid; np.asarray alone would keep the value under the mask
    sx = np.ma.filled(np.ma.asarray(sx, dtype=np.float64), np.nan)
    sy = np.ma.filled(np.ma.asarray(sy, dtype=np.float64), np.nan)
    if sx.shape != sy.shape:
        raise ValueError(f'sx and sy differ in shape: {sx.shape} and {sy.shape}')
    if isinstance(edge_cells, (bool, np.bool_)) or not isinstance(edge_cells, (int, np.integer)):
        raise TypeError(f'edge_cells must be an integer, got {edge_cells!r}')
    edge_cells = int(edge_cells)              # a numpy int8 would overflow in the arithmetic below
    if edge_cells < 0 or 2 * edge_cells >= min(len(gx), len(gy)):
        raise ValueError(f'edge_cells = {edge_cells} leaves no interior cell on a {len(gy)} x {len(gx)} grid')

    ix, in_x = _nearest_and_inside(gx, hx, sx)
    iy, in_y = _nearest_and_inside(gy, hy, sy)
    inside = in_x & in_y
    interior = ((ix >= edge_cells) & (ix < len(gx) - edge_cells)
                & (iy >= edge_cells) & (iy < len(gy) - edge_cells))
    keep = inside & interior
    report = {'n_points': int(sx.size), 'outside_grid': int((~inside).sum()),
              'in_edge_zone': int((inside & ~interior).sum()), 'usable': int(keep.sum())}
    return iy, ix, keep, report


def cell_id(iy, ix, nx: int) -> np.ndarray:
    """A single integer per grid cell (row-major: ``iy * nx + ix``), for grouping points that share a cell."""
    return np.asarray(iy).astype(np.int64) * nx + np.asarray(ix).astype(np.int64)


def neighborhood_match(
    field: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    obs: np.ndarray,
    radii_m,
    within_frac: float = 0.2,
) -> dict:
    """
    Per point and per search radius: the best-matching cell value, the neighborhood maximum, and
    whether any cell falls within a tolerance of the observation.

    The three answer different questions. ``bm`` asks "could the model have been right nearby?",
    ``nmx`` asks "how intense does the model get nearby at all?", and ``near`` reduces the first to
    a pass/fail that survives tabulation.

    Parameters
    ----------
    field : np.ndarray
        Gridded model values, shape ``(len(gy), len(gx))``. NaN marks off-footprint cells.
    gx, gy : np.ndarray
        Ascending grid axis coordinates in a projected, metric CRS.
    sx, sy : np.ndarray
        Point coordinates in the same CRS.
    obs : np.ndarray
        Observed value per point.
    radii_m : iterable of float
        Half-widths of the square search boxes, in the CRS's units.
    within_frac : float
        Relative tolerance for the pass/fail flag.

    Returns
    -------
    dict
        ``{radius: {'bm': ndarray, 'nmx': ndarray, 'near': ndarray}}``, each array aligned to the
        input points. Entries are NaN (or False) where the box contained no finite cell.
    """
    sxa, sya, ob = np.asarray(sx, float), np.asarray(sy, float), np.asarray(obs, float)
    out = {}
    for r in radii_m:
        bm = np.full(len(ob), np.nan)
        nmx = np.full(len(ob), np.nan)
        near = np.zeros(len(ob), bool)
        for i in range(len(ob)):
            ix0 = int(np.searchsorted(gx, sxa[i] - r))
            ix1 = int(np.searchsorted(gx, sxa[i] + r))
            iy0 = int(np.searchsorted(gy, sya[i] - r))
            iy1 = int(np.searchsorted(gy, sya[i] + r))
            blk = field[iy0:iy1, ix0:ix1]
            blk = blk[np.isfinite(blk)]
            if blk.size:
                nmx[i] = float(blk.max())
                bm[i] = float(blk[np.argmin(np.abs(blk - ob[i]))])
                if ob[i] > 0 and (np.abs(blk - ob[i]) <= within_frac * ob[i]).any():
                    near[i] = True
        out[r] = {'bm': bm, 'nmx': nmx, 'near': near}
    return out


def best_match_locate(
    field: np.ndarray,
    start_hours: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    px: float,
    py: float,
    obs: float,
    radius_m: float,
) -> tuple[float, int, int, float]:
    """
    Locate the best-matching cell for a single point: its value, **where it is**, and its timing.

    The extra return values are the point. Knowing that a matching value exists 4 km away is a weaker
    statement than knowing the match sits consistently to the northwest of every gauge, which is what
    turns a scatter of best-matches into a displacement measurement.

    Parameters
    ----------
    field : np.ndarray
        Gridded model values, shape ``(len(gy), len(gx))``.
    start_hours : np.ndarray
        Per-cell accumulation-window start, same shape as ``field`` -- so the matched cell's timing
        comes for free rather than needing a second lookup.
    gx, gy : np.ndarray
        Ascending grid axis coordinates, projected metric CRS.
    px, py : float
        Point coordinates in the same CRS.
    obs : float
        Observed value to match.
    radius_m : float
        Half-width of the square search box.

    Returns
    -------
    value : float
        Best-matching cell value, NaN if the box held no finite cell.
    iy, ix : int
        Indices of that cell in ``field``, or -1 if none.
    start : float
        That cell's window start, NaN if none.
    """
    ix0 = int(np.searchsorted(gx, px - radius_m))
    ix1 = int(np.searchsorted(gx, px + radius_m))
    iy0 = int(np.searchsorted(gy, py - radius_m))
    iy1 = int(np.searchsorted(gy, py + radius_m))
    blk = field[iy0:iy1, ix0:ix1]
    fin = np.isfinite(blk)
    if not fin.any():
        return np.nan, -1, -1, np.nan
    masked = np.where(fin, np.abs(blk - obs), np.inf)
    jy, jx = np.unravel_index(int(np.argmin(masked)), masked.shape)
    return float(blk[jy, jx]), iy0 + int(jy), ix0 + int(jx), float(start_hours[iy0 + jy, ix0 + jx])


def grid_best_match(
    field: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    obs: np.ndarray,
    radius_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Point values and best-match values for a whole point set at one radius.

    The values-only workhorse behind `null_improvement`, which calls it once per null trial.

    Parameters
    ----------
    field : np.ndarray
        Gridded model values, shape ``(len(gy), len(gx))``.
    gx, gy : np.ndarray
        Ascending, **regularly spaced** grid axes (see `nearest_indices`).
    sx, sy : np.ndarray
        Point coordinates in the same CRS.
    obs : np.ndarray
        Observed value per point.
    radius_m : float
        Half-width of the square search box.

    Returns
    -------
    point_vals : np.ndarray
        Value at each point's own nearest cell, NaN where that cell is not finite.
    best_vals : np.ndarray
        Closest value to ``obs`` within the box, NaN where the box held no finite cell.
    """
    n = len(sx)
    pt = np.full(n, np.nan)
    bm = np.full(n, np.nan)
    jx = nearest_indices(gx, sx)
    jy = nearest_indices(gy, sy)
    for i in range(n):
        v = field[jy[i], jx[i]]
        pt[i] = v if np.isfinite(v) else np.nan
        ix0 = int(np.searchsorted(gx, sx[i] - radius_m))
        ix1 = int(np.searchsorted(gx, sx[i] + radius_m))
        iy0 = int(np.searchsorted(gy, sy[i] - radius_m))
        iy1 = int(np.searchsorted(gy, sy[i] + radius_m))
        blk = field[iy0:iy1, ix0:ix1]
        blk = blk[np.isfinite(blk)]
        if blk.size:
            bm[i] = float(blk[np.argmin(np.abs(blk - obs[i]))])
    return pt, bm


def logvar_improvement(point_vals: np.ndarray, best_vals: np.ndarray,
                       obs: np.ndarray) -> tuple[float, int]:
    """
    Fractional reduction in log-ratio variance from allowing the neighborhood search.

    ``1 - var(log(best / obs)) / var(log(point / obs))``.

    **Fractional, not absolute, and that is what makes the null comparison fair.** Random locations
    start from a much worse point fit, so an absolute difference would flatter them mechanically;
    a ratio asks the same question of the real and displaced gauge sets.

    Parameters
    ----------
    point_vals, best_vals : np.ndarray
        Nearest-cell and best-match values, as from `grid_best_match`.
    obs : np.ndarray
        Observed value per point.

    Returns
    -------
    improvement : float
        Fraction of log-variance removed, or NaN if fewer than
        ``MIN_GAUGES_FOR_IMPROVEMENT`` points are usable or the point fit had no variance.
    n_used : int
        How many points were finite and strictly positive in all three inputs -- the log needs
        positives, so zeros and gaps drop out.
    """
    m = (np.isfinite(point_vals) & np.isfinite(best_vals)
         & (point_vals > 0) & (best_vals > 0) & (obs > 0))
    if m.sum() < MIN_GAUGES_FOR_IMPROVEMENT:
        return np.nan, int(m.sum())
    lv_pt = float(np.var(np.log(point_vals[m] / obs[m])))
    lv_bm = float(np.var(np.log(best_vals[m] / obs[m])))
    return (1.0 - lv_bm / lv_pt) if lv_pt > 0 else np.nan, int(m.sum())


def null_improvement(
    field: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    obs: np.ndarray,
    radius_m: float,
    n_trials: int,
    rng: np.random.Generator,
    min_frac: float = 0.8,
    null_dist_km: tuple[float, float] = NULL_DIST_KM,
) -> np.ndarray:
    """
    Price what the neighborhood search buys by luck alone.

    Per trial, displace **every** point by one *common* random offset and recompute the
    point-to-best-match improvement there. A common offset rather than independent per-point jitter
    is what makes this a null for *displacement*: it preserves the gauge network's geometry and its
    relationship to the field's spatial structure, and destroys only the correspondence.

    Compare the real improvement against this distribution. If it sits inside, the apparent skill of
    best-matching is search luck.

    **WARNING:**
       **The generator is consumed inside a rejection loop, so the number of draws depends on the
       data.** Each attempt takes exactly two values (bearing, then distance) *including attempts
       later discarded for landing off-footprint*. Batching the draws, reordering them, or
       precomputing offsets changes every downstream number while looking like a speed-up. Pass a
       generator in; do not restructure this loop.

    Parameters
    ----------
    field : np.ndarray
        Gridded model values.
    gx, gy : np.ndarray
        Ascending, regularly spaced grid axes (see `nearest_indices`).
    sx, sy : np.ndarray
        True point coordinates -- displaced internally, not modified.
    obs : np.ndarray
        Observed value per point.
    radius_m : float
        Half-width of the square search box; must match the radius being tested.
    n_trials : int
        Target number of usable trials. The loop gives up after ``10 * n_trials`` attempts, so a
        short return means the footprint was hard to land on.
    rng : np.random.Generator
        Caller's generator. See the warning above.
    min_frac : float
        Minimum fraction of displaced points that must land on finite cells for a trial to count.
    null_dist_km : tuple of float
        ``(min, max)`` offset magnitude, km, sampled uniformly.

    Returns
    -------
    np.ndarray
        Improvement per usable trial. May be shorter than ``n_trials``, and **may be empty** -- take
        percentiles only after checking, since ``np.percentile`` of an empty array raises.
    """
    out: list[float] = []
    attempts = 0
    while len(out) < n_trials and attempts < n_trials * 10:
        attempts += 1
        ang = rng.uniform(0, 2 * np.pi)
        dist = rng.uniform(*null_dist_km) * 1000.0
        ox, oy = dist * np.sin(ang), dist * np.cos(ang)
        pt, bm = grid_best_match(field, gx, gy, sx + ox, sy + oy, obs, radius_m)
        if np.isfinite(pt).mean() < min_frac:
            continue
        imp, _ = logvar_improvement(pt, bm, obs)
        if np.isfinite(imp):
            out.append(imp)
    return np.array(out)


def displaced_cells(gx, gy, sx, sy, edge_cells: int, n_draws: int, rng: np.random.Generator,
                    null_dist_km: tuple[float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    A displacement null for any statistic: the cells of a point network moved by ``n_draws`` common random offsets.

    Each draw moves **every** point by one offset (a uniform bearing and a uniform distance in ``null_dist_km``) and
    finds the displaced points' cells with `nearest_cells`. Score your statistic at the real cells and at each draw's
    cells: the draws keep the network's geometry and the field's structure, and break only the correspondence at the
    band's distances. `null_improvement` does the same for one built-in statistic. This function returns the cells, so
    any statistic can be priced (a correlation, a CRPS, a box fraction).

    **WARNING:**
       **The test is approximate, and on a smooth field it rejects too often.** The draws all lie at least the band's
       minimum from the real network but can lie close to each other, so they are correlated with each other more than
       with the real statistic. On stationary Gaussian fields unrelated to the points, with the band 30-80 km, Pearson's
       r tested against 199 draws rejected at 0.05 in 4-5 % of fields when the field's correlation fell to 1/e within
       10 km, but in 6-8 % (and in 1.4-3.8 % at 0.01) when it fell to 1/e at about 20-40 km. **The excess grows toward
       small p:** with 999 draws, p = 0.001 occurred in 0.35-0.4 % of such fields at 20 km and in 1.5-1.6 % at 35-40 km,
       up to 16 times nominal. So do not read p-values below about 0.01 literally. A max-T family over such draws
       (`modverif.stats.maxt_adjust`) inherits the excess, by an amount not measured. The band's minimum causes it:
       without one, uniform over the area of a 0-80 km disc, the same kind of fields held their level (4.3-5.0 %). This
       function's own law with no minimum crowds the draws near the real place and was conservative (1.1-1.2 %).
       Before trusting a p-value, calibrate: run the whole test on fields unrelated to the points but with the model's
       own structure. A field whose rain climatology changes across the band (coast, terrain), or a network placed where
       the field is unusual, adds a bias of its own.

    A rejection means the statistic is better at the real places than at the band's distances. It is not skill at the
    grid scale. The band is part of the hypothesis: set it from the displacement being priced, such as how far the
    model's storms are seen to be misplaced.

    The nearest published method is the random shift test of marks against a covariate field (Dvorak, Mrkvicka, Mateu
    and Gonzalez 2022, *International Statistical Review* 90, 592-621; R package NTSS, ``PMC.test``). It also keeps the
    field fixed, moves the points with their values by one vector, and drops the points that leave the window. It
    departs in three ways:

    - it tests independence. Here the model and the points share the weather, so the question is placement, and the
      band's minimum keeps every draw off the real place;
    - its shifts are uniform over the area of a disc, whereas here the distance is uniform, which crowds the draws
      toward the band's minimum;
    - it standardises each draw's statistic by its variance (about 1/n for a correlation over n points); here the
      statistic is the caller's.

    Mrkvicka et al. (2021, *Spatial Statistics* 42, 100430) state that no random shift test is exactly exchangeable.
    This function's name was not checked against another implementation.

    Parameters
    ----------
    gx, gy : array_like
        The grid's axes, as for `nearest_cells`, **in metres**.
    sx, sy : array_like
        The real points, 1-D and of equal length, projected into the grid's CRS. A masked or NaN point is off the grid
        in every draw.
    edge_cells : int
        Outer rows and columns to exclude, as for `nearest_cells`.
    n_draws : int
        Number of offsets, at least 1.
    rng : np.random.Generator
        The caller's generator. The draws are ``null_improvement``'s attempts in the same order (a bearing, then a
        distance) from the same generator state, so a seed gives the same offsets in both. Here they are drawn in one
        batch, which gives the same stream because no draw is rejected. The offsets do not depend on the points, so one
        seed gives the same offsets for any network.
    null_dist_km : tuple of float
        ``(min, max)`` distance of an offset, in km of map distance, as for `null_improvement`. Required: there is no
        default band. ``(0, 0)`` gives the real network in every draw.

    Returns
    -------
    iy, ix, keep : np.ndarray
        Shape ``(n_draws, K)``, as `nearest_cells` gives them. A point moved into the edge zone has ``keep`` False and
        its nearest cell as its index; a point moved off the grid has ``keep`` False and the nearest edge cell. So
        always index through ``keep``: ``np.where(keep, field[iy, ix], np.nan)``. ``keep`` describes the displaced
        place only: a point that is off the grid at its real place is kept in a draw that moves it onto the grid.
        Combine it with the real network's own ``keep`` from `nearest_cells`.
    offsets : np.ndarray
        Shape ``(n_draws, 2)``: each draw's ``(dx, dy)`` in metres. A bearing is measured from +y toward +x.

    Raises
    ------
    ValueError
        ``sx`` and ``sy`` not 1-D of equal length; ``n_draws`` below 1; a band that is not two finite numbers with
        ``0 <= min <= max``; anything `nearest_cells` refuses. Every check runs before the first draw, so a refused call
        leaves the generator as it was.
    TypeError
        ``n_draws`` not an integer; a band that is not a pair (a single number, or None).

    Notes
    -----
    **Draws that lose points.** No draw is rejected; ``keep`` says which points each draw has. On a 219 x 213 km grid
    with 62-71 gauges and a 30-80 km band, about half the draws lost at least one gauge. Two treatments held their
    level on fields that decorrelate well inside the band's minimum, and they combine:

    - put each draw on the real's footing: score the real network on that draw's kept points too, and use
      ``real - (real_on_kept - draw)`` as the draw's value;
    - drop the draws that keep too few points, which favours shifts away from the edges and leaves fewer draws.

    Use both when the network sits near the grid's edge: footing on draws that keep, say, 80 % of the points. With
    footing alone, draws left with a handful of points make the test conservative. On the network above moved 70 km
    toward the edge it rejected at 0.05 in under 2 % of unrelated fields. Three points is the least a correlation
    needs, not a recommendation. For a family of tests (`modverif.stats.maxt_adjust`), use one call for every test,
    and drop a draw from every test or from none.

    **Shared cells.** Two displaced points can fall in one cell where the real ones do not (in 16-22 % of the draws
    above, one pair at most).

    Examples
    --------
    >>> rng = np.random.default_rng(1)
    >>> iy, ix, keep, off = displaced_cells(gx, gy, sx, sy, 5, 999, rng, (30.0, 80.0))   # doctest: +SKIP
    >>> vals = np.where(keep, field[iy, ix], np.nan)                       # (999, K)    # doctest: +SKIP
    """
    sx = np.ma.filled(np.ma.asarray(sx, dtype=np.float64), np.nan)
    sy = np.ma.filled(np.ma.asarray(sy, dtype=np.float64), np.nan)
    if sx.ndim != 1 or sx.shape != sy.shape:
        raise ValueError(f'sx and sy must be 1-D and of equal length, got shapes {sx.shape} and {sy.shape}')
    if isinstance(n_draws, (bool, np.bool_)) or not isinstance(n_draws, (int, np.integer)):
        raise TypeError(f'n_draws must be an integer, got {n_draws!r}')
    if n_draws < 1:
        raise ValueError(f'n_draws must be at least 1, got {n_draws}')
    lo, hi = (float(v) for v in null_dist_km)
    if not (np.isfinite(lo) and np.isfinite(hi) and 0.0 <= lo <= hi):
        raise ValueError(f'null_dist_km must be two finite distances with 0 <= min <= max, got {tuple(null_dist_km)}')
    nearest_cells(gx, gy, sx, sy, edge_cells)          # refuses bad axes or edge_cells before any draw

    u = rng.uniform([0.0, lo], [2 * np.pi, hi], size=(int(n_draws), 2))      # (bearing, distance) per draw
    dist = u[:, 1] * 1000.0
    ox, oy = dist * np.sin(u[:, 0]), dist * np.cos(u[:, 0])
    iy, ix, keep, _ = nearest_cells(gx, gy, sx[None] + ox[:, None], sy[None] + oy[:, None], edge_cells)
    return iy, ix, keep, np.column_stack([ox, oy])


def vector_coherence(dx: np.ndarray, dy: np.ndarray) -> tuple[float, float, float, float]:
    """
    Do the offset vectors point the same way? The second selection-bias guard.

    A real displacement makes neighbouring points' offsets align; search luck scatters them
    uniformly. This reduces that to one number -- the mean resultant length of the bearings, which is
    1 for perfect alignment and near 0 for random directions -- plus a Rayleigh test of uniformity.

    Use it alongside `null_improvement`. That one prices the *magnitude* of the apparent
    improvement; this one asks whether the offsets have a coherent *direction*, which a value-search
    on an unrelated field has no reason to produce.

    Parameters
    ----------
    dx, dy : np.ndarray
        Offset components per point, in a projected metric CRS. Pass only points that actually moved
        -- zero-length vectors have no bearing, and including them deflates the resultant.

    Returns
    -------
    rbar : float
        Mean resultant length in ``[0, 1]``.
    p : float
        Rayleigh p-value against the uniform null, ``exp(-n * rbar**2)``.
    mean_dx, mean_dy : float
        Mean offset vector, same units as the inputs.

    Notes
    -----
    Bearings are computed in **compass convention** -- ``arctan2(dx, dy)``, so 0 is north and angles
    increase clockwise. Note that ``rbar`` and ``p`` are **invariant to that choice**: rotating every
    bearing by a constant leaves the resultant length unchanged, so no convention is recoverable from
    them. The convention is documented because it governs how to interpret the returned mean offset
    vector, and because this is deliberately *not* the meteorological wind convention used by
    `modverif.metrics.compute_wind_direction_bias` -- the two answer different questions.
    """
    th = np.arctan2(dx, dy)   # compass-style: 0 = north
    n = len(th)
    if n == 0:
        return np.nan, np.nan, np.nan, np.nan
    c, s = np.cos(th).sum(), np.sin(th).sum()
    rbar = float(np.hypot(c, s) / n)
    p = float(np.exp(-n * rbar ** 2))
    return rbar, p, float(np.mean(dx)), float(np.mean(dy))


def field_shift_objective(
    field: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    obs: np.ndarray,
    max_shift_km: float,
    step_km: float,
):
    """
    One whole-field displacement vector, with the objective surface that produced it.

    Where `neighborhood_match` lets every point find its own best cell -- and can therefore
    cherry-pick -- this asks a single question of the entire field: which rigid translation makes the
    model best match *all* the points at once? One number, no per-point freedom, and the surface
    around the optimum shows whether it is well determined or a broad flat basin.

    The scored point set is **fixed across every candidate shift**: only points whose full
    ``±max_shift`` box is finite and strictly positive take part. Otherwise shifts that happen to
    move points onto the footprint would score against a different sample from those that do not,
    and the comparison would be meaningless.

    Parameters
    ----------
    field : np.ndarray
        Gridded model values, shape ``(len(gy), len(gx))``.
    gx, gy : np.ndarray
        Ascending, regularly spaced grid axes in a projected metric CRS (see `nearest_indices`).
    sx, sy : np.ndarray
        Point coordinates in the same CRS.
    obs : np.ndarray
        Observed value per point; only strictly positive values participate (the objective is a
        log-ratio).
    max_shift_km : float
        Half-width of the shift search, km.
    step_km : float
        Shift increment, km; rounded to at least one grid cell.

    Returns
    -------
    offsets_km : np.ndarray or None
        Shift values along each axis, km. None if fewer than
        `MIN_GAUGES_FOR_IMPROVEMENT` points survived the fixed-sample rule.
    objective : np.ndarray or None
        ``J[a, b]`` = mean squared log-ratio at shift ``(dx=offsets[b], dy=offsets[a])`` -- **rows are
        northing, columns are easting**. None when ``offsets_km`` is None.
    used : np.ndarray
        Boolean mask of the points that were scored, returned even on the None path so a caller can
        report *why* it declined.

    Notes
    -----
    **Sign convention.** A positive optimum ``(u, v)`` means the model values that match the
    observations sit at ``point + (u, v)`` -- i.e. the field is displaced **by** ``+(u, v)``.
    Correcting it means shifting the field by ``-(u, v)``. Getting this backwards inverts every
    conclusion drawn from it, so it is stated here and in the returned array's axis order.
    """
    res = float(gx[1] - gx[0])
    if res <= 0 or gy[1] - gy[0] <= 0:
        # A descending axis is silently catastrophic here rather than merely wrong: nearest_indices
        # still works (the negative spacing cancels), so the function runs to completion and returns
        # a plausible surface with the north/south sign INVERTED -- exactly the conclusion-flipping
        # failure the Notes below warn about. Refuse instead.
        raise ValueError('gx and gy must be ascending; a descending axis silently inverts the '
                         'displacement sign')
    s = int(round(max_shift_km * 1000.0 / res))
    step = max(1, int(round(step_km * 1000.0 / res)))
    jx = nearest_indices(gx, sx)
    jy = nearest_indices(gy, sy)
    used = (obs > 0) & (jx >= s) & (jx < len(gx) - s) & (jy >= s) & (jy < len(gy) - s)
    for i in np.where(used)[0]:
        box = field[jy[i] - s:jy[i] + s + 1, jx[i] - s:jx[i] + s + 1]
        if not (np.isfinite(box).all() and (box > 0).all()):
            used[i] = False
    if used.sum() < MIN_GAUGES_FOR_IMPROVEMENT:
        return None, None, used
    # Built outward from 0 so the no-displacement hypothesis is ALWAYS scored. A plain
    # arange(-s, s+1, step) omits zero whenever step does not divide s -- the one shift a
    # displacement study must never fail to evaluate.
    half = np.arange(step, s + 1, step)
    offs = np.concatenate([-half[::-1], [0], half])
    objective = np.full((len(offs), len(offs)), np.nan)
    lo = np.log(obs[used])
    for a, v in enumerate(offs):       # rows: dy (north)
        for b, u in enumerate(offs):   # cols: dx (east)
            vals = field[jy[used] + v, jx[used] + u]
            objective[a, b] = float(np.mean((np.log(vals) - lo) ** 2))
    return offs * res / 1000.0, objective, used
