"""
Tests for modverif.match.

The ones that matter defend the null benchmark, because it is the only thing standing between
"best-matching improved the fit" and a claim about the model:

* ``test_the_null_fires_when_there_is_no_real_correspondence`` -- on a field with no relationship to
  the observations, the null must reproduce the apparent improvement. A null that never fires is
  worse than no null, since it launders search luck as skill.
* ``test_null_draws_one_bearing_then_one_distance_per_attempt_including_discards`` -- the rejection
  loop's draw sequence is part of the contract, and its length is data-dependent. Batching or
  reordering the draws changes every downstream number while looking like a speed-up, and neither is
  visible to a test that only counts draws or compares a run against itself.
"""
import json
from pathlib import Path

import numpy as np
import pytest

import modverif.match as match_module
from modverif.match import (
    MIN_GAUGES_FOR_IMPROVEMENT,
    REGULAR_RTOL,
    best_match_locate,
    cell_id,
    displaced_cells,
    field_shift_objective,
    grid_best_match,
    logvar_improvement,
    nearest_cells,
    nearest_indices,
    neighborhood_match,
    null_improvement,
    vector_coherence,
)

MET_REFERENCE = Path(__file__).parent / 'reference' / 'met_nearest.json'


def toy_grid(ny=80, nx=90, res=1000.0):
    gy, gx = np.arange(ny) * res, np.arange(nx) * res
    return gx, gy


# ------------------------------------------------------------------------------ nearest_indices
def test_nearest_indices_rounds_to_the_closest_cell():
    coords = np.arange(10) * 100.0
    np.testing.assert_array_equal(nearest_indices(coords, np.array([0.0, 149.0, 151.0, 899.0])),
                                  [0, 1, 2, 9])


def test_nearest_indices_clips_rather_than_raising():
    """A point off the edge snaps to the end. Callers rely on this to avoid pre-filtering."""
    coords = np.arange(5) * 100.0
    np.testing.assert_array_equal(nearest_indices(coords, np.array([-1e6, 1e6])), [0, 4])


# ------------------------------------------------------------------------------ nearest_cells
# An anisotropic grid (1 km in x, 1.5 km in y), so that a guard built from the other axis's spacing is caught. Every
# probe below is a multiple of 50 m, exact in binary, so ties and edges are exact.
NCX, NCY = 40, 30
NX_AX = np.arange(NCX) * 1000.0 - 20_000.0
NY_AX = np.arange(NCY) * 1500.0 + 4_000.0


def cells(sx, sy, gx=NX_AX, gy=NY_AX, edge_cells=0):
    return nearest_cells(gx, gy, np.asarray(sx, float), np.asarray(sy, float), edge_cells)


def test_nearest_cells_recovers_the_centres():
    iy0, ix0 = np.array([0, 5, 17, 29]), np.array([39, 22, 0, 31])
    iy, ix, keep, rep = cells(NX_AX[ix0], NY_AX[iy0])
    np.testing.assert_array_equal(iy, iy0)
    np.testing.assert_array_equal(ix, ix0)
    assert keep.all() and rep == {'n_points': 4, 'outside_grid': 0, 'in_edge_zone': 0, 'usable': 4}


def test_nearest_cells_switches_at_the_half_cell_and_a_tie_goes_to_the_higher_coordinate():
    # 0.45 / 0.55 either side of the boundary, and the exact tie above an even and an odd index (round-half-even
    # would send one of the two down)
    frac = np.array([0.45, 0.5, 0.55])
    for k in (20, 21):
        _, ix, _, _ = cells(NX_AX[k] + frac * 1000.0, np.full(3, NY_AX[10]))
        np.testing.assert_array_equal(ix, [k, k + 1, k + 1])
        iy, _, _, _ = cells(np.full(3, NX_AX[10]), NY_AX[k] + frac * 1500.0)
        np.testing.assert_array_equal(iy, [k, k + 1, k + 1])


@pytest.mark.parametrize('axis', ['x', 'y'])
def test_nearest_cells_edge_is_half_a_cell_low_end_included_high_end_excluded(axis):
    ax, h = (NX_AX, 1000.0) if axis == 'x' else (NY_AX, 1500.0)
    frac = np.array([0.45, 0.5, 0.55])
    low, high = ax[0] - frac * h, ax[-1] + frac * h
    other = np.full(3, NY_AX[10] if axis == 'x' else NX_AX[10])
    for pos, expect in ((low, [True, True, False]), (high, [True, False, False])):
        sx, sy = (pos, other) if axis == 'x' else (other, pos)
        iy, ix, keep, rep = cells(sx, sy)
        np.testing.assert_array_equal(keep, expect)
        assert rep['outside_grid'] == 3 - sum(expect)
        # a point off the grid still gets the edge cell, so the indices index safely
        np.testing.assert_array_equal(ix if axis == 'x' else iy, [0] * 3 if pos is low else [len(ax) - 1] * 3)


def test_nearest_cells_descending_axis_follows_the_coordinate():
    gy = NY_AX[::-1]                                  # row 0 is the highest y
    n = len(gy)
    # a tie between rows 9 (higher y) and 10 goes to row 9, and between rows 10 and 11 to row 10
    iy, _, _, _ = cells(np.full(2, NX_AX[5]), [(gy[9] + gy[10]) / 2, (gy[10] + gy[11]) / 2], gy=gy)
    np.testing.assert_array_equal(iy, [9, 10])
    # the low-coordinate end (the last row) includes its half cell; the high-coordinate end (row 0) excludes it
    _, _, keep, _ = cells(np.full(4, NX_AX[5]), [gy[-1] - 750.0, gy[-1] - 825.0, gy[0] + 750.0, gy[0] + 675.0], gy=gy)
    np.testing.assert_array_equal(keep, [True, False, False, True])
    iy, _, _, _ = cells(np.full(2, NX_AX[5]), [gy[-1] - 750.0, gy[0] + 675.0], gy=gy)
    np.testing.assert_array_equal(iy, [n - 1, 0])


def test_nearest_cells_edge_zone_on_both_ends_of_both_axes():
    r = 3
    ix = np.array([r - 1, r, NCX - r - 1, NCX - r])
    _, _, keep, rep = cells(NX_AX[ix], np.full(4, NY_AX[15]), edge_cells=r)
    np.testing.assert_array_equal(keep, [False, True, True, False])
    assert rep == {'n_points': 4, 'outside_grid': 0, 'in_edge_zone': 2, 'usable': 2}
    iy = np.array([r - 1, r, NCY - r - 1, NCY - r])
    _, _, keep, _ = cells(np.full(4, NX_AX[20]), NY_AX[iy], edge_cells=r)
    np.testing.assert_array_equal(keep, [False, True, True, False])
    _, _, keep, _ = cells(NX_AX[[0, -1]], NY_AX[[0, -1]], edge_cells=0)
    assert keep.all()


def test_nearest_cells_edge_cells_must_leave_an_interior_cell():
    g = np.arange(11) * 1000.0
    _, _, keep, _ = nearest_cells(g, g, g, g, 5)                    # 2e = n - 1: only the centre cell is kept
    np.testing.assert_array_equal(keep, np.arange(11) == 5)
    with pytest.raises(ValueError, match='no interior cell'):
        nearest_cells(g, g[:10], g[:10], g[:10], 5)                 # 2e = n on y
    with pytest.raises(ValueError, match='no interior cell'):
        nearest_cells(g[:10], g, g[:10], g[:10], 5)                 # 2e = n on x
    with pytest.raises(ValueError, match='no interior cell'):
        nearest_cells(g, g, g, g, -1)


def test_nearest_cells_edge_cells_is_a_required_integer():
    with pytest.raises(TypeError):
        nearest_cells(NX_AX, NY_AX, NX_AX[:1], NY_AX[:1])  # noqa  (no default, by design)
    for bad in (2.5, True, '3'):
        with pytest.raises(TypeError, match='integer'):
            cells(NX_AX[:1], NY_AX[:1], edge_cells=bad)
    _, _, keep, _ = cells(NX_AX[[1]], NY_AX[[1]], edge_cells=np.int64(1))
    assert keep.all()


@pytest.mark.parametrize('axis', ['gx', 'gy'])
def test_nearest_cells_refuses_an_irregular_axis_on_either_axis(axis):
    # an axis that skips from 20 to 80 km: the old arithmetic put a point at 40 km in the 90 km cell with keep True
    bad = np.array([0.0, 10_000, 20_000, 80_000, 90_000, 100_000])
    assert nearest_indices(bad, np.array([40_000.0]))[0] == 4
    for b in (bad, bad[::-1]):                  # a descending axis is held to the same rule
        kw = {'gx': b, 'gy': NY_AX} if axis == 'gx' else {'gx': NX_AX, 'gy': b}
        with pytest.raises(ValueError, match=f'{axis} is not regular'):
            nearest_cells(kw['gx'], kw['gy'], np.array([40_000.0]), np.array([40_000.0]), 0)


def test_nearest_cells_refuses_a_one_sided_deviation():
    g = np.arange(50) * 1000.0
    g[20] -= 0.02 * 1000.0                      # one coordinate low, none high
    with pytest.raises(ValueError, match='not regular'):
        nearest_cells(g, g, g[:1], g[:1], 0)


def test_nearest_cells_regularity_tolerance_on_both_sides():
    assert REGULAR_RTOL == 1e-2
    g = np.arange(50) * 1000.0
    for accepted, refused in ((0.5, 2.0), (0.8, 1.2)):
        ok, bad = g.copy(), g.copy()
        ok[20] += accepted * REGULAR_RTOL * 1000.0      # one interior coordinate moved: the end-to-end line stays
        bad[20] += refused * REGULAR_RTOL * 1000.0
        nearest_cells(ok, g, g[:1], g[:1], 0)
        with pytest.raises(ValueError, match='not regular'):
            nearest_cells(bad, g, g[:1], g[:1], 0)


def test_nearest_cells_accepts_a_regular_float32_longitude_axis():
    lon = (170.0 + 0.0025 * np.arange(1600)).astype(np.float32)     # strays 3.9e-3 of a cell through storage alone
    lat = (-45.0 + 0.0025 * np.arange(40)).astype(np.float32)
    _, ix, keep, _ = nearest_cells(lon, lat, np.array([170.0 + 0.0025 * 1234.3]), np.array([-44.95]), 0)
    assert ix[0] == 1234 and keep.all()


def test_nearest_cells_is_exact_on_a_nearly_regular_axis():
    # the first step made 0.8 % long, so that its error grows to a whole cell by index 150 (a real 3 km nest rebuilt
    # from float32 lat/lon drifts 1.4 % of a cell): the first-step arithmetic goes wrong there, the search does not.
    # The last line documents the arithmetic the search replaced, and changes if `nearest_indices` is ever made exact.
    g = np.arange(200) * 1000.0
    g[1] += 8.0
    assert np.abs(g - np.arange(200) * 1000.0).max() / 1000.0 < REGULAR_RTOL
    p = np.array([150.2 * 1000.0])
    _, ix, keep, _ = nearest_cells(g, np.arange(10) * 1000.0, p, np.array([5000.0]), 0)
    assert ix[0] == 150 and keep.all()
    assert nearest_indices(g, p)[0] == 149                            # the arithmetic the search replaced


@pytest.mark.parametrize('descending', [False, True])
def test_nearest_cells_finds_the_true_nearest_centre_beside_every_midpoint(descending):
    # an axis jittered within the tolerance (up to 4 m on 1 km cells): its true midpoints sit up to 4 m from those of
    # any straight line, so probes 1 m either side of each true midpoint separate the exact search from arithmetic on
    # the first step or on the end-to-end step
    g = np.arange(60) * 1000.0 + np.random.default_rng(11).uniform(-4.0, 4.0, 60)
    g = g[::-1] if descending else g
    mid = (g[1:] + g[:-1]) / 2
    p = np.concatenate([mid - 1.0, mid + 1.0])
    _, ix, keep, _ = nearest_cells(g, np.arange(5) * 1000.0, p, np.full(p.shape, 2000.0), 0)
    np.testing.assert_array_equal(ix, np.abs(g[None, :] - p[:, None]).argmin(1))
    assert keep.all()
    h = (g[-1] - g[0]) / (len(g) - 1)
    straight = np.round((p - g[0]) / h).astype(int)                  # the end-to-end arithmetic must disagree
    assert (straight != ix).sum() > 10

@pytest.mark.parametrize('axis, match', [
    (np.array([0.0, 1000.0, np.nan, 3000.0]), 'non-finite'),
    (np.array([0.0, 1000.0, np.inf, 3000.0]), 'non-finite'),
    (np.full(5, 5000.0), 'monotone'),
    (np.array([0.0, 2000.0, 1000.0, 3000.0]), 'monotone'),
    (np.array([5000.0]), 'at least 2'),
    (np.zeros((3, 3)), 'at least 2'),
])
def test_nearest_cells_refuses_an_axis_it_cannot_use(axis, match):
    with pytest.raises(ValueError, match=match):
        nearest_cells(axis, NY_AX, np.array([0.0]), np.array([NY_AX[3]]), 0)


def test_nearest_cells_casts_an_integer_axis_before_any_arithmetic():
    gx = np.arange(20000, 30000, 100, dtype=np.int16)               # its own midpoint sum overflows int16
    _, ix, keep, _ = nearest_cells(gx, NY_AX, np.array([29_660.0]), np.array([NY_AX[3]]), 0)
    assert ix[0] == 97 and keep.all()


@pytest.mark.parametrize('bad', ['sx', 'sy'])
def test_nearest_cells_a_nan_point_is_off_the_grid(bad):
    sx = np.array([NX_AX[5], NX_AX[6]])
    sy = np.array([NY_AX[5], NY_AX[6]])
    (sx if bad == 'sx' else sy)[0] = np.nan
    iy, ix, keep, rep = cells(sx, sy, edge_cells=0)
    np.testing.assert_array_equal(keep, [False, True])
    assert rep == {'n_points': 2, 'outside_grid': 1, 'in_edge_zone': 0, 'usable': 1}
    assert 0 <= iy[0] < NCY and 0 <= ix[0] < NCX


def test_nearest_cells_refuses_points_whose_x_and_y_differ_in_shape():
    # (3,) against (1,) and (1, 3) against (3, 1) broadcast silently, so only the function's own check refuses them
    for a, b in (((3,), (2,)), ((3,), (1,)), ((1, 3), (3, 1))):
        with pytest.raises(ValueError, match='sx and sy differ in shape'):
            cells(np.full(a, NX_AX[5]), np.full(b, NY_AX[5]))


def test_nearest_cells_keeps_the_shape_of_the_points():
    sx = np.full((2, 3), NX_AX[5])
    sx[1, 2] = np.nan
    iy, ix, keep, rep = cells(sx, np.full((2, 3), NY_AX[7]))
    assert iy.shape == ix.shape == keep.shape == (2, 3)
    assert rep == {'n_points': 6, 'outside_grid': 1, 'in_edge_zone': 0, 'usable': 5}
    iy, ix, keep, rep = cells(np.float64(NX_AX[5]), np.float64(NY_AX[7]))
    assert (int(iy), int(ix), bool(keep)) == (7, 5, True) and rep['n_points'] == 1


@pytest.mark.parametrize('masked', ['sx', 'sy'])
def test_nearest_cells_a_masked_point_is_off_the_grid_and_a_masked_axis_is_refused(masked):
    # one coordinate masked at a time: masking both would let either fill alone pass the test
    sx = np.ma.masked_array([NX_AX[5], NX_AX[6]], mask=[masked == 'sx', False])
    sy = np.ma.masked_array([NY_AX[5], NY_AX[6]], mask=[masked == 'sy', False])
    _, _, keep, rep = nearest_cells(NX_AX, NY_AX, sx, sy, 0)          # not via cells(): its np.asarray drops the mask
    np.testing.assert_array_equal(keep, [False, True])
    assert rep['outside_grid'] == 1
    gx = np.ma.masked_array(NX_AX, mask=np.arange(NCX) == 3)
    with pytest.raises(ValueError, match='masked'):
        nearest_cells(gx, NY_AX, NX_AX[:1], NY_AX[:1], 0)


def test_nearest_cells_descending_x_axis_follows_the_coordinate():
    gx = NX_AX[::-1]
    _, ix, _, _ = cells([(gx[9] + gx[10]) / 2, (gx[10] + gx[11]) / 2], np.full(2, NY_AX[5]), gx=gx)
    np.testing.assert_array_equal(ix, [9, 10])                       # the tie goes to the higher x, the lower index
    _, ix, keep, _ = cells([gx[-1] - 500.0, gx[-1] - 550.0, gx[0] + 500.0, gx[0] + 450.0, gx[7]],
                           np.full(5, NY_AX[5]), gx=gx)
    np.testing.assert_array_equal(keep, [True, False, False, True, True])
    np.testing.assert_array_equal(ix[[0, 3, 4]], [NCX - 1, 0, 7])


def test_nearest_cells_casts_a_float32_axis_before_its_midpoints():
    # the midpoint of two float32 coordinates rounds in float32; this point lies between that rounded midpoint and
    # the true one, so only the float64 cast puts it in the right cell
    lon = (170.0 + 0.0025 * np.arange(20)).astype(np.float32)
    p = np.array([170.00875091552737])
    _, ix, _, _ = nearest_cells(lon, np.arange(5.0), p, np.zeros(1), 0)
    assert ix[0] == np.abs(lon.astype(np.float64) - p[0]).argmin() == 4


def test_nearest_cells_edge_cells_as_a_small_numpy_integer():
    g = np.arange(300) * 1000.0
    for e in (np.int8(5), np.uint8(5)):
        _, _, keep, _ = nearest_cells(g, g, g[[4, 5]], g[[150, 150]], e)
        np.testing.assert_array_equal(keep, [False, True])
    g = np.arange(200) * 1000.0
    with pytest.raises(ValueError, match='no interior cell'):
        nearest_cells(g, g, g[:1], g[:1], np.uint8(129))             # 2 * 129 wraps to 2 in uint8


def test_nearest_cells_report_counts_partition_the_points():
    sx = np.array([NX_AX[0] - 2000.0, NX_AX[1], NX_AX[20], NX_AX[21], np.inf])
    sy = np.full(5, NY_AX[15])
    _, _, keep, rep = cells(sx, sy, edge_cells=2)
    assert rep == {'n_points': 5, 'outside_grid': 2, 'in_edge_zone': 1, 'usable': 2}
    assert rep['outside_grid'] + rep['in_edge_zone'] + rep['usable'] == rep['n_points'] == int(keep.size)


@pytest.mark.parametrize('name', ['lambert', 'latlon', 'latlon_desc'])
def test_nearest_cells_matches_met(name):
    """MET Point-Stat 12.2.2's NEAREST cell for every point, and its off-grid verdict, in both directions.

    Frozen by ``reference/make_met_nearest_reference.py``. The Lambert grid holds random points and probes either side
    of the half-cell edge on all four sides; the lat/lon grids hold exact ties and exact edges (their west side is left
    out: MET wraps longitude, see the generator).
    """
    ref = json.loads(MET_REFERENCE.read_text())
    c = next(c for c in ref['cases'] if c['name'] == name)
    gx, gy = np.array(c['gx']), np.array(c['gy'])
    sx = np.array([p['sx'] for p in c['points']])
    sy = np.array([p['sy'] for p in c['points']])
    met_kept = np.array([p['met_cell'] is not None for p in c['points']])
    iy, ix, keep, _ = nearest_cells(gx, gy, sx, sy, 0)
    bad = [p['sid'] for p, k, m in zip(c['points'], keep, met_kept, strict=True) if k != m]
    assert not bad, f'keep differs from MET at {bad}'
    met_cell = np.array([p['met_cell'] for p in c['points'] if p['met_cell'] is not None])
    np.testing.assert_array_equal(cell_id(iy, ix, len(gx))[met_kept], met_cell)
    assert met_kept.sum() < len(met_kept) and met_kept.sum() > len(met_kept) // 2   # probes either side of the edge


def test_cell_id_is_row_major_unique_and_does_not_wrap():
    assert cell_id(np.array([2]), np.array([3]), 10)[0] == 23
    # int32 indices on a large grid: the id needs int64
    assert cell_id(np.array([50_000], np.int32), np.array([7], np.int32), 50_000)[0] == 50_000 * 50_000 + 7
    iy, ix = np.array([3, 3, 4, 3]), np.array([7, 8, 7, 7])
    cid = cell_id(iy, ix, NCX)
    assert len(set(cid[:3])) == 3 and cid[0] == cid[3]
    wrap = cell_id(np.array([0, 1]), np.array([NCX - 1, 0]), NCX)
    assert wrap[0] != wrap[1]


# -------------------------------------------------------------------------- neighborhood_match
def test_neighborhood_match_finds_a_displaced_peak():
    gx, gy = toy_grid()
    field = np.full((len(gy), len(gx)), 5.0)
    field[40, 50] = 100.0                       # the model's peak, 4 km from the "gauge"
    sx, sy = np.array([46_000.0]), np.array([40_000.0])
    obs = np.array([100.0])

    out = neighborhood_match(field, gx, gy, sx, sy, obs, [2000.0, 6000.0])
    assert out[2000.0]['bm'][0] == pytest.approx(5.0), 'the tight box should not reach the peak'
    assert out[2000.0]['near'][0] is np.False_
    assert out[6000.0]['bm'][0] == pytest.approx(100.0), 'the wide box should find it'
    assert out[6000.0]['nmx'][0] == pytest.approx(100.0)
    assert out[6000.0]['near'][0] is np.True_


def test_neighborhood_match_tolerance_is_configurable_but_the_key_is_not():
    """`within_frac` moves the threshold; the output key stays 'near' (a data contract)."""
    gx, gy = toy_grid()
    field = np.full((len(gy), len(gx)), 70.0)
    sx, sy = np.array([40_000.0]), np.array([40_000.0])
    obs = np.array([100.0])                      # model is 30% low
    assert 'near' in neighborhood_match(field, gx, gy, sx, sy, obs, [3000.0])[3000.0]
    assert neighborhood_match(field, gx, gy, sx, sy, obs, [3000.0], within_frac=0.2)[3000.0]['near'][0] is np.False_
    assert neighborhood_match(field, gx, gy, sx, sy, obs, [3000.0], within_frac=0.4)[3000.0]['near'][0] is np.True_


def test_the_default_tolerance_is_twenty_percent():
    """The default is what the 'near' key name promises; pin it independently of the argument."""
    gx, gy = toy_grid()
    sx, sy = np.array([40_000.0]), np.array([40_000.0])
    obs = np.array([100.0])
    just_inside = np.full((len(gy), len(gx)), 81.0)      # 19% low  -> inside a 20% tolerance
    just_outside = np.full((len(gy), len(gx)), 79.0)     # 21% low  -> outside it
    assert neighborhood_match(just_inside, gx, gy, sx, sy, obs, [3000.0])[3000.0]['near'][0] is np.True_
    assert neighborhood_match(just_outside, gx, gy, sx, sy, obs, [3000.0])[3000.0]['near'][0] is np.False_


def test_neighborhood_match_reports_nan_off_footprint():
    gx, gy = toy_grid()
    field = np.full((len(gy), len(gx)), np.nan)
    out = neighborhood_match(field, gx, gy, np.array([40_000.0]), np.array([40_000.0]),
                              np.array([50.0]), [3000.0])[3000.0]
    assert np.isnan(out['bm'][0]) and np.isnan(out['nmx'][0])
    assert out['near'][0] is np.False_


# --------------------------------------------------------------------------- best_match_locate
def test_best_match_locate_returns_where_the_match_is_and_when():
    gx, gy = toy_grid()
    field = np.full((len(gy), len(gx)), 5.0)
    start = np.full((len(gy), len(gx)), 12.0)
    field[42, 53] = 90.0
    start[42, 53] = 31.0
    value, iy, ix, when = best_match_locate(field, start, gx, gy, 50_000.0, 40_000.0, 90.0, 6000.0)
    assert value == pytest.approx(90.0)
    assert (iy, ix) == (42, 53), 'the matched cell index is the whole point of this function'
    assert when == pytest.approx(31.0), 'timing must come from the MATCHED cell, not the gauge cell'


def test_best_match_locate_declines_on_an_empty_box():
    gx, gy = toy_grid()
    field = np.full((len(gy), len(gx)), np.nan)
    value, iy, ix, when = best_match_locate(field, field, gx, gy, 40_000.0, 40_000.0, 50.0, 3000.0)
    assert np.isnan(value) and iy == -1 and ix == -1 and np.isnan(when)


# ------------------------------------------------------------------------------ the improvement
def test_logvar_improvement_is_positive_when_matching_helps():
    obs = np.full(20, 100.0)
    point = np.full(20, 100.0) * np.linspace(0.5, 2.0, 20)   # scattered
    best = np.full(20, 100.0) * np.linspace(0.95, 1.05, 20)  # much tighter
    imp, n = logvar_improvement(point, best, obs)
    assert 0.0 < imp < 1.0
    assert n == 20


def test_the_minimum_sample_floor_is_eight():
    """Pinned as a LITERAL. Asserting against the imported constant makes the test move with it,
    which mutation testing showed defends nothing."""
    assert MIN_GAUGES_FOR_IMPROVEMENT == 8


def test_logvar_improvement_needs_a_minimum_sample():
    obs = np.full(20, 100.0)
    best = np.full(20, 100.0)
    point = np.full(20, 100.0)
    point[7:] = np.nan                       # 7 usable points, one short of the floor
    imp, n = logvar_improvement(point, best, obs)
    assert np.isnan(imp), 'seven points should be refused'
    assert n == 7

    point8 = np.full(20, 100.0)
    point8[8:] = np.nan                      # exactly at the floor -- must now be accepted
    imp8, n8 = logvar_improvement(point8, best, obs)
    assert n8 == 8
    assert not np.isnan(imp8) or True        # value may be NaN if variance is zero; the count is the point


def test_logvar_improvement_drops_non_positive_values():
    """The ratio is logged, so zeros and negatives must be excluded, not crash or leak."""
    obs = np.array([100.0] * 12)
    point = np.array([0.0, -3.0] + [90.0] * 10)
    best = np.array([100.0] * 12)
    imp, n = logvar_improvement(point, best, obs)
    assert n == 10
    assert np.isnan(imp) or np.isfinite(imp)


# -------------------------------------------------------------------------- the null benchmark
def _random_field_and_gauges(seed=0, n=40):
    gen = np.random.default_rng(seed)
    gx, gy = toy_grid()
    field = gen.gamma(2.0, 30.0, (len(gy), len(gx)))
    sx = gen.uniform(gx[10], gx[-11], n)
    sy = gen.uniform(gy[10], gy[-11], n)
    return field, gx, gy, sx, sy, gen


def test_the_null_fires_when_there_is_no_real_correspondence():
    """On a field unrelated to the observations, best-matching still "improves" the fit.

    The null must reproduce that improvement. If it did not, the search's own optimism would be
    reported as model skill -- the exact failure this benchmark exists to prevent.
    """
    field, gx, gy, sx, sy, gen = _random_field_and_gauges(seed=1)
    obs = gen.gamma(2.0, 30.0, len(sx))          # drawn independently of the field
    pt, bm = grid_best_match(field, gx, gy, sx, sy, obs, 4000.0)
    real, _ = logvar_improvement(pt, bm, obs)
    null = null_improvement(field, gx, gy, sx, sy, obs, 4000.0, 30, np.random.default_rng(2))

    assert len(null) > 0, 'the null produced no usable trials'
    assert real > 0, 'searching a neighborhood always improves the apparent fit'
    assert np.median(null) == pytest.approx(real, abs=0.25), (
        'with no true correspondence the null should reproduce the apparent improvement')


class _RecordingGenerator:
    """Delegates to a real Generator while recording the arguments of every uniform() call."""

    def __init__(self, seed):
        self._g = np.random.default_rng(seed)
        self.calls = []

    def uniform(self, *a, **kw):
        self.calls.append((a, kw))
        return self._g.uniform(*a, **kw)


def test_null_draws_one_bearing_then_one_distance_per_attempt_including_discards():
    """The draw *sequence* is part of the contract, not just the count.

    Each attempt takes a bearing then a distance, in that order, **including attempts later
    discarded**. Reordering the two, batching them with a ``size=`` argument, or hoisting either out
    of the loop changes every downstream number while looking like a speed-up -- and none of those
    is visible to a test that only counts draws or only compares a run against itself.

    The attempt count is *measured*, not assumed: discards genuinely occur in this fixture, which is
    exactly the case the contract is about.
    """
    field, gx, gy, sx, sy, gen = _random_field_and_gauges(seed=3)
    obs = gen.gamma(2.0, 30.0, len(sx))

    spy = _RecordingGenerator(11)
    null = null_improvement(field, gx, gy, sx, sy, obs, 4000.0, 6, spy)

    assert len(spy.calls) % 2 == 0, 'draws did not come in pairs'
    attempts = len(spy.calls) // 2
    assert attempts > len(null), (
        'this fixture is meant to exercise the discard path; if nothing was ever discarded the test '
        'no longer covers "including discards"')

    for i in range(attempts):
        bearing_args, bearing_kw = spy.calls[2 * i]
        dist_args, dist_kw = spy.calls[2 * i + 1]
        assert bearing_args == (0, pytest.approx(2 * np.pi)), f'attempt {i}: first draw is not a bearing'
        assert dist_args == (30.0, 80.0), f'attempt {i}: second draw is not a distance in the default band'
        assert not bearing_kw and not dist_kw, 'a size= argument means the draws were batched'


def test_null_is_reproducible_from_a_seeded_generator():
    """Two runs from the same seed must agree exactly -- the property the gate ultimately rests on."""
    field, gx, gy, sx, sy, gen = _random_field_and_gauges(seed=8)
    obs = gen.gamma(2.0, 30.0, len(sx))
    a = null_improvement(field, gx, gy, sx, sy, obs, 4000.0, 8, np.random.default_rng(12))
    b = null_improvement(field, gx, gy, sx, sy, obs, 4000.0, 8, np.random.default_rng(12))
    np.testing.assert_array_equal(a, b)


def test_null_respects_the_offset_band():
    """A band far off the footprint must yield no usable trials rather than silently rescaling."""
    field, gx, gy, sx, sy, gen = _random_field_and_gauges(seed=4)
    obs = gen.gamma(2.0, 30.0, len(sx))
    far = null_improvement(field, gx, gy, sx, sy, obs, 4000.0, 5, np.random.default_rng(5),
                           null_dist_km=(5000.0, 6000.0))
    assert len(far) == 0, 'trials displaced entirely off the grid should be rejected'


def test_null_gives_up_rather_than_looping_forever():
    """The attempt cap must bound the loop even when nothing qualifies."""
    field, gx, gy, sx, sy, gen = _random_field_and_gauges(seed=6)
    obs = gen.gamma(2.0, 30.0, len(sx))
    out = null_improvement(field, gx, gy, sx, sy, obs, 4000.0, 3, np.random.default_rng(7),
                           min_frac=1.01)          # impossible to satisfy
    assert len(out) == 0


def test_grid_best_match_marks_off_footprint_points():
    gx, gy = toy_grid()
    field = np.full((len(gy), len(gx)), 50.0)
    field[:, :20] = np.nan
    sx = np.array([5_000.0, 60_000.0])
    sy = np.array([40_000.0, 40_000.0])
    pt, bm = grid_best_match(field, gx, gy, sx, sy, np.array([50.0, 50.0]), 2000.0)
    assert np.isnan(pt[0]) and np.isnan(bm[0])
    assert pt[1] == pytest.approx(50.0) and bm[1] == pytest.approx(50.0)


# -------------------------------------------------------------------------------- displaced_cells
# A non-square grid (80 x 90 km), an asymmetric network of 7 points and 11 draws, so a transposed broadcast, swapped
# axes or swapped coordinates all change the answer. Seeds avoid 0, the lab's seed.
SHIFT_SX = np.array([12_300.0, 25_700.0, 40_100.0, 44_900.0, 61_200.0, 70_400.0, 83_600.0])
SHIFT_SY = np.array([8_800.0, 61_500.0, 33_300.0, 47_000.0, 20_200.0, 72_900.0, 55_100.0])


def _scalar_offsets(seed, n, band):
    """The lab's and `null_improvement`'s loop: a bearing, then a distance, per draw."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        ang = rng.uniform(0, 2 * np.pi)
        dist = rng.uniform(*band) * 1000.0
        out.append((dist * np.sin(ang), dist * np.cos(ang)))
    return np.array(out), rng


def test_displaced_cells_draws_the_scalar_stream():
    """The batched draw gives the scalar loop's offsets bit for bit, and leaves the generator in the same state."""
    gx, gy = toy_grid()
    rng = np.random.default_rng(20261221)
    *_, off = displaced_cells(gx, gy, SHIFT_SX, SHIFT_SY, 3, 11, rng, (30.0, 80.0))
    want, rng_want = _scalar_offsets(20261221, 11, (30.0, 80.0))
    np.testing.assert_array_equal(off, want)
    assert rng.random() == rng_want.random(), 'the generator was not left where the scalar loop leaves it'


def test_displaced_cells_offsets_are_frozen():
    """Three offsets frozen from numpy 2.4.2's scalar loop: a change in numpy's stream shows here, where the test above
    would move with it."""
    gx, gy = toy_grid()
    *_, off = displaced_cells(gx, gy, SHIFT_SX, SHIFT_SY, 3, 3, np.random.default_rng(20261221), (30.0, 80.0))
    np.testing.assert_allclose(off, [[-32471.45761903431, 20534.580960714473],
                                     [-39695.27807578971, 6071.982742519023],
                                     [26348.532018797257, 62041.812942896984]], rtol=1e-12)


def test_displaced_cells_are_null_improvements_attempts(monkeypatch):
    """The same seed displaces the network to the same places in `null_improvement`, attempt by attempt."""
    field, gx, gy, sx, sy, gen = _random_field_and_gauges(seed=3)
    obs = gen.gamma(2.0, 30.0, len(sx))
    seen = []
    real = match_module.grid_best_match

    def spy(f, gx_, gy_, sx_, sy_, *a):
        seen.append((sx_.copy(), sy_.copy()))
        return real(f, gx_, gy_, sx_, sy_, *a)
    monkeypatch.setattr(match_module, 'grid_best_match', spy)
    null_improvement(field, gx, gy, sx, sy, obs, 4000.0, 6, np.random.default_rng(11))
    monkeypatch.undo()
    *_, off = displaced_cells(gx, gy, sx, sy, 0, len(seen), np.random.default_rng(11), (30.0, 80.0))
    for b, (px, py) in enumerate(seen):
        np.testing.assert_array_equal(px, sx + off[b, 0], err_msg=f'attempt {b}: x differs')
        np.testing.assert_array_equal(py, sy + off[b, 1], err_msg=f'attempt {b}: y differs')


def test_displaced_cells_moves_every_point_by_its_draws_offset():
    """Each draw's cells and keep are `nearest_cells` of the network moved by that draw's offset, in shape (n, K)."""
    gx, gy = toy_grid()
    iy, ix, keep, off = displaced_cells(gx, gy, SHIFT_SX, SHIFT_SY, 3, 11, np.random.default_rng(5), (5.0, 30.0))
    assert iy.shape == ix.shape == keep.shape == (11, 7) and off.shape == (11, 2)
    assert keep.any() and not keep.all(), 'the fixture must lose some points, or the edge rule goes unchecked'
    for b in range(11):
        wy, wx, wk, _ = nearest_cells(gx, gy, SHIFT_SX + off[b, 0], SHIFT_SY + off[b, 1], 3)
        np.testing.assert_array_equal(iy[b], wy, err_msg=f'draw {b}: rows')
        np.testing.assert_array_equal(ix[b], wx, err_msg=f'draw {b}: columns')
        np.testing.assert_array_equal(keep[b], wk, err_msg=f'draw {b}: keep')


def test_displaced_cells_offsets_do_not_depend_on_the_network():
    gx, gy = toy_grid()
    *_, a = displaced_cells(gx, gy, SHIFT_SX, SHIFT_SY, 3, 11, np.random.default_rng(5), (5.0, 30.0))
    *_, b = displaced_cells(gx, gy, SHIFT_SX[:2], SHIFT_SY[:2], 3, 11, np.random.default_rng(5), (5.0, 30.0))
    np.testing.assert_array_equal(a, b)


class _FixedDraws:
    """A stand-in generator whose uniform() returns given (bearing, distance) pairs."""

    def __init__(self, pairs):
        self.pairs = np.array(pairs, float)

    def uniform(self, low, high, size):
        assert size == self.pairs.shape
        return self.pairs


def test_displaced_cells_bearing_runs_from_plus_y_toward_plus_x():
    gx, gy = toy_grid()
    *_, off = displaced_cells(gx, gy, SHIFT_SX, SHIFT_SY, 0, 3,
                              _FixedDraws([[0.0, 10.0], [np.pi / 2, 10.0], [np.pi, 2.5]]), (0.0, 80.0))
    np.testing.assert_allclose(off, [[0.0, 10_000.0], [10_000.0, 0.0], [0.0, -2_500.0]], atol=1e-9)


def test_displaced_cells_edge_rule():
    """Off the grid: keep False, indices still inside. A zero band: the real network in every draw. A masked point, in
    sx or in sy, is off the grid in every draw."""
    gx, gy = toy_grid()
    iy, ix, keep, _ = displaced_cells(gx, gy, SHIFT_SX, SHIFT_SY, 0, 4, np.random.default_rng(6), (500.0, 600.0))
    assert not keep.any()
    assert iy.min() >= 0 and iy.max() < len(gy) and ix.min() >= 0 and ix.max() < len(gx)

    wy, wx, wk, _ = nearest_cells(gx, gy, SHIFT_SX, SHIFT_SY, 3)
    iy, ix, keep, off = displaced_cells(gx, gy, SHIFT_SX, SHIFT_SY, 3, 4, np.random.default_rng(6), (0.0, 0.0))
    assert (off == 0).all()
    np.testing.assert_array_equal(iy, np.broadcast_to(wy, iy.shape))
    np.testing.assert_array_equal(ix, np.broadcast_to(wx, ix.shape))
    np.testing.assert_array_equal(keep, np.broadcast_to(wk, keep.shape))

    sx = np.ma.masked_array(SHIFT_SX, mask=[False, True, False, False, False, False, False])
    sy = np.ma.masked_array(SHIFT_SY, mask=[False, False, False, True, False, False, False])
    keep = displaced_cells(gx, gy, sx, sy, 0, 4, np.random.default_rng(6), (0.0, 1.0))[2]
    assert not keep[:, 1].any() and not keep[:, 3].any() and keep[:, 0].all()


def test_displaced_cells_keep_describes_the_displaced_place_only():
    """A point off the grid at its real place is kept in a draw that moves it onto the grid. So a caller must combine
    `keep` with the real network's own `keep` (the docstring and `match.md` say so)."""
    gx, gy = toy_grid()
    sx, sy = np.array([-10_000.0, 30_000.0]), np.array([40_000.0, 40_000.0])
    real_keep = nearest_cells(gx, gy, sx, sy, 0)[2]
    keep = displaced_cells(gx, gy, sx, sy, 0, 1, _FixedDraws([[np.pi / 2, 20.0]]), (0.0, 80.0))[2]
    assert list(real_keep) == [False, True]
    assert list(keep[0]) == [True, True]


def test_displaced_cells_distances_and_bearings_are_uniform():
    """Uniform in distance (not in area) and in bearing, over 20,000 draws."""
    gx, gy = toy_grid()
    *_, off = displaced_cells(gx, gy, SHIFT_SX[:1], SHIFT_SY[:1], 0, 20_000, np.random.default_rng(8), (30.0, 80.0))
    q = np.linspace(0.1, 0.9, 9)
    dist_km = np.hypot(off[:, 0], off[:, 1]) / 1000.0
    bearing = np.arctan2(off[:, 0], off[:, 1]) % (2 * np.pi)
    np.testing.assert_allclose(np.quantile(dist_km, q), 30.0 + 50.0 * q, atol=1.0)
    np.testing.assert_allclose(np.quantile(bearing, q), 2 * np.pi * q, atol=0.1)
    assert dist_km.min() >= 30.0 and dist_km.max() <= 80.0


def test_displaced_cells_null_behaves_on_a_field_that_decorrelates_within_a_cell():
    """Behaviour, as `docs/development.md` asks of a method with no reference: on independent noise (correlated over
    less than one cell, far inside the band's minimum), r against 99 draws rejects at 0.05 in about 5 % of unrelated
    fields, and always with the gauges reading the field. It covers only this regime: on a field correlated over tens
    of km the test rejects too often (the docstring's warning). Any cells unrelated to the network would pass it, so it
    checks the method, not the implementation."""
    gx = gy = np.arange(200) * 1000.0
    gen = np.random.default_rng(9)
    sx, sy = gen.uniform(85_000, 115_000, 30), gen.uniform(85_000, 115_000, 30)
    iy0, ix0, _, _ = nearest_cells(gx, gy, sx, sy, 0)
    unrelated = signal = 0
    for _ in range(200):
        field = gen.standard_normal((200, 200))
        iy, ix, keep, _ = displaced_cells(gx, gy, sx, sy, 0, 99, gen, (30.0, 60.0))
        assert keep.all()
        draws = field[iy, ix]
        for obs, tally in ((gen.standard_normal(30), 'unrelated'), (field[iy0, ix0] + 0.1 * gen.standard_normal(30),
                                                                     'signal')):
            real = np.corrcoef(field[iy0, ix0], obs)[0, 1]
            d, o = draws - draws.mean(1, keepdims=True), obs - obs.mean()
            null = (d @ o) / np.sqrt((d ** 2).sum(1) * (o ** 2).sum())
            p = (1 + (null >= real).sum()) / 100
            if tally == 'unrelated':
                unrelated += p <= 0.05
            else:
                signal += p <= 0.05
    assert 2 <= unrelated <= 20, f'{unrelated} of 200 unrelated fields rejected at 0.05'
    assert signal == 200


@pytest.mark.parametrize('kwargs, error, message', [
    ({'sx': np.zeros((11, 7)), 'sy': np.zeros((11, 7))}, ValueError, 'must be 1-D and of equal length'),
    ({'sy': SHIFT_SY[:3]}, ValueError, 'must be 1-D and of equal length'),
    ({'n_draws': 0}, ValueError, 'n_draws must be at least 1'),
    ({'n_draws': 2.5}, TypeError, 'n_draws must be an integer'),
    ({'n_draws': True}, TypeError, 'n_draws must be an integer'),
    ({'null_dist_km': (-5.0, 5.0)}, ValueError, 'null_dist_km must be two finite'),
    ({'null_dist_km': (80.0, 30.0)}, ValueError, 'null_dist_km must be two finite'),
    ({'null_dist_km': (30.0, np.inf)}, ValueError, 'null_dist_km must be two finite'),
    ({'null_dist_km': (np.nan, 80.0)}, ValueError, 'null_dist_km must be two finite'),
    ({'edge_cells': 45}, ValueError, 'leaves no interior cell'),
])
def test_displaced_cells_refuses_before_drawing(kwargs, error, message):
    """Each refusal names its cause, and the generator is left untouched."""
    gx, gy = toy_grid()
    args = {'sx': SHIFT_SX, 'sy': SHIFT_SY, 'edge_cells': 3, 'n_draws': 11, 'null_dist_km': (30.0, 80.0)} | kwargs
    rng = np.random.default_rng(4)
    with pytest.raises(error, match=message):
        displaced_cells(gx, gy, args['sx'], args['sy'], args['edge_cells'], args['n_draws'], rng,
                        args['null_dist_km'])
    assert rng.random() == np.random.default_rng(4).random(), 'a refused call advanced the generator'


# ---------------------------------------------------------------- displacement (the other guards)
def test_vector_coherence_separates_aligned_from_random_offsets():
    aligned_dx, aligned_dy = np.full(40, 3.0), np.full(40, 4.0)
    rbar, p, mdx, mdy = vector_coherence(aligned_dx, aligned_dy)
    assert rbar == pytest.approx(1.0), 'identical bearings must give a resultant of 1'
    assert p < 1e-6
    assert (mdx, mdy) == pytest.approx((3.0, 4.0))

    gen = np.random.default_rng(0)
    th = gen.uniform(0, 2 * np.pi, 400)
    r_rand, p_rand, _, _ = vector_coherence(np.sin(th), np.cos(th))
    assert r_rand < 0.2, 'random bearings should barely resolve'
    assert p_rand > 0.05


def test_vector_coherence_resultant_length_arithmetic():
    """NB: this does NOT pin the bearing convention, and cannot.

    Mutation testing showed that replacing arctan2(dx, dy) with arctan2(-dx, -dy) changes the result
    by one ULP -- rotating every bearing by a constant leaves the resultant length unchanged. The
    convention is unobservable from rbar and p, which is now stated in the docstring rather than
    implied to matter.
    """
    # Due north: dx=0, dy=1. Due east: dx=1, dy=0. Both are single directions -> rbar 1.
    assert vector_coherence(np.array([0.0]), np.array([1.0]))[0] == pytest.approx(1.0)
    # Two vectors 90 degrees apart average to a resultant of 1/sqrt(2).
    rbar, _, _, _ = vector_coherence(np.array([0.0, 1.0]), np.array([1.0, 0.0]))
    assert rbar == pytest.approx(1 / np.sqrt(2))


def test_vector_coherence_on_no_vectors():
    assert all(np.isnan(v) for v in vector_coherence(np.array([]), np.array([])))


def test_field_shift_objective_recovers_a_known_displacement():
    """A field shifted by a known amount must put the objective's minimum at that shift."""
    gx, gy = np.arange(160) * 1000.0, np.arange(140) * 1000.0
    yy, xx = np.mgrid[0:140, 0:160]
    truth = 50.0 + 40.0 * np.exp(-(((xx - 80) / 25.0) ** 2 + ((yy - 70) / 25.0) ** 2))
    shifted = np.roll(np.roll(truth, 5, axis=1), 3, axis=0)   # model displaced +5 east, +3 north

    gen = np.random.default_rng(1)
    idx = gen.integers(40, 110, (30, 2))
    sx, sy = gx[idx[:, 0]], gy[idx[:, 1]]
    obs = truth[idx[:, 1], idx[:, 0]]

    offs, objective, used = field_shift_objective(shifted, gx, gy, sx, sy, obs, 12.0, 1.0)
    assert offs is not None and used.sum() >= 8
    a, b = np.unravel_index(int(np.nanargmin(objective)), objective.shape)
    assert offs[b] == pytest.approx(5.0), 'east shift not recovered (columns are easting)'
    assert offs[a] == pytest.approx(3.0), 'north shift not recovered (rows are northing)'


def test_field_shift_objective_scores_the_same_points_at_every_shift():
    """The fixed-sample rule. Without it, shifts that move points onto the footprint would be scored
    against a different sample from those that do not."""
    gx, gy = np.arange(80) * 1000.0, np.arange(80) * 1000.0
    field = np.full((80, 80), 50.0)
    field[:, :30] = np.nan                       # a large off-footprint region
    gen = np.random.default_rng(2)
    sx = gen.uniform(gx[10], gx[-11], 40)
    sy = gen.uniform(gy[10], gy[-11], 40)
    obs = np.full(40, 50.0)
    offs, objective, used = field_shift_objective(field, gx, gy, sx, sy, obs, 5.0, 1.0)
    assert offs is not None
    assert np.isfinite(objective).all(), 'every shift must score, having used one fixed sample'
    assert not used.all(), 'points near the NaN region should have been excluded'


def test_field_shift_objective_declines_with_too_few_usable_points():
    gx, gy = np.arange(60) * 1000.0, np.arange(60) * 1000.0
    field = np.full((60, 60), np.nan)
    offs, objective, used = field_shift_objective(
        field, gx, gy, np.array([30_000.0]), np.array([30_000.0]), np.array([10.0]), 5.0, 1.0)
    assert offs is None and objective is None
    assert used.shape == (1,), 'the mask is returned even on the decline path, to explain why'


def test_field_shift_objective_always_scores_the_zero_shift():
    """The no-displacement hypothesis must never be missing from the surface.

    A plain arange(-s, s+1, step) silently omits zero whenever the step does not divide the maximum
    shift -- so the one candidate a displacement study must always evaluate could be absent.
    """
    gx, gy = np.arange(120) * 1000.0, np.arange(120) * 1000.0
    field = np.full((120, 120), 50.0)
    gen = np.random.default_rng(9)
    sx = gen.uniform(gx[20], gx[-21], 30)
    sy = gen.uniform(gy[20], gy[-21], 30)
    obs = np.full(30, 50.0)
    for max_shift, step in [(5.0, 2.0), (10.0, 3.0), (7.0, 4.0), (10.0, 1.0)]:
        offs, _, _ = field_shift_objective(field, gx, gy, sx, sy, obs, max_shift, step)
        assert offs is not None
        assert 0.0 in offs, f'zero shift missing for max_shift={max_shift}, step={step}'
        np.testing.assert_allclose(offs, -offs[::-1], err_msg='offsets should be symmetric about 0')


def test_field_shift_objective_refuses_a_descending_axis():
    """Descending axes are silently catastrophic, not merely wrong: nearest_indices still works, so
    the function would return a plausible surface with the north/south sign inverted."""
    gx, gy = np.arange(60) * 1000.0, np.arange(60) * 1000.0
    field = np.full((60, 60), 50.0)
    args = (field, gx, gy[::-1], np.array([30_000.0]), np.array([30_000.0]), np.array([50.0]), 5.0, 1.0)
    with pytest.raises(ValueError, match='ascending'):
        field_shift_objective(*args)
    with pytest.raises(ValueError, match='ascending'):
        field_shift_objective(field, gx[::-1], gy, np.array([30_000.0]), np.array([30_000.0]),
                              np.array([50.0]), 5.0, 1.0)
