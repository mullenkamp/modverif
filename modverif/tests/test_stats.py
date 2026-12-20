"""
Tests for modverif.stats.

``test_permutation_pvalue_is_never_zero`` and the ``side`` tests matter most: a p-value of 0 is never
true, and calling the default on a test with a negative prior reports very nearly its complement --
a wrong answer that looks entirely reasonable.

The ``maxt_adjust`` tests rest on two things a plausible wrong p cannot pass: GET's frozen values, and the exact number
of rejections when every set of an exchangeable family takes the observed's place in turn.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from modverif.stats import eta_squared, holm_adjust, maxt_adjust, permutation_pvalue

GET = json.loads((Path(__file__).parent / 'reference' / 'maxt_get.json').read_text())


# ----------------------------------------------------------------------------------- holm_adjust
def test_holm_adjust_matches_a_worked_example():
    # m=4. Sorted: .01(x4=.04) .02(x3=.06) .03(x2=.06) .04(x1=.04 -> held at .06 by monotonicity)
    np.testing.assert_allclose(holm_adjust([0.01, 0.02, 0.03, 0.04]), [0.04, 0.06, 0.06, 0.06])


def test_holm_adjust_preserves_input_order():
    scrambled = holm_adjust([0.04, 0.01, 0.03, 0.02])
    np.testing.assert_allclose(scrambled, [0.06, 0.04, 0.06, 0.06])


def test_holm_adjust_is_monotone_and_capped():
    p = np.array([0.001, 0.2, 0.5, 0.9, 0.95])
    adj = holm_adjust(p)
    assert (adj <= 1.0).all(), 'an adjusted p-value above 1 is meaningless'
    assert (adj >= p).all(), 'adjustment must never make a p-value more significant'
    assert (np.diff(adj[np.argsort(p)]) >= 0).all(), 'step-down monotonicity violated'


def test_holm_adjust_is_less_conservative_than_bonferroni():
    """The reason to prefer it -- same family-wise guarantee, uniformly more power."""
    p = np.array([0.01, 0.02, 0.03, 0.04])
    assert (holm_adjust(p) <= len(p) * p + 1e-12).all()
    assert (holm_adjust(p) < len(p) * p).any(), 'Holm should be strictly better somewhere'


def test_holm_adjust_on_a_single_value_is_the_identity():
    np.testing.assert_allclose(holm_adjust([0.031]), [0.031])


# ---------------------------------------------------------------------------- permutation_pvalue
def test_permutation_pvalue_is_never_zero():
    """The add-one correction. A p of exactly 0 would claim more resolution than the null sample has."""
    null = np.zeros(99)
    p = permutation_pvalue(1e6, null)
    assert p > 0
    assert p == pytest.approx(1 / 100)


def test_permutation_pvalue_counts_ties_as_extreme():
    null = np.array([1.0, 2.0, 3.0, 3.0])
    assert permutation_pvalue(3.0, null) == pytest.approx(3 / 5)


def test_permutation_pvalue_sides_are_complementary_in_the_right_direction():
    null = np.linspace(-3, 3, 199)
    high, low = 2.5, -2.5
    assert permutation_pvalue(high, null, side='greater') < 0.1
    assert permutation_pvalue(high, null, side='less') > 0.9
    assert permutation_pvalue(low, null, side='less') < 0.1
    assert permutation_pvalue(low, null, side='greater') > 0.9


def test_the_default_side_is_greater():
    """Pinned separately: a flipped default would silently invert every existing caller."""
    null = np.linspace(-3, 3, 199)
    assert permutation_pvalue(2.5, null) == permutation_pvalue(2.5, null, side='greater')
    assert permutation_pvalue(2.5, null) != permutation_pvalue(2.5, null, side='less')


def test_permutation_pvalue_rejects_an_unknown_side():
    with pytest.raises(ValueError, match='greater'):
        permutation_pvalue(1.0, np.zeros(10), side='two-sided')


# --------------------------------------------------------------------------------- eta_squared
def test_eta_squared_is_one_for_perfectly_separated_groups():
    z = np.array([1.0, 1.0, 1.0, 5.0, 5.0, 5.0])
    labels = np.array([0, 0, 0, 1, 1, 1])
    assert eta_squared(z, labels) == pytest.approx(1.0)


def test_eta_squared_is_near_zero_when_groups_carry_nothing():
    gen = np.random.default_rng(0)
    z = gen.normal(size=400)
    labels = gen.integers(0, 4, 400)
    assert eta_squared(z, labels) < 0.05


def test_eta_squared_is_nan_when_there_is_no_variance_to_explain():
    assert np.isnan(eta_squared(np.full(10, 3.0), np.arange(10)))


def test_eta_squared_rises_mechanically_with_more_groups():
    """The caveat the docstring warns about, pinned so nobody treats the raw value as evidence.

    With one group per point, eta-squared is 1 regardless of whether the grouping means anything.
    """
    gen = np.random.default_rng(1)
    z = gen.normal(size=60)
    few = eta_squared(z, gen.integers(0, 2, 60))
    every_point_its_own = eta_squared(z, np.arange(60))
    assert every_point_its_own == pytest.approx(1.0)
    assert few < every_point_its_own


def test_eta_squared_accepts_non_contiguous_labels():
    z = np.array([1.0, 1.0, 5.0, 5.0])
    assert eta_squared(z, np.array([7, 7, 99, 99])) == pytest.approx(1.0)
    assert eta_squared(z, np.array(['a', 'a', 'b', 'b'])) == pytest.approx(1.0)


# ------------------------------------------------------- refusing statistics that cannot be scored
def test_permutation_pvalue_refuses_a_non_finite_observed_statistic():
    """The most dangerous failure this function can have, so it is refused rather than scored.

    Every comparison against NaN is False, so a NaN statistic scores zero extremes and returns the
    SMALLEST reportable p-value -- on both sides at once. Before this guard, a caller whose statistic
    failed to compute (too few samples) would have printed "p = 0.001, significant".
    """
    null = np.random.default_rng(0).normal(size=999)
    for bad in (np.nan, np.inf, -np.inf):
        for side in ('greater', 'less'):
            with pytest.raises(ValueError, match='non-finite observed'):
                permutation_pvalue(bad, null, side=side)


def test_permutation_pvalue_drops_non_finite_nulls_from_both_counts():
    """A replicate that failed to compute is not evidence either way, and must not pad the
    denominator -- leaving it in deflates the p-value toward significance."""
    gen = np.random.default_rng(1)
    clean = gen.normal(size=499)
    padded = np.concatenate([clean, np.full(500, np.nan)])
    assert permutation_pvalue(0.0, padded) == pytest.approx(permutation_pvalue(0.0, clean))


def test_permutation_pvalue_refuses_an_entirely_non_finite_null():
    with pytest.raises(ValueError, match='no finite null'):
        permutation_pvalue(1.0, np.full(10, np.nan))


def test_holm_adjust_refuses_non_finite_p_values():
    """NaN propagates unpredictably through the step-down running maximum and emerges finite --
    laundering a p-value that could not be computed into one that can be reported."""
    with pytest.raises(ValueError, match='non-finite'):
        holm_adjust([0.01, np.nan, 0.03])


# ---------------------------------------------------------------------------- permutation_pvalue's tolerance
def test_permutation_pvalue_default_counts_exact_ties_only():
    """The default must not move: every published p came from it. One draw sits one rounding step below."""
    null = np.r_[np.nextafter(0.3, 0), np.zeros(98)]
    assert permutation_pvalue(0.3, null) == 1 / 100
    assert permutation_pvalue(-0.3, -null, side='less') == 1 / 100


def test_permutation_pvalue_default_keeps_the_observed_dtype():
    """At the default, the comparison is the old one exactly, even for an observed value float64 cannot hold."""
    null = np.r_[0.3, np.linspace(0.0, 0.6, 153)]
    observed = np.longdouble('0.3') + np.longdouble(1e-19)  # above 0.3 where long double is wider than float64
    assert permutation_pvalue(observed, null) == (np.sum(null >= observed) + 1) / 155


@pytest.mark.parametrize('scale', [1e-10, 0.3, 1e6])
def test_permutation_pvalue_rtol_is_relative_on_both_sides(scale):
    near, far = scale * (1 - 1e-15), scale * (1 - 1e-12)
    null = np.r_[near, far, np.full(97, scale / 2)]
    assert permutation_pvalue(scale, null, rtol=2.2e-14) == 2 / 100
    assert permutation_pvalue(-scale, -null, side='less', rtol=2.2e-14) == 2 / 100


# ----------------------------------------------------------------------------------- maxt_adjust
def rejections(sets, side='greater', **kw):
    """How many sets reject at 0.05 when each takes the observed's place in turn."""
    return sum(maxt_adjust(sets[i], np.delete(sets, i, 0), side, **kw).min() <= 0.05 for i in range(len(sets)))


@pytest.mark.parametrize('case', GET['cases'], ids=lambda c: c['name'])
@pytest.mark.parametrize('side', ['greater', 'less'])
def test_maxt_adjust_matches_get_one_sided(case, side):
    s = np.array(case['sets'])
    np.testing.assert_allclose(maxt_adjust(s[0], s[1:], side), case[side]['p'], rtol=0, atol=1e-12)


@pytest.mark.parametrize('case', GET['cases'], ids=lambda c: c['name'])
def test_maxt_adjust_on_a_mirrored_family_matches_get_two_sided(case):
    """GET's published, two-sided form: |z| over a family is the maximum over the statistics and their negatives."""
    s = np.array(case['sets'])
    p = maxt_adjust(np.r_[s[0], -s[0]], np.c_[s[1:], -s[1:]])
    assert p.min() == pytest.approx(case['two-sided']['global_p'], abs=1e-12)
    np.testing.assert_allclose(p.reshape(2, -1).min(0), case['two-sided']['p'], rtol=0, atol=1e-12)


@pytest.mark.parametrize('side', ['greater', 'less'])
def test_maxt_adjust_rejects_exactly_its_level_on_exchangeable_sets(side):
    rng = np.random.default_rng(0)
    for shape in (lambda x: x, np.exp, lambda x: x * 10.0 ** np.arange(-9, 9, 3)):
        sets = shape(rng.normal(size=(50, 6)) + rng.normal(size=(50, 1)))
        assert rejections(sets, side) == 2, 'floor(0.05 * 50) sets hold the largest maxima'


@pytest.mark.parametrize('n, offsets, scales', [(200, 0, 0), (1000, 0, 0), (200, 3, 0), (200, 0, 3)])
def test_maxt_adjust_is_exact_where_discrete_tests_tie_at_zero(n, offsets, scales):
    """20 tests that each hold two events among n sets, scored so that an event is 0 and anything else is 1. Each test
    is then shifted by up to 10**offsets, or scaled by up to 10**scales, which keeps an event at exactly 0. Every set
    with an event ties for the maximum, so its p is the share of such sets.
    Rounding in the standardising breaks the ties: with a tolerance relative to the observed value, up to 38 of 200 sets
    rejected where 10 may, and with 100 machine epsilons, about a quarter of the event sets at n = 1000 and more than
    half with the offsets got a p below the exact one (reviews `shep-maxt-plan-1` and `shep-maxt-code-1`)."""
    rng = np.random.default_rng(1)
    sets = np.ones((n, 20))
    for k in range(20):
        sets[rng.choice(n, 2, replace=False), k] = 0.0
    event = (sets == 0).any(1)
    sets = sets * 10.0 ** rng.uniform(0, scales, 20) + 10.0 ** rng.uniform(0, offsets, 20) - (offsets == 0)
    p = [maxt_adjust(sets[i], np.delete(sets, i, 0), 'less').min() for i in np.flatnonzero(event)[:40]]
    np.testing.assert_allclose(p, event.mean())


def test_maxt_adjust_sums_each_test_pairwise():
    """Summed set by set, the mean and SD of 500,000 sets carry more rounding than 100 machine epsilons cover, and tied
    values in different tests stop tying: 5 of these 12 tests got a p below the exact one (review `shep-maxt-code-1`).
    The tests hold the same values in different orders, so every p is exact as a comparison of raw values."""
    rng = np.random.default_rng(2)
    base = 1e3 + rng.integers(0, 7, size=500_000) / 7.0
    sets = np.column_stack([rng.permutation(base) for _ in range(12)])
    exact = (sets.max(1)[:, None] >= sets[0]).mean(0)
    assert (maxt_adjust(sets[0], sets[1:], rtol=100 * np.finfo(float).eps) >= exact - 1e-12).all()


def test_maxt_adjust_finds_a_signal_in_a_small_scale_cell_only():
    rng = np.random.default_rng(1)
    null = rng.normal(size=(99, 5)) * [1e-3, 1, 1, 1, 1] + [0, 5, 5, 5, 5]
    observed = np.median(null, 0)
    observed[0] = 6e-3
    p = maxt_adjust(observed, null)
    assert p[0] == 1 / 100
    assert (p[1:] > 0.05).all()


def test_maxt_adjust_on_a_case_worked_by_hand():
    """Test A alone rejects: 1 of 49 draws reaches 48.5, p = 2/50. Three draws far out in B beat A's z, so p = 5/50."""
    a = np.arange(1.0, 50.0)
    b = np.linspace(0.0, 0.1, 49)
    b[[3, 10, 20]] = 10.0
    assert permutation_pvalue(48.5, a) == pytest.approx(0.04)
    assert maxt_adjust([48.5, 0.0], np.c_[a, b])[0] == pytest.approx(0.1)


@pytest.mark.parametrize('side', ['greater', 'less'])
def test_maxt_adjust_of_one_test_is_its_own_p_and_a_family_never_lowers_it(side):
    rng = np.random.default_rng(2)
    sets = rng.gamma(1.0, size=(200, 5))
    own = np.array([permutation_pvalue(sets[0, k], sets[1:, k], side) for k in range(5)])
    alone = [maxt_adjust(sets[0, [k]], sets[1:, [k]], side)[0] for k in range(5)]
    np.testing.assert_allclose(alone, own)
    assert (maxt_adjust(sets[0], sets[1:], side) >= own - 1e-12).all()


def test_maxt_adjust_does_not_depend_on_each_tests_units():
    rng = np.random.default_rng(3)
    sets = rng.normal(size=(100, 4))
    p = maxt_adjust(sets[0], sets[1:])
    moved = sets * [1e-13, 3.0, 1e4, 1.0] + [0.0, 273.15, -5.0, 100.0]
    np.testing.assert_allclose(maxt_adjust(moved[0], moved[1:]), p)
    np.testing.assert_allclose(maxt_adjust(-sets[0], -sets[1:], 'less'), p)


@pytest.mark.parametrize('dtype, tie, apart', [(np.float64, 5e-10, 2e-9), (np.float32, 5e-6, 2e-5)])
@pytest.mark.parametrize('c', [0.5, -0.5])
def test_maxt_adjust_counts_a_near_tie_against_the_observed(dtype, tie, apart, c):
    """969 draws equal c. An observed value a relative `tie` above it ties (the default is 1e-9 of the test's largest
    magnitude, or 100 epsilons of float32); one `apart` above does not. The test's SD is far below 1, so a tolerance
    left in the statistic's units, not divided by the SD, is too small to catch the tie."""
    null = np.r_[np.full(969, c), np.linspace(c - 4e-3, c - 1e-3, 30)].astype(dtype)[:, None]
    near, far = (np.array([c + abs(c) * x], dtype) for x in (tie, apart))
    assert null.std(0)[0] < 0.01
    assert maxt_adjust(near, null)[0] == 0.970
    assert maxt_adjust(-near, -null, 'less')[0] == 0.970
    assert maxt_adjust(near, null, rtol=0)[0] == 0.001
    assert maxt_adjust(far, null)[0] == 0.001


@pytest.mark.parametrize('observed_dtype, null_dtype', [(np.float32, np.float64), (np.float64, np.float32)])
def test_maxt_adjust_takes_the_coarser_input_precision(observed_dtype, null_dtype):
    """A gap of 2e-6 is rounding for float32 and a real difference for float64."""
    null = np.r_[np.full(969, 0.5), np.linspace(0.496, 0.499, 30)][:, None]
    observed = np.array([0.5 * (1 + 2e-6)])
    assert maxt_adjust(observed, null)[0] == 0.001
    assert maxt_adjust(observed.astype(observed_dtype), null.astype(null_dtype))[0] == 0.970


def test_maxt_adjust_accepts_integer_input_on_either_side():
    sets = np.random.default_rng(8).integers(0, 200, size=(60, 4)).astype(np.uint8)
    for side in ('greater', 'less'):
        np.testing.assert_array_equal(maxt_adjust(sets[0], sets[1:], side),
                                      maxt_adjust(sets[0].astype(float), sets[1:].astype(float), side))


def test_maxt_adjust_recipe_for_a_failed_observed_statistic():
    """The docstring's recipe keeps the draws that fail where the observed failed, and no others."""
    nan = np.nan
    observed = np.array([1.5, nan, 0.0])
    null = np.array([[1.0, nan, 2.0], [2.0, 5.0, 1.0], [0.0, nan, 1.0], [nan, nan, 3.0], [3.0, nan, 0.0]])
    ok = np.isfinite(observed)
    keep = (np.isfinite(null) == ok).all(axis=1)
    assert keep.tolist() == [True, False, True, False, True]
    expected = maxt_adjust([1.5, 0.0], [[1.0, 2.0], [0.0, 1.0], [3.0, 0.0]])
    np.testing.assert_array_equal(maxt_adjust(observed[ok], null[keep][:, ok]), expected)


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize('where', ['observed', 'null'])
def test_maxt_adjust_refuses_missing_and_infinite_values(bad, where):
    sets = np.random.default_rng(4).normal(size=(40, 3))
    sets[0 if where == 'observed' else 7, 1] = bad
    with pytest.raises(ValueError, match='missing or infinite'):
        maxt_adjust(sets[0], sets[1:])


@pytest.mark.parametrize('row', [0, 7])
def test_maxt_adjust_refuses_a_masked_value_that_is_finite_underneath(row):
    sets = np.ma.array(np.random.default_rng(4).normal(size=(40, 3)), mask=np.zeros((40, 3), bool))
    sets[row, 1] = np.ma.masked
    assert np.isfinite(sets.data).all()
    with pytest.raises(ValueError, match='missing or infinite'):
        maxt_adjust(sets[0], sets[1:])


@pytest.mark.parametrize('observed', [0.1, 0.1 * (1 + 1e-12), 0.5])
@pytest.mark.parametrize('spread', [0, 3])
def test_maxt_adjust_refuses_a_test_whose_draws_are_all_equal(observed, spread):
    """Also where the draws differ only by rounding (up to 3 steps), and where the observed value differs: 1e-12 above a
    null that is constant to rounding would read as p = 1/(B + 1)."""
    rng = np.random.default_rng(6)
    null = rng.normal(size=(19, 3))
    null[:, 2] = 0.1 * (1 + np.finfo(float).eps * rng.integers(-spread, spread + 1, 19))
    assert null.std(0)[2] > 0, 'the SD of equal values need not come out as 0, so the check cannot rest on it'
    with pytest.raises(ValueError, match=r'\[2\] are all equal'):
        maxt_adjust([0.0, 0.0, observed], null)


@pytest.mark.parametrize('scale', [1e-170, 1e160])
def test_maxt_adjust_refuses_values_it_cannot_standardise(scale):
    """The SD underflows to 0 or the squares overflow, and z becomes NaN or 0: p read 0, below its floor, or 1."""
    sets = np.random.default_rng(9).normal(size=(100, 3))
    sets[:, 1] *= scale
    with pytest.raises(ValueError, match='too small or too large'):
        maxt_adjust(sets[0], sets[1:])


def test_maxt_adjust_refuses_mismatched_shapes_and_unknown_sides():
    null = np.random.default_rng(7).normal(size=(20, 3))
    cases = [
        (null[0], null.T),
        (null[0, :2], null),
        (null[0], null[0]),
        (null[:1], null),
        ([], null[:, :0]),
        (null[0, 0], null[:, :1]),
    ]
    for observed, draws in cases:
        with pytest.raises(ValueError, match='of shape'):
            maxt_adjust(observed, draws)
    with pytest.raises(ValueError, match='no draws'):
        maxt_adjust(null[0], null[:0])
    with pytest.raises(ValueError, match='greater'):
        maxt_adjust(null[0], null, side='two-sided')
