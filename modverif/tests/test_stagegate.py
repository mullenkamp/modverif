"""The stage gate (thalweg docs/evaluation.md §2.3). Failure cases first; values by hand or by a separate route."""
import itertools
import math

import numpy as np
import pytest
from scipy import stats

from modverif import stagegate as sg
from modverif.flowskill import kge_prime, low_flow_score
from modverif.stagegate import DECIDE, KEEP, LEAVE_OUT, Cell, Estimate, Rules


def make_rules(margin=None, gain_fraction=0.5, confidence=0.90, seed_spread_limit=0.002):
    return Rules({'kge_prime': 0.02, 'low_flow': 0.02} if margin is None else margin, gain_fraction, confidence,
                 seed_spread_limit)


RULES = make_rules()
T = float(stats.t.ppf(0.95, 31))


def est(delta, se=0.001):
    return Estimate(delta, se, delta - T * se, delta + T * se)


def judge(kge, low, gauge_kge=0.0, gauge_low=0.0, spread=0.0, require_gain=True, rules=RULES):
    per = {1: {'kge_prime': est(gauge_kge), 'low_flow': est(gauge_low)}}
    return sg.verdict({'kge_prime': kge, 'low_flow': low}, per, rules, spread, require_gain)


# --- the rule, on constructed estimates ------------------------------------------------------------------------------


def test_a_confident_loss_of_m_at_either_end_is_left_out_whatever_the_other_end_does():
    assert judge(est(0.5), est(-0.03)) == (LEAVE_OUT, 'confidently worse: low_flow')
    assert judge(est(-0.03), est(0.5)) == (LEAVE_OUT, 'confidently worse: kge_prime')


def test_the_worse_boundary_is_exact():
    assert sg.worse(Estimate(-0.02, 0.001, -0.022, -0.018), 0.02)
    assert not sg.worse(Estimate(-0.0199, 0.001, -0.022, -0.018), 0.02)  # under m
    assert not sg.worse(Estimate(-0.02, 0.05, -0.1, 0.0), 0.02)  # an interval touching 0 is not confident


def test_the_better_boundary_is_exact():
    assert sg.better(Estimate(0.01, 0.001, 0.008, 0.012), 0.02, 0.5)
    assert not sg.better(Estimate(0.0099, 0.001, 0.008, 0.012), 0.02, 0.5)  # under the minimum gain
    assert not sg.better(Estimate(0.05, 0.05, 0.0, 0.1), 0.02, 0.5)  # an interval touching 0 is not clear


def test_a_trivial_consistent_gain_is_not_a_benefit():
    assert judge(est(0.00012, 0.00004), est(0.0, 0.0001)) == (LEAVE_OUT, 'no clear benefit')


def test_no_gain_with_a_wide_interval_could_not_tell():
    assert judge(est(0.0, 0.02), est(0.0, 0.0001)) == (LEAVE_OUT, 'could not tell')


def test_could_not_tell_turns_on_a_gain_of_m_over_2_still_being_possible():
    assert judge(Estimate(0.0, 0.0, -0.01, 0.0100), est(0.0, 0.0001))[1] == 'could not tell'
    assert judge(Estimate(0.0, 0.0, -0.01, 0.0099), est(0.0, 0.0001))[1] == 'no clear benefit'


def test_ok_a_clear_gain_with_nothing_against_it_is_kept():
    assert judge(est(0.03), est(0.0))[0] == KEEP


def test_a_gain_at_the_low_end_alone_is_kept():
    assert judge(est(0.0), est(0.03))[0] == KEEP


def test_a_gain_with_a_loss_of_m_not_excluded_goes_to_a_person():
    v, why = judge(est(0.05), est(-0.005, 0.015))
    assert v == DECIDE and 'cannot exclude a loss of m at low_flow' in why


def test_a_confident_net_loss_under_m_goes_to_a_person_not_kept():
    v, why = judge(est(0.011, 0.0015), est(-0.0185, 0.0007))
    assert v == DECIDE and 'a confident loss at low_flow' in why


def test_ok_a_confident_loss_under_m_over_2_is_not_a_concern():
    assert judge(est(0.03), est(-0.0099, 0.0001))[0] == KEEP
    assert judge(est(0.03), est(-0.01, 0.0001))[0] == DECIDE


@pytest.mark.parametrize('se', [0.04, 0.06, 0.08])
def test_a_ruined_gauge_reaches_a_person_however_wide_its_interval(se):
    per = {1: {'kge_prime': est(0.03), 'low_flow': est(-0.10, se)}, 2: {'kge_prime': est(0.03), 'low_flow': est(0.0)}}
    v, why = sg.verdict({'kge_prime': est(0.03), 'low_flow': est(0.0)}, per, RULES)
    assert v == DECIDE and 'gauge 1 at low_flow' in why


def test_the_gauge_boundary_is_exact():
    assert judge(est(0.03), est(0.0), gauge_low=-0.02)[0] == DECIDE
    assert judge(est(0.03), est(0.0), gauge_low=-0.0199)[0] == KEEP
    assert judge(est(0.03), est(0.0), gauge_kge=-0.02)[0] == DECIDE


def test_seeds_that_disagree_reach_a_person():
    v, why = judge(est(0.03), est(0.0), spread=0.0021)
    assert v == DECIDE and 'the seeds disagree' in why
    assert judge(est(0.03), est(0.0), spread=0.002)[0] == KEEP


def test_a_capability_addition_needs_no_gain_but_must_not_harm():
    assert judge(est(0.0, 0.0001), est(0.0, 0.0001))[0] == LEAVE_OUT
    assert judge(est(0.0, 0.0001), est(0.0, 0.0001), require_gain=False)[0] == KEEP
    assert judge(est(0.0, 0.0001), est(-0.03), require_gain=False)[0] == LEAVE_OUT
    assert judge(est(0.0, 0.02), est(0.0, 0.0001), require_gain=False)[0] == DECIDE
    assert judge(est(0.0, 0.0001), est(0.0, 0.0001), gauge_low=-0.03, require_gain=False)[0] == DECIDE


def test_each_end_has_its_own_margin():
    rules = make_rules({'kge_prime': 0.02, 'low_flow': 0.05})
    assert judge(est(0.03), est(-0.02), rules=rules)[0] == KEEP  # under m/2 = 0.025 there
    assert judge(est(0.03), est(-0.03), rules=rules)[0] == DECIDE
    assert judge(est(0.03), est(-0.03))[0] == LEAVE_OUT  # beyond m = 0.02 here


NAN = float('nan')


@pytest.mark.parametrize('bad', [Estimate(NAN, 0.001, 0.0, 0.0), Estimate(0.0, NAN, 0.0, 0.0),
                                 Estimate(0.0, 0.001, NAN, 0.0), Estimate(0.0, 0.001, 0.0, NAN),
                                 Estimate(0.0, math.inf, -math.inf, math.inf)])
def test_a_non_finite_estimate_is_refused_at_every_level(bad):
    with pytest.raises(ValueError, match='non-finite'):
        judge(est(0.03), bad)
    with pytest.raises(ValueError, match='non-finite'):
        judge(bad, est(0.03))
    per = {1: {'kge_prime': est(0.0), 'low_flow': bad}}
    with pytest.raises(ValueError, match='non-finite'):
        sg.verdict({'kge_prime': est(0.03), 'low_flow': est(0.0)}, per, RULES)


def test_a_non_finite_seed_spread_is_refused():
    with pytest.raises(ValueError, match='non-finite'):
        judge(est(0.03), est(0.0), spread=NAN)


# --- the interval, against hand calculations --------------------------------------------------------------------------


def test_the_jackknife_variance_by_hand():
    # mean 7/3; squared deviations 16/9, 1/9, 25/9 sum to 42/9; times 2/3
    assert sg.jackknife_variance([1.0, 2.0, 4.0]) == pytest.approx(28 / 9, abs=1e-14)
    # for a mean, the jackknife variance equals s²/n
    x = np.array([3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0])
    left_out = [np.delete(x, i).mean() for i in range(len(x))]
    assert sg.jackknife_variance(left_out) == pytest.approx(x.var(ddof=1) / len(x), abs=1e-14)


def test_the_interval_by_hand():
    e = sg.interval(0.01, 0.002, 31, 0.90)
    assert e.low == pytest.approx(0.01 - 1.6955187825458649 * 0.002, abs=1e-12)
    assert e.high == pytest.approx(0.01 + 1.6955187825458649 * 0.002, abs=1e-12)


def test_the_lag1_by_hand():
    # a left-out series [1, 2, 4, 3]: x = −series minus its mean is [1.5, .5, −1.5, −.5]; Σ pairs −.25 −.75... by hand
    series = {2000: 1.0, 2001: 2.0, 2002: 4.0, 2003: 3.0}
    x = np.array([1.5, 0.5, -1.5, -0.5])
    assert sg.pseudo_lag1([series]) == pytest.approx((x[:-1] * x[1:]).sum() / (x * x).sum(), abs=1e-14)


def test_the_lag1_only_pairs_adjacent_years_and_stays_within_a_direction():
    assert math.isnan(sg.pseudo_lag1([{2000: 1.0, 2002: 2.0, 2004: 4.0}]))
    a, b = {2000: 1.0, 2001: 2.0, 2002: 4.0}, {2003: 8.0, 2004: 1.0, 2005: 3.0}
    x, y = -np.array([1.0, 2, 4]), -np.array([8.0, 1, 3])
    x, y = x - x.mean(), y - y.mean()
    want = ((x[:-1] * x[1:]).sum() + (y[:-1] * y[1:]).sum()) / ((x * x).sum() + (y * y).sum())
    assert sg.pseudo_lag1([a, b]) == pytest.approx(want, abs=1e-14)


def test_the_lag1_of_a_constant_is_undefined():
    assert math.isnan(sg.pseudo_lag1([{2000: 1.0, 2001: 1.0, 2002: 1.0}]))


# --- compare, against a separately written route -------------------------------------------------------------------


def flows(rng, years, hours=400):
    """Skewed autocorrelated hourly flows for ``years``: recessions and events, a different level each year."""
    out, labels = [], []
    for y in years:
        q = np.empty(hours)
        q[0] = rng.gamma(4.0, 1.0)
        level = rng.lognormal(0.0, 0.3)
        for t in range(1, hours):
            q[t] = 0.97 * q[t - 1] + 0.05 * level + (rng.gamma(0.4, 12.0) * level if rng.random() < 0.03 else 0.0)
        out.append(q)
        labels.append(np.full(hours, y))
    return np.concatenate(out), np.concatenate(labels)


def world(seed=1, gauges=(1, 2, 3), n_a=5, n_b=6, seeds=1):
    rng = np.random.default_rng(seed)
    years = {'AB': list(range(2010, 2010 + n_b)), 'BA': list(range(2000, 2000 + n_a))}
    cells = {}
    for g, d in itertools.product(gauges, years):
        obs, labels = flows(rng, years[d])
        noise = rng.lognormal(0.0, 0.25, (2, seeds, len(obs)))
        cells[(g, d)] = Cell(obs * noise[0], obs * noise[1] * 1.01, obs, labels, float(obs.mean() / 100))
    return cells


def by_hand(cells, end):
    """Δ and SE by explicit loops over the definition, sharing nothing with stagegate but the score."""
    def sc(sim, obs, eps):
        return kge_prime(sim, obs).score if end == 'kge_prime' else low_flow_score(sim, obs, eps).score

    gauges = sorted({g for g, _ in cells})
    directions = sorted({d for _, d in cells})
    deltas, variance = [], 0.0
    for d in directions:
        years = sorted({int(y) for g in gauges for y in cells[(g, d)].years})
        full = []
        for g in gauges:
            c = cells[(g, d)]
            full.append(np.mean([sc(s, c.obs, c.eps) for s in c.child])
                        - np.mean([sc(s, c.obs, c.eps) for s in c.parent]))
        deltas.append(sum(full) / len(gauges))
        pooled = []
        for y in years:
            values = []
            for i, g in enumerate(gauges):
                c = cells[(g, d)]
                if y in c.years:
                    k = c.years != y
                    values.append(np.mean([sc(s[k], c.obs[k], c.eps) for s in c.child])
                                  - np.mean([sc(s[k], c.obs[k], c.eps) for s in c.parent]))
                else:
                    values.append(full[i])
            pooled.append(sum(values) / len(gauges))
        m = sum(pooled) / len(pooled)
        variance += (len(pooled) - 1) / len(pooled) * sum((v - m) ** 2 for v in pooled)
    return sum(deltas) / len(directions), math.sqrt(variance / len(directions) ** 2)


@pytest.mark.parametrize('end', sg.ENDS)
def test_compare_equals_the_definition_written_out(end):
    cells = world()
    r = sg.compare(cells, RULES, single_seed=True)
    d, se = by_hand(cells, end)
    e = r.pooled[end]
    assert e.delta == pytest.approx(d, abs=1e-12) and e.se == pytest.approx(se, abs=1e-12)
    t = stats.t.ppf(0.95, 5 + 6 - 2)
    assert e.low == pytest.approx(d - t * se, abs=1e-12) and e.high == pytest.approx(d + t * se, abs=1e-12)


def test_a_year_a_gauge_does_not_score_contributes_its_full_delta():
    cells = world()
    c = cells[(2, 'AB')]
    k = c.years != 2012
    cells[(2, 'AB')] = Cell(c.parent[:, k], c.child[:, k], c.obs[k], c.years[k], c.eps)
    r = sg.compare(cells, RULES, single_seed=True)
    for end in sg.ENDS:
        d, se = by_hand(cells, end)
        assert r.pooled[end].delta == pytest.approx(d, abs=1e-12) and r.pooled[end].se == pytest.approx(se, abs=1e-12)


def test_a_gauge_reports_only_the_years_it_scores():
    cells = world()
    c = cells[(2, 'AB')]
    k = c.years != 2012
    cells[(2, 'AB')] = Cell(c.parent[:, k], c.child[:, k], c.obs[k], c.years[k], c.eps)
    r = sg.compare(cells, RULES, single_seed=True)
    one = {key: v for key, v in cells.items() if key[0] == 2}
    d, se = by_hand(one, 'kge_prime')
    e = r.per_gauge[2]['kge_prime']
    assert e.delta == pytest.approx(d, abs=1e-12) and e.se == pytest.approx(se, abs=1e-12)
    t = stats.t.ppf(0.95, 5 + 5 - 2)  # a year fewer than the pooled estimate's degrees of freedom
    assert e.high == pytest.approx(d + t * se, abs=1e-12)


def test_leaving_years_out_jointly_is_not_the_same_as_per_gauge():
    """A flood year shared by every gauge moves them together: jointly the variance exceeds the independent one."""
    cells = world(gauges=(1, 2, 3, 4))
    for key, c in list(cells.items()):
        m = np.where(c.years == c.years.max(), 1.5, 1.0)
        cells[key] = Cell(c.parent, c.child * m, c.obs, c.years, c.eps)
    r = sg.compare(cells, RULES, single_seed=True)
    independent = np.mean([r.per_gauge[g]['kge_prime'].se ** 2 for g in (1, 2, 3, 4)]) / 4
    assert r.pooled['kge_prime'].se ** 2 > 2 * independent


def test_directions_are_scored_separately_and_not_pooled():
    """Opposite biases cancel if hours are pooled: each direction's own score must be taken first (evaluation §2.3)."""
    cells = world(gauges=(1,))
    a, b = cells[(1, 'AB')], cells[(1, 'BA')]
    cells[(1, 'AB')] = Cell(a.parent, a.obs[None] * 1.3, a.obs, a.years, a.eps)
    cells[(1, 'BA')] = Cell(b.parent, b.obs[None] * 0.7, b.obs, b.years, b.eps)
    r = sg.compare(cells, RULES, single_seed=True)
    parent = np.mean([kge_prime(c.parent[0], c.obs).score for c in (a, b)])
    child = np.mean([kge_prime(c.child[0], c.obs).score for c in (cells[(1, 'AB')], cells[(1, 'BA')])])
    assert r.pooled['kge_prime'].delta == pytest.approx(child - parent, abs=1e-12)
    pooled_hours = kge_prime(np.r_[cells[(1, 'AB')].child[0], cells[(1, 'BA')].child[0]], np.r_[a.obs, b.obs]).score
    assert abs(pooled_hours - child) > 1e-3


def test_the_reason_words_are_the_constants():
    assert judge(est(0.5), est(-0.03))[1].startswith(sg.CONFIDENTLY_WORSE)
    assert judge(est(0.00012, 0.00004), est(0.0, 0.0001))[1] == sg.NO_CLEAR_BENEFIT
    assert judge(est(0.0, 0.02), est(0.0, 0.0001))[1] == sg.COULD_NOT_TELL
    assert sg.gauge_concern(1, 'low_flow') in judge(est(0.03), est(0.0), gauge_low=-0.03)[1]


def test_a_stage_against_itself_is_exactly_zero_and_no_clear_benefit():
    cells = {k: Cell(c.parent, c.parent, c.obs, c.years, c.eps) for k, c in world().items()}
    r = sg.compare(cells, RULES, single_seed=True)
    assert r.verdict == LEAVE_OUT and r.reason == 'no clear benefit'
    for end in sg.ENDS:
        assert r.pooled[end].delta == 0.0 and r.pooled[end].se == 0.0


def test_a_score_is_the_mean_over_seeds_and_their_spread_is_reported():
    cells = world(gauges=(1, 2), seeds=3)
    r = sg.compare(cells, RULES)
    d, se = by_hand(cells, 'low_flow')
    assert r.pooled['low_flow'].delta == pytest.approx(d, abs=1e-12)
    assert r.pooled['low_flow'].se == pytest.approx(se, abs=1e-12)
    spread = max(float(np.ptp([sc(s, c.obs, c.eps) for s in stage])) for c in cells.values()
                 for stage in (c.parent, c.child) for sc in (lambda s, o, e: kge_prime(s, o).score,
                                                              lambda s, o, e: low_flow_score(s, o, e).score))
    assert r.seed_spread == pytest.approx(spread, abs=1e-12)
    assert r.seed_spread > RULES.seed_spread_limit


@pytest.mark.parametrize('stage', ['parent', 'child'])
def test_a_spread_in_either_stage_counts(stage):
    """Seeds that disagree in only one of the stages, with the other's identical."""
    cells = {}
    for k, c in world().items():
        same, split = np.repeat(c.parent, 2, 0), np.stack([c.parent[0], c.parent[0] * 1.2])
        a, b = (split, same) if stage == 'parent' else (same, split)
        cells[k] = Cell(a, b, c.obs, c.years, c.eps)
    assert sg.compare(cells, RULES).seed_spread > RULES.seed_spread_limit


def test_identical_seeds_have_no_spread():
    cells = {k: Cell(np.repeat(c.parent, 3, 0), np.repeat(c.child, 2, 0), c.obs, c.years, c.eps)
             for k, c in world().items()}
    assert sg.compare(cells, RULES).seed_spread == 0.0


def test_verdict_comes_from_the_estimates():
    cells = {k: Cell(c.parent, c.obs[None] * 0.8 + 0.2 * c.parent, c.obs, c.years, c.eps)
             for k, c in world(gauges=(1, 2, 3, 4)).items()}
    r = sg.compare(cells, RULES, single_seed=True)
    assert (r.verdict, r.reason) == sg.verdict(r.pooled, r.per_gauge, RULES, r.seed_spread)
    assert r.verdict == KEEP
    assert r.pooled['kge_prime'].low > 0.0


# --- refusals, with controls ------------------------------------------------------------------------------------------


def good():
    return world(gauges=(1, 2))


def test_ok_the_good_world_runs():
    assert sg.compare(good(), RULES, single_seed=True).verdict in (KEEP, DECIDE, LEAVE_OUT)


def replace(cells, **kw):
    c = cells[(1, 'AB')]
    fields = {'parent': c.parent, 'child': c.child, 'obs': c.obs, 'years': c.years, 'eps': c.eps, **kw}
    return {**cells, (1, 'AB'): Cell(**fields)}


def test_refuses_nan_and_negative_flows_in_any_stage():
    c = good()[(1, 'AB')]
    for name in ('parent', 'child'):
        for bad in (math.nan, -1.0):
            a = getattr(c, name).copy()
            a[0, 3] = bad
            with pytest.raises(ValueError):
                sg.compare(replace(good(), **{name: a}), RULES, single_seed=True)
    o = c.obs.copy()
    o[3] = math.nan
    with pytest.raises(ValueError):
        sg.compare(replace(good(), obs=o), RULES, single_seed=True)


def test_refuses_stages_not_on_the_observed_hours():
    c = good()[(1, 'AB')]
    with pytest.raises(ValueError, match='not on the observed hours'):
        sg.compare(replace(good(), child=c.child[:, :-1]), RULES, single_seed=True)
    with pytest.raises(ValueError, match='seeds, hours'):
        sg.compare(replace(good(), parent=c.parent[0]), RULES, single_seed=True)
    with pytest.raises(ValueError, match='seeds, hours'):
        sg.compare(replace(good(), years=c.years[:-1]), RULES, single_seed=True)


def test_one_seed_is_refused_unless_asked_for():
    with pytest.raises(ValueError, match='single_seed'):
        sg.compare(good(), RULES)


@pytest.mark.parametrize('eps', [0.0, -1.0, math.nan, math.inf])
def test_refuses_a_bad_epsilon(eps):
    with pytest.raises(ValueError, match='ε'):
        sg.compare(replace(good(), eps=eps), RULES, single_seed=True)


def keep_years(c, n):
    k = np.isin(c.years, np.unique(c.years)[:n])
    return Cell(c.parent[:, k], c.child[:, k], c.obs[k], c.years[k], c.eps)


def test_refuses_a_direction_of_fewer_than_three_years():
    cells = good()
    for key in [k for k in cells if k[1] == 'AB']:
        cells[key] = keep_years(cells[key], 2)
    with pytest.raises(ValueError, match='fewer than 3'):
        sg.compare(cells, RULES, single_seed=True)


def test_refuses_a_gauge_with_one_year_in_a_direction():
    cells = good()
    cells[(1, 'AB')] = keep_years(cells[(1, 'AB')], 1)
    with pytest.raises(ValueError, match='fewer than 2'):
        sg.compare(cells, RULES, single_seed=True)


def test_ok_a_gauge_with_two_years_in_a_longer_direction():
    cells = good()
    cells[(1, 'AB')] = keep_years(cells[(1, 'AB')], 2)
    assert np.isfinite(sg.compare(cells, RULES, single_seed=True).per_gauge[1]['kge_prime'].se)


def test_ok_three_years_in_a_direction_is_enough():
    cells = world(gauges=(1, 2), n_a=3, n_b=3)
    r = sg.compare(cells, RULES, single_seed=True)
    assert np.isfinite(r.pooled['kge_prime'].se)


def test_refuses_a_gauge_missing_from_a_direction():
    cells = good()
    del cells[(2, 'BA')]
    with pytest.raises(ValueError, match='missing'):
        sg.compare(cells, RULES, single_seed=True)


def test_an_unscorable_left_out_set_raises():
    """An observed series constant once a year is left out cannot be scored: it raises, it is not judged."""
    c = good()[(1, 'AB')]
    o = np.ones_like(c.obs)
    o[c.years == c.years[0]] = 2.0
    with pytest.raises(ValueError, match='constant'):
        sg.compare(replace(good(), obs=o), RULES, single_seed=True)


@pytest.mark.parametrize('rules', [make_rules({'kge_prime': 0.02}),
                                   make_rules({'kge_prime': 0.02, 'low_flow': 0.0}),
                                   make_rules({'kge_prime': 0.02, 'low_flow': math.nan}),
                                   make_rules(gain_fraction=0.0), make_rules(confidence=1.0),
                                   make_rules(confidence=0.0), make_rules(seed_spread_limit=math.nan),
                                   make_rules(seed_spread_limit=-1.0)])
def test_refuses_rules_it_cannot_apply(rules):
    with pytest.raises(ValueError):
        sg.compare(good(), rules, single_seed=True)


def test_refuses_anything_but_two_directions():
    one = {k: c for k, c in good().items() if k[1] == 'AB'}
    with pytest.raises(ValueError, match='two directions'):
        sg.compare(one, RULES, single_seed=True)


def test_refuses_directions_that_share_years():
    cells = good()
    for k in [k for k in cells if k[1] == 'BA']:
        c = cells[k]
        cells[k] = Cell(c.parent, c.child, c.obs, c.years + 10, c.eps)  # now 2010-2014, overlapping AB's 2010-2015
    with pytest.raises(ValueError, match='share water years'):
        sg.compare(cells, RULES, single_seed=True)


def test_every_setting_reaches_the_rule():
    assert sg.better(Estimate(0.005, 0.001, 0.003, 0.007), 0.02, 0.25)
    assert not sg.better(Estimate(0.005, 0.001, 0.003, 0.007), 0.02, 0.5)
    wide = make_rules(confidence=0.5, gain_fraction=0.25, seed_spread_limit=0.01)
    cells = world()
    a, b = sg.compare(cells, RULES, single_seed=True), sg.compare(cells, wide, single_seed=True)
    e, f = a.pooled['kge_prime'], b.pooled['kge_prime']
    assert (e.delta, e.se) == (f.delta, f.se)
    assert f.high - f.delta == pytest.approx(stats.t.ppf(0.75, 9) * f.se, abs=1e-12)  # confidence 0.5
    assert judge(est(0.006), est(0.0), rules=wide)[0] == KEEP  # gain fraction 0.25: 0.005 counts
    assert judge(est(0.006), est(0.0))[0] == LEAVE_OUT
    assert judge(est(0.03), est(0.0), spread=0.005, rules=wide)[0] == KEEP  # spread limit 0.01
    assert judge(est(0.03), est(0.0), spread=0.011, rules=wide)[0] == DECIDE
    big = make_rules({'kge_prime': 0.5, 'low_flow': 0.5})
    assert judge(est(0.0, 0.0001), est(0.0, 0.0001), rules=big)[1] == 'no clear benefit'


# --- coverage with skewed years -------------------------------------------------------------------------------------


def test_coverage_on_skewed_years_is_near_nominal():
    """
    An exact null with exchangeable, skewed yearly effects: two stages whose errors differ by a heavy-tailed year effect
    of random sign. Each interval should cover 0 about 90 % of the time. The tolerance is wide because the jackknife is
    known to run a little narrow with few high-leverage years (review thalweg-cp3-plan-1): 82–97 % on 150 worlds. This
    world reads 88.7 % and 86.7 %; a reduced SE reads 83.3 % and 80.7 % (× 0.85) or 76.0 % and 73.3 % (× 0.7), so the
    lower limit can fail.
    """
    rng = np.random.default_rng(11)
    covered = dict.fromkeys(sg.ENDS, 0)
    n = 150
    for _ in range(n):
        cells = {}
        for d, years in (('AB', range(2007, 2024)), ('BA', range(1991, 2007))):
            years = list(years)
            effect = rng.lognormal(-2.3, 1.0, len(years)) * rng.choice([-1.0, 1.0], len(years))
            for g in (1, 2, 3, 4):
                obs, labels = flows(rng, years, hours=60)
                base = obs * rng.lognormal(0.0, 0.3, len(obs))
                factor = np.repeat(np.exp(effect + rng.normal(0, 0.03, len(years))), 60)
                cells[(g, d)] = Cell(base[None] * factor, base[None] / factor, obs, labels, float(obs.mean() / 100))
        r = sg.compare(cells, RULES, single_seed=True)
        for e in sg.ENDS:
            covered[e] += r.pooled[e].low <= 0.0 <= r.pooled[e].high
    for e in sg.ENDS:
        assert 0.82 <= covered[e] / n <= 0.97, (e, covered[e] / n)
