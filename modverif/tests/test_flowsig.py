"""
Tests for modverif.flowsig, written failure-case first. Each hand case is built so that the defect it names gives a
different answer: n = 200 hours so the 2 % and 2.5 % edges pick different k, a non-linear log curve so the 0.2 and 0.7
edges matter, a sim that is not monotone in obs so ranking by sim changes the deciles, and so on.
"""
import math

import numpy as np
import pytest

from modverif import flow, flowsig

H = flow.HOUR


def axis(n, start='2000-06-01T00'):
    """``n`` period-ending UTC hour labels from ``start``."""
    a = np.datetime64(start, 'h')
    return np.arange(a + H, a + H + n * H, H)


def pulse(n, at, peak, width):
    k = np.arange(n)
    return peak * np.exp(-0.5 * ((k - at) / width) ** 2)


# --- input checks -------------------------------------------------------------------------------


def test_a_non_finite_or_negative_value_at_a_valid_hour_raises_but_not_elsewhere():
    obs = np.linspace(1.0, 2.0, 50)
    valid = np.ones(50, bool)
    valid[10] = False
    sim = obs.copy()
    sim[10] = np.nan
    flowsig.fhv(sim, obs, valid)  # NaN where not valid is how a store writes a run's window
    for bad in (np.where(np.arange(50) == 3, np.nan, obs), np.where(np.arange(50) == 3, -1.0, obs)):
        with pytest.raises(ValueError):
            flowsig.fhv(bad, obs, valid)


def test_a_gapped_axis_raises():
    t = np.delete(axis(100), 50)
    q = np.ones(99)
    with pytest.raises(ValueError, match='contiguous'):
        flowsig.centre_of_timing(t, q, q, np.ones(99, bool), start_month=6, min_coverage=0.0001)


# --- FHV ----------------------------------------------------------------------------------------


def _ladder(n=200, seed=1):
    return np.random.default_rng(seed).permutation(np.arange(1.0, n + 1))


def test_fhv_hand_case_uses_the_top_2_percent():
    obs = _ladder()
    sim = obs.copy()
    top = obs >= 197  # the top 4 of 200 (2 %), each raised by 10; the 5th (196) is not
    sim[top] += 10.0
    r = flowsig.fhv(sim, obs, np.ones(200, bool))
    assert r.n == 4 and r.value == pytest.approx(100.0 * 40.0 / (200 + 199 + 198 + 197), rel=1e-12)


def test_fhv_sorts_each_series_on_its_own():
    obs = _ladder()
    assert flowsig.fhv(_ladder(seed=2), obs, np.ones(200, bool)).value == 0.0


def test_fhv_of_a_scaled_sim_is_the_scale():
    obs = _ladder()
    assert flowsig.fhv(1.1 * obs, obs, np.ones(200, bool)).value == pytest.approx(10.0, rel=1e-12)


def test_fhv_reads_only_valid_hours():
    obs = _ladder()
    sim = obs.copy()
    valid = obs < 199  # the two largest hours are not valid: k = 3 of 198
    sim[~valid] = 1e6
    r = flowsig.fhv(sim, obs, valid)
    assert r.n == 3 and r.value == 0.0


def test_fhv_gives_a_reason_when_the_observed_top_is_empty():
    r = flowsig.fhv(np.ones(200), np.zeros(200), np.ones(200, bool))
    assert math.isnan(r.value) and r.reason


# --- FMS ----------------------------------------------------------------------------------------

X = np.linspace(0.0, 1.0, 101)  # quantile q of exp(f(X)) is exp(f(q)) exactly, at these 101 points


def test_fms_hand_case_uses_exceedance_0_2_and_0_7():
    obs, sim = np.exp(X), np.exp(2.0 * X ** 2)  # slopes: obs 0.8 - 0.3 = 0.5; sim 2(0.64 - 0.09) = 1.1
    r = flowsig.fms(sim, obs, np.ones(101, bool))
    assert r.value == pytest.approx(100.0 * (1.1 - 0.5) / 0.5, rel=1e-9)


def test_fms_sorts_each_series_on_its_own():
    obs = np.exp(X)
    assert flowsig.fms(np.random.default_rng(3).permutation(obs), obs, np.ones(101, bool)).value == 0.0


def test_fms_of_a_scaled_sim_is_zero():
    obs = np.exp(X)
    assert flowsig.fms(1.1 * obs, obs, np.ones(101, bool)).value == pytest.approx(0.0, abs=1e-9)


def test_fms_reads_only_valid_hours():
    obs, sim = np.exp(X), np.exp(2.0 * X ** 2)
    valid = np.r_[np.ones(101, bool), np.zeros(50, bool)]
    r = flowsig.fms(np.r_[sim, np.full(50, 1e6)], np.r_[obs, np.full(50, 1e-3)], valid)
    assert r.value == pytest.approx(120.0, rel=1e-9) and r.n == 101


def test_fms_gives_a_reason_for_a_zero_quantile_and_a_flat_middle():
    zero = flowsig.fms(np.exp(X), np.r_[np.zeros(40), np.exp(X[40:])], np.ones(101, bool))
    # flat over sorted indices 25-85, which holds both quantiles (indices 30 and 80 of 101)
    flat = flowsig.fms(np.exp(X), np.r_[np.exp(X[:25]), np.full(61, 2.0), np.exp(X[86:]) + 2], np.ones(101, bool))
    assert math.isnan(zero.value) and 'zero' in zero.reason
    assert math.isnan(flat.value) and 'flat' in flat.reason


# --- deciles ------------------------------------------------------------------------------------


def test_decile_bias_bins_by_observed_flow():
    obs = np.random.default_rng(4).permutation(np.arange(1.0, 101.0))
    sim = np.where(obs <= 10, 2.0 * obs, obs)  # the lowest decile doubled: its sims overlap the second decile's obs
    r = flowsig.decile_bias(sim, obs, np.ones(100, bool))
    assert r.bias == pytest.approx((1.0,) + (0.0,) * 9, abs=1e-12) and r.n == (10,) * 10


def test_decile_bias_splits_tied_observations_in_time_order():
    # three tied levels at random (all-equal keys would keep their order even under an unstable sort)
    obs = np.random.default_rng(5).integers(1, 4, 1000).astype(float)
    sim = np.arange(1000.0)
    order = np.lexsort((np.arange(1000), obs))  # by obs, then by time: built without flowsig's sort
    expect = tuple((sim[b].sum() - obs[b].sum()) / obs[b].sum() for b in np.array_split(order, 10))
    assert flowsig.decile_bias(sim, obs, np.ones(1000, bool)).bias == pytest.approx(expect, rel=1e-12)


def test_decile_bias_gives_a_reason_for_a_decile_without_observed_flow():
    obs = np.r_[np.zeros(15), np.arange(1.0, 86.0)]
    r = flowsig.decile_bias(obs + 1.0, obs, np.ones(100, bool))
    assert math.isnan(r.bias[0]) and r.reason[0] and not r.reason[1] and math.isfinite(r.bias[1])


def test_decile_bias_of_a_scaled_sim_is_the_scale_and_reads_only_valid_hours():
    obs = np.arange(1.0, 121.0)
    valid = np.r_[np.ones(100, bool), np.zeros(20, bool)]
    sim = np.where(valid, 1.1 * obs, 1e6)
    r = flowsig.decile_bias(sim, obs, valid)
    assert r.bias == pytest.approx((0.1,) * 10, rel=1e-12) and sum(r.n) == 100


# --- annual maxima ------------------------------------------------------------------------------
# Three whole December water years (2000-2002) of hourly flow, one flood a year unless a test adds more.

T3 = axis(3 * 8760 + 24, start='2000-12-01T00')
N3 = len(T3)
FLOODS = (2000, 11000, 20000)  # hour index of each year's flood crest (Feb-Mar)


def three_years(peaks=(100.0, 80.0, 60.0)):
    obs = np.ones(N3)
    for at, p in zip(FLOODS, peaks, strict=True):
        obs += pulse(N3, at, p, 6.0)
    return obs


def shifted(x, k):
    return np.r_[np.full(k, x[0]), x[:-k]]


AM = {'start_month': 12, 'min_coverage': 0.8, 'window_h': 24}


def test_annual_maxima_hand_case():
    obs = three_years()
    sim = 0.9 * shifted(obs, 3)
    valid = np.ones(N3, bool)
    valid[5000:5100] = False  # hours far from any flood, where sim carries a spike it must not report
    sim[5050] = 1e4
    r = flowsig.annual_maxima(T3, sim, obs, valid, **AM)
    assert [row[0] for row in r.years] == [2000, 2001, 2002] and r.n_counted == 3 and not r.dropped
    assert r.median_ratio == pytest.approx(0.9, rel=1e-12) and r.median_lag_h == 3 and r.fraction_matched == 1.0


def test_annual_maxima_drop_a_flood_the_gauge_missed():
    obs = three_years()
    valid = np.ones(N3, bool)
    valid[10990:11010] = False  # out over the 2001 crest
    r = flowsig.annual_maxima(T3, obs, obs, valid, **AM)
    assert [d[0] for d in r.dropped] == [2001] and 'invalid' in r.dropped[0][1] and r.n_counted == 3


def test_annual_maxima_lag_is_summarised_over_matched_years_only():
    obs = three_years()
    sim = shifted(obs, 3)
    sim += pulse(N3, 23000, 200.0, 6.0)  # in 2002 sim's largest flood is a different storm, 3,000 h later
    r = flowsig.annual_maxima(T3, sim, obs, np.ones(N3, bool), **AM)
    assert r.fraction_matched == pytest.approx(2 / 3) and r.median_lag_h == 3 and r.years[2][5] is False


def test_annual_maxima_drop_the_rising_edge_of_a_flood_in_the_next_year():
    obs = three_years(peaks=(20.0, 80.0, 60.0))
    boundary = 8760 - 1  # the last hour of water year 2000 (index of the label 2001-12-01T00 is 8759)
    obs += pulse(N3, boundary + 3, 100.0, 6.0)  # crest 3 h into 2001, rising edge (about 88) ends 2000
    r = flowsig.annual_maxima(T3, obs, obs, np.ones(N3, bool), **AM)
    assert [d[0] for d in r.dropped] == [2000] and 'observed maximum is the edge' in r.dropped[0][1]
    assert r.years[0][0] == 2001 and r.years[0][1] == pytest.approx(obs.max())


def test_annual_maxima_drop_a_year_whose_simulated_maximum_is_the_edge_of_the_next_years_flood():
    obs = three_years(peaks=(0.0, 80.0, 60.0))
    obs += pulse(N3, 8759 - 3, 200.0, 6.0)  # obs crests 3 h before the end of water year 2000; sim 5 h later
    r = flowsig.annual_maxima(T3, shifted(obs, 5), obs, np.ones(N3, bool), **AM)
    assert 2000 in [d[0] for d in r.dropped] and 'simulated' in dict(r.dropped)[2000]
    assert 2000 not in [row[0] for row in r.years]


def test_annual_maxima_count_a_lag_of_exactly_the_window_as_matched():
    obs = three_years()
    r = flowsig.annual_maxima(T3, shifted(obs, 24), obs, np.ones(N3, bool), **AM)
    assert all(row[5] for row in r.years) and r.median_lag_h == 24


def test_annual_maxima_give_a_reason_when_no_year_matched():
    obs = three_years()
    r = flowsig.annual_maxima(T3, shifted(obs, 30), obs, np.ones(N3, bool), **AM)
    assert r.years and math.isnan(r.median_lag_h) and r.reason
    assert r.median_ratio == pytest.approx(1.0)  # the sizes still compare: the ratio is over every kept year


def test_annual_maxima_give_a_reason_for_a_year_without_observed_flow():
    obs = three_years()
    wy = flow.water_year(T3, 12)
    obs[wy == 2001] = 0.0
    r = flowsig.annual_maxima(T3, obs + 1.0, obs, np.ones(N3, bool), **AM)
    assert dict(r.dropped)[2001] == 'no observed flow'


def test_annual_maxima_count_only_covered_years():
    obs = three_years()
    valid = np.ones(N3, bool)
    valid[9000:9000 + 2000] = False  # 2001 loses 2,000 of 8,760 hours (77 % covered), away from its flood
    r = flowsig.annual_maxima(T3, obs, obs, valid, **AM)
    assert r.n_counted == 2 and [row[0] for row in r.years] == [2000, 2002]


def test_annual_maxima_give_a_reason_when_nothing_is_kept():
    obs = three_years()
    r = flowsig.annual_maxima(T3, obs, obs, np.r_[np.ones(100, bool), np.zeros(N3 - 100, bool)], **AM)
    assert not r.years and math.isnan(r.median_ratio) and r.reason


# --- top peaks ----------------------------------------------------------------------------------

PK = {'n': 3, 'separation_h': 72, 'window_h': 24}


def three_events(n=3000):
    obs = np.ones(n) + pulse(n, 500, 50.0, 5.0) + pulse(n, 1500, 40.0, 5.0) + pulse(n, 2500, 30.0, 5.0)
    return axis(n), obs


def test_peaks_hand_case():
    t, obs = three_events()
    r = flowsig.top_peaks(t, 1.2 * shifted(obs, 2), obs, np.ones(len(obs), bool), **PK)
    assert [p[1] for p in r.peaks] == pytest.approx([51.0, 41.0, 31.0])
    assert r.median_ratio == pytest.approx(1.2, rel=1e-12) and r.median_lag_h == 2 and r.n_unmatched == 0


def test_peaks_are_local_maxima_not_recession_shoulders():
    n = 3000
    k = np.arange(n)
    obs = np.ones(n) + np.where(k >= 500, 60.0 * np.exp(-(k - 500) / 150.0), 0.0) + pulse(n, 2500, 20.0, 5.0)
    r = flowsig.top_peaks(axis(n), obs, obs, np.ones(n, bool), n=3, separation_h=72, window_h=24)
    times = [np.datetime64(p[0]) for p in r.peaks]
    assert times == [axis(n)[500], axis(n)[2500]] and 'only 2 of 3' in r.reason
    assert r.median_lag_h == 0


def test_peaks_skip_a_crest_the_gauge_missed():
    t, obs = three_events()
    valid = np.ones(len(obs), bool)
    valid[497:511] = False  # out over the largest crest, more on its falling side, so the hour before the outage
    r = flowsig.top_peaks(t, obs, obs, valid, **PK)  # (about 37) is the largest valid flow near it and is rising
    assert [p[1] for p in r.peaks] == pytest.approx([41.0, 31.0]) and 'only 2' in r.reason


def test_a_peak_must_top_its_whole_window():
    n = 400
    obs = np.ones(n)
    obs[100], obs[124] = 50.0, 60.0  # 50 is exactly window_h from a larger value, so it is not a peak
    r = flowsig.top_peaks(axis(n), obs, obs, np.ones(n, bool), n=2, separation_h=24, window_h=24)
    assert [p[1] for p in r.peaks] == [60.0]


def test_a_response_at_the_windows_edge_is_unmatched():
    t, obs = three_events()
    sim = obs.copy()
    sim[1500 + 24] = 100.0  # sim's largest flow near the 2nd peak sits exactly window_h later
    r = flowsig.top_peaks(t, sim, obs, np.ones(len(obs), bool), **PK)
    assert r.n_unmatched == 1 and r.peaks[1][5] is False and r.median_lag_h == 0


def test_a_flat_stretch_is_no_peak_and_a_record_shorter_than_the_window_has_none():
    n = 400
    obs = np.ones(n)
    obs[200:206] = 30.0  # a flat crest: one peak, at its first hour
    r = flowsig.top_peaks(axis(n), obs, obs, np.ones(n, bool), n=3, separation_h=24, window_h=24)
    assert [(p[0], p[1]) for p in r.peaks] == [(str(axis(n)[200]), 30.0)]
    short = flowsig.top_peaks(axis(30), np.ones(30), np.ones(30), np.ones(30, bool), n=1, separation_h=24, window_h=24)
    assert not short.peaks and short.reason


def test_peaks_take_only_the_top_n():
    n = 4000
    obs = np.ones(n) + sum(pulse(n, at, p, 5.0) for at, p in ((500, 50.0), (1200, 20.0), (2000, 40.0), (3000, 30.0)))
    r = flowsig.top_peaks(axis(n), obs, obs, np.ones(n, bool), **PK)
    assert [p[1] for p in r.peaks] == pytest.approx([51.0, 41.0, 31.0]) and not r.reason


def test_a_response_at_the_windows_early_edge_is_unmatched():
    t, obs = three_events()
    sim = obs.copy()
    sim[1500 - 24] = 100.0
    r = flowsig.top_peaks(t, sim, obs, np.ones(len(obs), bool), **PK)
    assert r.peaks[1][4] == -24 and r.peaks[1][5] is False and r.n_unmatched == 1


def test_peaks_give_a_reason_when_none_is_matched_and_skip_the_records_edges():
    t, obs = three_events()
    obs = obs + pulse(len(obs), 10, 90.0, 2.0) + pulse(len(obs), len(obs) - 10, 80.0, 2.0)  # within w of each end
    r = flowsig.top_peaks(t, shifted(obs, 30), obs, np.ones(len(obs), bool), **PK)
    assert [p[1] for p in r.peaks] == pytest.approx([51.0, 41.0, 31.0])
    assert r.n_unmatched == 3 and math.isnan(r.median_ratio) and r.reason


def test_peaks_refuse_a_separation_shorter_than_the_window():
    t, obs = three_events()
    with pytest.raises(ValueError, match='separation_h'):
        flowsig.top_peaks(t, obs, obs, np.ones(len(obs), bool), n=3, separation_h=12, window_h=24)


def test_peaks_are_separated():
    n = 1000
    obs = np.ones(n) + pulse(n, 300, 50.0, 3.0) + pulse(n, 340, 45.0, 3.0) + pulse(n, 700, 20.0, 3.0)
    r = flowsig.top_peaks(axis(n), obs, obs, np.ones(n, bool), n=2, separation_h=72, window_h=24)
    assert [p[1] for p in r.peaks] == pytest.approx([51.0, 21.0], abs=0.01)  # 340 is within 72 h of 300


# --- masking: what sim does at an invalid hour changes nothing -----------------------------------


def test_no_signature_reads_sim_at_an_invalid_hour():
    obs = three_years()
    sim = 0.9 * shifted(obs, 3)
    valid = np.ones(N3, bool)
    valid[5000:5100] = False
    valid[16000:16050] = False
    noisy = np.where(valid, sim, 1e5)
    noisy_obs = np.where(valid, obs, 1e5)  # obs too: the producer's obs is finite at many invalid hours
    for f, kw in ((flowsig.annual_maxima, AM), (flowsig.top_peaks, PK),
                  (flowsig.centre_of_timing, {'start_month': 6, 'min_coverage': 0.8})):
        clean = f(T3, sim, obs, valid, **kw)
        assert f(T3, noisy, obs, valid, **kw) == clean and f(T3, sim, noisy_obs, valid, **kw) == clean, f.__name__
    for f in (flowsig.fhv, flowsig.fms, flowsig.decile_bias):
        assert f(noisy, obs, valid) == f(sim, obs, valid) == f(sim, noisy_obs, valid), f.__name__


# --- centre of timing ---------------------------------------------------------------------------


def test_centre_of_timing_of_a_constant_flow_is_mid_year():
    t = axis(365 * 24, start='2001-06-01T00')  # water year 2001 from June: 365 days
    r = flowsig.centre_of_timing(t, np.ones(len(t)), np.ones(len(t)), np.ones(len(t), bool), start_month=6,
                                 min_coverage=0.9)
    assert r.years == ((2001, 182.5, 182.5),) and r.median_diff_days == 0.0


def test_centre_of_timing_counts_only_covered_years_and_records_a_year_without_flow():
    t = axis(3 * 8760, start='2001-06-01T00')
    n = len(t)
    obs = 1.0 + pulse(n, 4000, 20.0, 48.0) + pulse(n, 12760, 20.0, 48.0) + pulse(n, 21520, 20.0, 48.0)
    valid = np.ones(n, bool)
    valid[100:3000] = False  # water year 2001 is 67 % covered
    sim = obs.copy()
    wy = flow.water_year(t, 6)
    sim[wy == 2003] = 0.0  # a model that is dry through 2003
    r = flowsig.centre_of_timing(t, sim, obs, valid, start_month=6, min_coverage=0.8)
    assert [y[0] for y in r.years] == [2002] and r.n_years == 1
    assert dict(r.dropped)[2003] and 2001 not in dict(r.dropped)  # not covered is not counted at all


def test_a_delay_reads_as_later_when_the_year_starts_at_low_flow():
    # a spring pulse centred on 25 November each year; sim is the same flow 5 days later
    t = axis(4 * 8760, start='2000-06-01T00')
    n = len(t)
    doy = ((t - H).astype('datetime64[D]') - (t - H).astype('datetime64[Y]')).astype(int)
    obs = 1.0 + 20.0 * np.exp(-0.5 * ((doy - 329) / 12.0) ** 2)
    sim = shifted(obs, 5 * 24)
    valid = np.ones(n, bool)
    valid[3000:3100] = False
    obs = np.where(valid, obs, np.nan)  # as a gauge record: NaN where not valid
    june = flowsig.centre_of_timing(t, sim, obs, valid, start_month=6, min_coverage=0.9)
    december = flowsig.centre_of_timing(t, sim, obs, valid, start_month=12, min_coverage=0.9)
    assert june.n_years == 4 and december.median_diff_days < 0.0  # December: the delay reads as an advance
    # Water year 2001 (whole, valid throughout): a delay of k days moves CT by k, less the share of flow its last k
    # days carry, which the delay wraps to the year's start: k - Y * (flow in the last k days) / (flow in the year).
    year = flow.water_year(t, 6) == 2001
    q = obs[year]
    expect = 5.0 - 365.0 * q[-5 * 24:].sum() / q.sum()
    assert june.years[1][0] == 2001 and june.years[1][2] - june.years[1][1] == pytest.approx(expect, abs=1e-6)
    assert june.median_diff_days > 2.5
