"""
Flow signatures: what kind of error a simulation of river flow makes, to read beside the skill scores.

Built for thalweg's comparison report (``thalweg/docs/evaluation.md`` §2.2, "explain, don't vote"), but nothing here
knows about thalweg or a model. The flow-duration signatures follow Yilmaz, Gupta and Wagener (2008, Appendix A), and
the centre of timing follows Stewart, Cayan and Dettinger (2005, Eq. 1).

**Inputs.** Each function takes simulated and observed flow and one ``valid`` mask on a contiguous, period-ending UTC
hourly axis (``times``, where a function needs time). ``valid`` selects the hours that count, for **both** series: sim
is read only where obs is valid. At a valid hour both series must be finite and non-negative; elsewhere either may be
NaN (a stage store writes NaN outside a run's window). A shape mismatch, a gapped axis, or a non-finite or negative
value at a valid hour raises.

**Undefined is not silent.** Every result carries its counts, and a NaN value always comes with a ``reason``.

**The signatures:**

- **FHV:** the % bias in the volume of the flow-duration curve's top 2 % (exceedance 0–0.02; Yilmaz's A3). Each series
  is sorted on its own, so FHV is blind to timing. k = max(1, ⌊2n/100⌋) values of each.
- **FMS:** the % bias in the slope of the flow-duration curve between exceedance 0.2 and 0.7, on log flow (Yilmaz's
  A2). The flows at those exceedances are ``np.quantile`` (linear interpolation) at non-exceedance 0.8 and 0.3. It is
  the curve's slope, also blind to timing; it is not "flashiness".
- **FLV is not provided.** Yilmaz's A4 is a log-space shape measured from the minimum flow, so it does not change when
  a series is multiplied by a constant, and one near-zero value dominates it. ``flowskill.beta_low`` measures the low
  segment's volume ratio instead; the two are different quantities.
- **Bias by observed-flow decile:** the valid hours ranked by observed flow (a stable sort, so ties split in time
  order) and cut into ten bins, lowest first. For each, (Σsim − Σobs)/Σobs. This is **conditioned on obs**: a pure
  timing error, with no volume error, reads as a negative bias in the top decile.
- **Annual maxima:** in each water year whose valid-hour coverage reaches ``min_coverage``, the observed and simulated
  maxima. A year is dropped, and counted, when its observed maximum has an invalid hour (or the record's edge) within
  ±``window_h`` (a flood the gauge did not record, whose edge would stand in for it), or when either series' maximum
  is not that series' largest flow within ±``window_h`` (the edge of a flood that peaks in the neighbouring year). The
  ratio compares sizes over every kept year, whatever the events; the lag is summarised only over the years whose two
  maxima fall within ±``window_h`` of each other (inclusive: sim's maximum is searched over the whole year, so a lag
  of exactly ``window_h`` is a measured lag), because a lag between two different storms is not a timing error.
  Two limits: a flat crest of exactly equal values on both sides of the boundary is kept in both years, and a flood
  that falls wholly inside an outage leaves no trace (the year is kept on its largest recorded event).
- **Top-N peaks:** an observed peak is an hour that is the largest observed flow within ±``window_h``, with every hour
  of that window valid, and higher than the hour before it (so a flat stretch is no peak, and a flat crest counts once,
  at its first hour). Peaks are taken greedily, highest first (equal flows in time order), each at least
  ``separation_h`` hours from those already taken; ``separation_h`` may not be shorter than ``window_h``. Sim's
  largest flow within ±``window_h`` gives a ratio and a lag; a lag at either edge of the window (exclusive: the search
  stopped there) means no simulated peak was found, so that peak is "unmatched" and left out of both medians.
- **Centre of timing:** the flow-weighted mean time of each covered year (CT = Σtq/Σq), in days from the year's start,
  for sim and obs on the same valid hours; summarised as the median of CT(sim) − CT(obs), positive when sim is later.
  ``start_month`` should be the gauge's low-flow season (Stewart et al. used 1 October in western North America): a
  year that starts at high flow turns a delay into an apparent advance.
"""
import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter1d

from modverif import flow

HOUR = flow.HOUR
N_DECILES = 10


def _check(sim, obs, valid, times=None):
    sim = np.asarray(sim, dtype=float)
    obs = np.asarray(obs, dtype=float)
    valid = np.asarray(valid, bool)
    if sim.ndim != 1 or sim.shape != obs.shape or valid.shape != obs.shape:
        raise ValueError(f'sim, obs and valid must be 1-D and the same length, got {sim.shape}, {obs.shape}, '
                         f'{valid.shape}')
    if not (np.isfinite(sim[valid]).all() and np.isfinite(obs[valid]).all()):
        raise ValueError('sim and obs must be finite at every valid hour')
    if (sim[valid] < 0).any() or (obs[valid] < 0).any():
        raise ValueError('a negative flow at a valid hour')
    if valid.sum() < 2:
        raise ValueError(f'at least two valid hours are needed, got {int(valid.sum())}')
    if times is None:
        return sim, obs, valid
    t = np.asarray(times).astype('datetime64[h]')
    if t.shape != obs.shape:
        raise ValueError('times must have the same length as the flows')
    if not (np.diff(t) == HOUR).all():
        raise ValueError('the hourly axis must be contiguous (one hour apart)')
    return sim, obs, valid, t


def _median(values):
    return float(np.median(values)) if len(values) else math.nan


@dataclass(frozen=True)
class Value:
    """A signature's value, the number of hours (or values) behind it, and why it is NaN when it is."""
    value: float
    n: int
    reason: str = ''


def fhv(sim, obs, valid) -> Value:
    """% bias in the volume of the top 2 % of the flow-duration curve (Yilmaz et al. 2008, A3). ``n`` is k."""
    sim, obs, valid = _check(sim, obs, valid)
    s = np.sort(sim[valid])[::-1]
    o = np.sort(obs[valid])[::-1]
    k = max(1, 2 * len(o) // 100)
    vo = o[:k].sum()
    if not vo > 0:
        return Value(math.nan, k, 'the observed top 2 % holds no flow')
    return Value(float(100.0 * (s[:k].sum() - vo) / vo), k)


def fms(sim, obs, valid) -> Value:
    """% bias in the flow-duration curve's slope between exceedance 0.2 and 0.7, on log flow (Yilmaz et al. 2008,
    A2). ``n`` is the number of valid hours."""
    sim, obs, valid = _check(sim, obs, valid)
    n = int(valid.sum())
    s1, s2 = np.quantile(sim[valid], [0.8, 0.3])
    o1, o2 = np.quantile(obs[valid], [0.8, 0.3])
    if min(s1, s2, o1, o2) <= 0:
        return Value(math.nan, n, 'a flow at exceedance 0.2 or 0.7 is zero, so its log is undefined')
    slope_o = math.log(o1) - math.log(o2)
    if slope_o == 0:
        return Value(math.nan, n, 'the observed mid-segment is flat, so a relative bias is undefined')
    return Value(float(100.0 * ((math.log(s1) - math.log(s2)) - slope_o) / slope_o), n)


@dataclass(frozen=True)
class DecileBias:
    """(Σsim − Σobs)/Σobs in each observed-flow decile, lowest first, with each bin's hours and reasons."""
    bias: tuple
    n: tuple
    reason: tuple


def decile_bias(sim, obs, valid) -> DecileBias:
    """Relative bias by observed-flow decile: valid hours ranked by obs (stable), ten bins, lowest flows first."""
    sim, obs, valid = _check(sim, obs, valid)
    s, o = sim[valid], obs[valid]
    if len(o) < N_DECILES:
        raise ValueError(f'at least {N_DECILES} valid hours are needed, got {len(o)}')
    bias, n, reason = [], [], []
    for b in np.array_split(np.argsort(o, kind='stable'), N_DECILES):
        vo = o[b].sum()
        n.append(int(len(b)))
        if vo > 0:
            bias.append(float((s[b].sum() - vo) / vo))
            reason.append('')
        else:
            bias.append(math.nan)
            reason.append('no observed flow in this decile')
    return DecileBias(tuple(bias), tuple(n), tuple(reason))


def _window_ok(valid, w):
    """True where every hour within ±w is valid and inside the record."""
    if len(valid) < 2 * w + 1:  # np.convolve's 'same' would return the kernel's length
        return np.zeros(len(valid), bool)
    bad = np.convolve((~valid).astype(int), np.ones(2 * w + 1, int), mode='same')
    ok = bad == 0
    ok[:w] = False
    ok[len(ok) - w:] = False
    return ok


def _check_window(window_h, name='window_h'):
    if int(window_h) != window_h or window_h < 1:
        raise ValueError(f'{name} must be a positive whole number of hours, got {window_h}')
    return int(window_h)


@dataclass(frozen=True)
class AnnualMaxima:
    """
    Per water year ``(year, obs_max, sim_max, ratio, lag_h, matched)`` for the years kept, ``dropped`` as
    ``(year, reason)``, and the summary: the median ratio over kept years, the share of kept years matched (their two
    maxima within ±window), the median signed lag (sim − obs, hours) over matched years, and how many years were
    counted (covered) in all.
    """
    years: tuple
    dropped: tuple
    n_counted: int
    median_ratio: float
    fraction_matched: float
    median_lag_h: float
    reason: str = ''


def annual_maxima(times, sim, obs, valid, *, start_month: int, min_coverage: float, window_h: int) -> AnnualMaxima:
    """Annual maxima of sim and obs in each covered water year; see the module docstring for the rules."""
    sim, obs, valid, t = _check(sim, obs, valid, times)
    w = _check_window(window_h)
    wy = flow.water_year(t, start_month)
    counted = flow.counted_years(flow.coverage(t, valid, start_month), min_coverage)
    ok = _window_ok(valid, w)
    obs_local = maximum_filter1d(np.where(valid, obs, -np.inf), size=2 * w + 1, mode='constant', cval=-np.inf)
    sim_local = maximum_filter1d(np.where(valid, sim, -np.inf), size=2 * w + 1, mode='constant', cval=-np.inf)
    rows, dropped = [], []
    for y in counted:
        m = valid & (wy == y)
        io = int(np.argmax(np.where(m, obs, -np.inf)))
        js = int(np.argmax(np.where(m, sim, -np.inf)))
        if not obs[io] > 0:
            dropped.append((int(y), 'no observed flow'))
            continue
        if not ok[io]:
            dropped.append((int(y), f'an invalid hour, or the record\'s edge, within ±{w} h of the observed maximum'))
            continue
        if obs[io] < obs_local[io]:
            dropped.append((int(y), 'the observed maximum is the edge of a larger flood in the next or previous year'))
            continue
        if sim[js] < sim_local[js]:  # the same rule for sim, so its "maximum" is never a neighbouring flood's limb
            dropped.append((int(y), 'the simulated maximum is the edge of a larger flood in the next or previous year'))
            continue
        lag = js - io
        rows.append((int(y), float(obs[io]), float(sim[js]), float(sim[js] / obs[io]), int(lag), abs(lag) <= w))
    matched = [r[4] for r in rows if r[5]]
    if not rows:
        reason = 'no covered water year' if not counted else 'every covered year was dropped'
    elif not matched:
        reason = f'no year\'s simulated maximum falls within ±{w} h of the observed one, so no lag is summarised'
    else:
        reason = ''
    return AnnualMaxima(tuple(rows), tuple(dropped), len(counted), _median([r[3] for r in rows]),
                        len(matched) / len(rows) if rows else math.nan, _median(matched), reason)


@dataclass(frozen=True)
class Peaks:
    """
    ``peaks`` as ``(time, obs, sim_max, ratio, lag_h, matched)``, highest observed first; the medians of the ratio and
    the signed lag (sim − obs, hours) over matched peaks; ``n_unmatched``; and a reason when fewer than ``n`` qualify.
    """
    peaks: tuple
    median_ratio: float
    median_lag_h: float
    n_unmatched: int
    reason: str = ''


def top_peaks(times, sim, obs, valid, *, n: int, separation_h: int, window_h: int) -> Peaks:
    """The top ``n`` observed peaks and sim's response to each; see the module docstring for the rules."""
    sim, obs, valid, t = _check(sim, obs, valid, times)
    w = _check_window(window_h)
    sep = _check_window(separation_h, 'separation_h')
    if sep < w:
        raise ValueError(f'separation_h ({sep}) must be at least window_h ({w}), or a ragged crest counts twice')
    if int(n) != n or n < 1:
        raise ValueError(f'n must be a positive integer, got {n}')
    local_max = maximum_filter1d(np.where(valid, obs, -np.inf), size=2 * w + 1, mode='constant', cval=-np.inf)
    rises = np.r_[False, obs[1:] > obs[:-1]]  # so a flat stretch is no peak, and a flat crest counts once
    cand = np.flatnonzero(_window_ok(valid, w) & (obs == local_max) & rises)
    cand = cand[np.argsort(-obs[cand], kind='stable')]  # highest first; equal flows in time order
    taken = []
    for i in cand:
        if len(taken) == n:
            break
        if all(abs((t[i] - t[k]) / HOUR) >= sep for k in taken):
            taken.append(int(i))
    rows = []
    for i in taken:
        j = i - w + int(np.argmax(sim[i - w:i + w + 1]))
        lag = j - i
        rows.append((str(t[i]), float(obs[i]), float(sim[j]), float(sim[j] / obs[i]) if obs[i] > 0 else math.nan,
                     int(lag), abs(lag) < w))
    matched = [r for r in rows if r[5]]
    reasons = [] if len(rows) == n else [f'only {len(rows)} of {n} peaks qualify']
    if rows and not matched:
        reasons.append(f'no simulated peak within ±{w} h of any observed peak, so the medians are undefined')
    return Peaks(tuple(rows), _median([r[3] for r in matched]), _median([r[4] for r in matched]),
                 len(rows) - len(matched), '; '.join(reasons))


@dataclass(frozen=True)
class Timing:
    """
    Per year ``(year, ct_obs_days, ct_sim_days)``; covered years left out, as ``(year, reason)``; the median of
    CT(sim) − CT(obs) in days; the years used.
    """
    years: tuple
    dropped: tuple
    median_diff_days: float
    n_years: int
    reason: str = ''


def centre_of_timing(times, sim, obs, valid, *, start_month: int, min_coverage: float) -> Timing:
    """Stewart et al.'s centre of timing per covered year from ``start_month``, for sim and obs on the same hours."""
    sim, obs, valid, t = _check(sim, obs, valid, times)
    wy = flow.water_year(t, start_month)
    counted = flow.counted_years(flow.coverage(t, valid, start_month), min_coverage)
    rows, dropped = [], []
    for y in counted:
        m = valid & (wy == y)
        start = np.datetime64(f'{y:04d}-{start_month:02d}-01T00', 'h')
        tt = ((t[m] - HOUR - start) / HOUR + 0.5) / 24.0  # each hour's midpoint, in days from the year's start
        so, ss = obs[m].sum(), sim[m].sum()
        if not so > 0:
            dropped.append((int(y), 'no observed flow'))
        elif not ss > 0:
            dropped.append((int(y), 'no simulated flow'))
        else:
            rows.append((int(y), float((tt * obs[m]).sum() / so), float((tt * sim[m]).sum() / ss)))
    diffs = [r[2] - r[1] for r in rows]
    reason = '' if rows else ('no covered year' if not counted else 'no covered year has flow in both series')
    return Timing(tuple(rows), tuple(dropped), _median(diffs), len(rows), reason)
