"""
The stage gate: whether a change to a river-flow model is kept, judged on split-sample validation scores at several
gauges. Built for thalweg (``thalweg/docs/evaluation.md`` §2.3), but nothing here knows about thalweg or a model.

**The rule,** for each end of the flow range (raw KGE′ and the low-flow score, ``modverif.flowskill``), with m the
loss that does not matter:

    better(x) = x.low > 0  and x.delta >=  m/2     clearly helps
    worse(x)  = x.high < 0 and x.delta <= -m       confidently worse, by at least m

    if worse(pooled) at either end:         leave out, "confidently worse"
    if not better(pooled) at either end:    leave out, "could not tell" if a gain of m/2 is still possible,
                                            otherwise "no clear benefit"
    if the pooled low <= -m at an end,
       or a confident pooled loss (high < 0, delta <= -m/2) at an end,
       or any gauge's point delta <= -m at either end,
       or the seeds disagree:               decide (it helps, but a person looks)
    otherwise:                              keep

``require_gain=False`` skips the second line, for an addition justified by a capability with its own test
(evaluation §2.4), which must only not harm flow.

**The interval.** Each score is computed directly on the hours. Within each of the split sample's two directions, each
water year is left out jointly across gauges and Δ is recomputed. The delete-one jackknife over those values gives each
direction's variance. The directions' years are disjoint, so Δ = mean of the directions and SE² = (SE²_A + SE²_B) / 4.
The interval is Δ ± t·SE with n_years − 2 degrees of freedom. A gauge that does not score a year contributes its full
Δ to the pooled value without that year. There are no random numbers: the same inputs give the same verdict.

**What the interval does not contain.** It treats water years as independent, so serial correlation in a stage's yearly
effect narrows it (``lag1`` reports that correlation, poorly resolved at 33 years). It holds the calibrated stages
fixed, so calibration-sample variance is outside it. A direction's stages are fitted on the other direction's years, so
the directions are not exactly independent.

**Seeds.** A stage's score is the mean over its calibration seeds, and the two stages may have different numbers of
them. Seeds whose scores differ by more than
``seed_spread_limit`` send the stage to a person rather than widening the interval.

**Alternatives, not additions.** To choose between two stages A and B where neither nests in the other, run
``compare`` both ways (A as parent of B, and B as parent of A), with ``require_gain=True``, and read:

    A→B                              B→A                              outcome
    keep                             not keep                         B
    not keep                         keep                             A
    decide (either way)                                               a person decides
    leave out, "confidently worse"   leave out, "confidently worse"   a trade-off: a person decides
    leave out (any other reason)     leave out (any other reason)     a tie: the caller's declared tie rule

"Not keep" in the first two rows is always "leave out": keep against decide does not occur. The trade-off row exists
because "confidently worse" is checked before "helps": two stages that each beat the other by
m or more at one end are both left out, which is not a tie. Under ``require_gain=False`` two equivalent stages give
keep both ways; that is an equivalence question, not a choice between alternatives, and the table does not apply.
No function implements the table yet: it waits for a caller that needs it.
"""
import math
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from modverif.flowskill import kge_prime, low_flow_score

ENDS = ('kge_prime', 'low_flow')
KEEP, DECIDE, LEAVE_OUT = 'keep', 'decide', 'leave out'
CONFIDENTLY_WORSE, NO_CLEAR_BENEFIT, COULD_NOT_TELL = 'confidently worse', 'no clear benefit', 'could not tell'
MIN_YEARS = 3  # in a direction; a gauge in it needs two, so that a year can be left out


@dataclass(frozen=True)
class Rules:
    margin: dict  # {end: m}
    gain_fraction: float  # the smallest gain that counts, as a fraction of m
    confidence: float  # of the two-sided interval
    seed_spread_limit: float  # the largest difference between a stage's seed scores before a person looks


@dataclass(frozen=True)
class Cell:
    """One gauge and direction, on its scored hours. ``parent`` and ``child`` are (seeds, hours); ε is fixed."""
    parent: np.ndarray
    child: np.ndarray
    obs: np.ndarray
    years: np.ndarray
    eps: float


@dataclass(frozen=True)
class Estimate:
    delta: float
    se: float
    low: float
    high: float


@dataclass(frozen=True)
class Result:
    verdict: str
    reason: str
    pooled: dict  # {end: Estimate}
    per_gauge: dict  # {gauge: {end: Estimate}}
    seed_spread: float
    lag1: dict = field(default_factory=dict)  # {end: lag-1 correlation of the yearly effect, nan if undefined}


def score(end, sim, obs, eps):
    if end == 'kge_prime':
        return kge_prime(sim, obs).score
    if end == 'low_flow':
        return low_flow_score(sim, obs, eps).score
    raise ValueError(f'unknown end {end!r}')


def jackknife_variance(left_out):
    """The delete-one jackknife variance from the statistic with each unit left out."""
    x = np.asarray(left_out, dtype=np.float64)
    return (len(x) - 1) / len(x) * ((x - x.mean()) ** 2).sum()


def pseudo_lag1(direction_series):
    """
    The lag-1 correlation of a yearly effect, from each direction's {year: statistic with that year left out}. Each
    year's effect is its jackknife pseudo-value, which depends on the left-out statistic through −(n − 1). Only pairs of
    adjacent years within a direction count. NaN when no pair or no variation exists.
    """
    num, den = 0.0, 0.0
    pairs = 0
    for series in direction_series:
        years = sorted(series)
        x = -np.array([series[y] for y in years])
        x = x - x.mean()
        den += (x * x).sum()
        for i in range(len(years) - 1):
            if years[i + 1] == years[i] + 1:
                num += x[i] * x[i + 1]
                pairs += 1
    return num / den if pairs and den > 0.0 else math.nan


def interval(delta, se, df, confidence):
    half = float(stats.t.ppf(1 - (1 - confidence) / 2, df)) * se
    return Estimate(float(delta), float(se), float(delta - half), float(delta + half))


def gauge_concern(gauge, end):
    """The words in a "decide" reason for a gauge whose point Δ is at or below −m at this end."""
    return f'gauge {gauge} at {end}'


def better(e, m, gain_fraction):
    return e.low > 0.0 and e.delta >= m * gain_fraction


def worse(e, m):
    return e.high < 0.0 and e.delta <= -m


def verdict(pooled, per_gauge, rules, seed_spread=0.0, require_gain=True):
    """The rule in the module docstring. Returns (verdict, reason). A non-finite estimate is refused, not judged."""
    every = [*pooled.values(), *(e for ends in per_gauge.values() for e in ends.values())]
    values = [v for e in every for v in (e.delta, e.se, e.low, e.high)]
    if not all(math.isfinite(v) for v in values) or not math.isfinite(seed_spread):
        raise ValueError('a non-finite estimate cannot be judged: every comparison with NaN is False')
    margin, gain = rules.margin, rules.gain_fraction
    harmed = [e for e in ENDS if worse(pooled[e], margin[e])]
    if harmed:
        return LEAVE_OUT, f'{CONFIDENTLY_WORSE}: {", ".join(harmed)}'
    if require_gain and not any(better(pooled[e], margin[e], gain) for e in ENDS):
        possible = any(pooled[e].high >= margin[e] * gain for e in ENDS)
        return LEAVE_OUT, COULD_NOT_TELL if possible else NO_CLEAR_BENEFIT
    concerns = []
    for e in ENDS:
        p, m = pooled[e], margin[e]
        if p.low <= -m:
            concerns.append(f'cannot exclude a loss of m at {e}')
        if p.high < 0.0 and p.delta <= -m * gain:
            concerns.append(f'a confident loss at {e}')
        concerns += [gauge_concern(g, e) for g, ends in per_gauge.items() if ends[e].delta <= -m]
    if seed_spread > rules.seed_spread_limit:
        concerns.append(f'the seeds disagree ({seed_spread:.2e})')
    if concerns:
        return DECIDE, '; '.join(concerns)
    return KEEP, 'helps; any loss is under m' if require_gain else 'no loss of m at either end or any gauge'


def _check_rules(rules):
    bad = [e for e in ENDS if not (math.isfinite(rules.margin.get(e, math.nan)) and rules.margin[e] > 0.0)]
    if bad:
        raise ValueError(f'the margin must be positive and finite at every end: {bad}')
    if not 0.0 < rules.gain_fraction <= 1.0 or not 0.0 < rules.confidence < 1.0:
        raise ValueError(f'gain_fraction and confidence out of range: {rules.gain_fraction}, {rules.confidence}')
    if not (math.isfinite(rules.seed_spread_limit) and rules.seed_spread_limit >= 0.0):
        raise ValueError(f'seed_spread_limit must be finite and non-negative: {rules.seed_spread_limit}')


def _check(key, c, single_seed):
    parent, child, obs, years = (np.asarray(a) for a in (c.parent, c.child, c.obs, c.years))
    if parent.ndim != 2 or child.ndim != 2 or obs.ndim != 1 or years.shape != obs.shape:
        raise ValueError(f'{key}: parent and child must be (seeds, hours), obs and years (hours,)')
    if parent.shape[1] != len(obs) or child.shape[1] != len(obs):
        raise ValueError(f'{key}: the stages are not on the observed hours: {parent.shape}, {child.shape}, {obs.shape}')
    fewest = min(len(parent), len(child))
    if fewest < 1 or (fewest < 2 and not single_seed):
        raise ValueError(f'{key}: {fewest} seed(s); a stage needs at least two unless single_seed is set')
    if not (np.isfinite(c.eps) and c.eps > 0.0):
        raise ValueError(f'{key}: ε must be positive and finite, got {c.eps}')
    if len(np.unique(years)) < 2:
        raise ValueError(f'{key}: fewer than 2 water years')


def _scores(end, sims, obs, eps, keep=None):
    if keep is None:
        return np.array([score(end, s, obs, eps) for s in sims])
    return np.array([score(end, s[keep], obs[keep], eps) for s in sims])


def compare(cells, rules, require_gain=True, single_seed=False):
    """
    The child stage against its parent. ``cells`` is {(gauge, direction): Cell}, every gauge in every direction. Only
    plain arrays cross here: selecting the scored hours and keeping ε and the hours equal between stages is the
    caller's.
    """
    _check_rules(rules)
    gauges = sorted({g for g, _ in cells})
    directions = sorted({d for _, d in cells})
    if len(directions) != 2:
        raise ValueError(f'a split sample has two directions, got {directions}')
    missing = [(g, d) for g in gauges for d in directions if (g, d) not in cells]
    if missing:
        raise ValueError(f'gauge and direction pairs missing: {missing}')
    for key, c in cells.items():
        _check(key, c, single_seed)
    all_years = {d: [int(y) for y in np.unique(np.concatenate([np.asarray(cells[(g, d)].years) for g in gauges]))]
                 for d in directions}
    if any(len(y) < MIN_YEARS for y in all_years.values()):
        raise ValueError(f'a direction has fewer than {MIN_YEARS} water years')
    if set(all_years[directions[0]]) & set(all_years[directions[1]]):
        raise ValueError('the directions share water years: their variances would not add')
    df = sum(len(y) for y in all_years.values()) - len(directions)
    pooled, per_gauge, lag1 = {}, {g: {} for g in gauges}, {}
    spread = 0.0
    D = 2
    for end in ENDS:
        full = {}  # {(gauge, direction): Δ}
        without = {}  # {(gauge, direction): {year: Δ without it}}, only the years the gauge scores
        for (g, d), c in cells.items():
            obs, years = np.asarray(c.obs, np.float64), np.asarray(c.years)
            a, b = _scores(end, c.child, obs, c.eps), _scores(end, c.parent, obs, c.eps)
            spread = max(spread, float(np.ptp(a)), float(np.ptp(b)))
            full[(g, d)] = a.mean() - b.mean()
            without[(g, d)] = {}
            for y in np.unique(years):
                k = years != y
                without[(g, d)][int(y)] = (_scores(end, c.child, obs, c.eps, k).mean()
                                           - _scores(end, c.parent, obs, c.eps, k).mean())
        for g in gauges:
            delta = np.mean([full[(g, d)] for d in directions])
            var = sum(jackknife_variance(list(without[(g, d)].values())) for d in directions) / D ** 2
            own = sum(len(without[(g, d)]) for d in directions) - D
            per_gauge[g][end] = interval(delta, math.sqrt(var), own, rules.confidence)
        series, var = [], 0.0
        for d in directions:
            s = {y: float(np.mean([without[(g, d)].get(y, full[(g, d)]) for g in gauges])) for y in all_years[d]}
            series.append(s)
            var += jackknife_variance(list(s.values()))
        delta = np.mean([np.mean([full[(g, d)] for g in gauges]) for d in directions])
        pooled[end] = interval(delta, math.sqrt(var / D ** 2), df, rules.confidence)
        lag1[end] = pseudo_lag1(series)
    v, why = verdict(pooled, per_gauge, rules, spread, require_gain)
    return Result(v, why, pooled, per_gauge, spread, lag1)
