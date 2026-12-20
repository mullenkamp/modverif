# Resampling Inference

Permutation tests and multiple-comparison corrections. Deliberately **not** in
[`modverif.spatial`](spatial.md) — nothing here is spatial, and the next code to need a
family-wise correction is as likely to be a teleconnection analysis as a variogram.

!!! warning "Permutation tests here are one-sided, and the side is yours to choose"

    The default, `side='greater'`, asks *"is the observed statistic unusually **high**?"* — which
    suits Moran's I and variance-explained. A test against a **negative** prior — *"is this
    correlation unusually low?"* — needs `side='less'`.

    Calling the default on a lower-sided test reports very nearly its complement: a wrong answer that
    looks entirely reasonable, and one no amount of correction downstream will catch.

    There is no two-sided option. Every test this serves has a directional prior, and choosing a side
    after seeing the data is precisely what a p-value cannot survive.

## Why the add-one correction

[`permutation_pvalue`](#modverif.stats.permutation_pvalue) counts the observed statistic as one of
its own null draws — `(extreme + 1) / (n_null + 1)`. Without it, a p-value of exactly zero is
reportable, and that is never true: it only means the null sample was too small to resolve the tail.
With 999 permutations the smallest honest p-value is 0.001.

## Holm, and when not to use it

[`holm_adjust`](#modverif.stats.holm_adjust) controls the **family-wise error rate** — the chance of
*any* false positive across the whole family. It is uniformly more powerful than plain Bonferroni at
the same guarantee, so there is no reason to prefer Bonferroni.

Use it when a single false positive would change the conclusion — scanning distance bands for spatial
structure, say, where one spurious band is enough to claim structure that is not there. When the
question is instead *"what fraction of my many discoveries are false?"*, a false-discovery-rate
procedure is the right tool and Holm is needlessly conservative.

`scipy.stats.false_discovery_control` (scipy 1.11 or later) is that procedure; modverif does not wrap it.

## maxT, for tests whose draws were made together

[`maxt_adjust`](#modverif.stats.maxt_adjust) also controls the family-wise error rate. Unlike Holm, it uses the
dependence between the tests. Use it when every null draw gives a value for **every** test at once. A typical family is one
score at several accumulation lengths and neighbourhood sizes, against a null made by shifting the model in time:

```python
import numpy as np
from modverif.stats import maxt_adjust

shifts = range(1, n_steps)
observed = np.array([score(model, obs, scale) for scale in scales])                  # (K,)
null = np.array([[score(np.roll(model, s, axis=0), obs, scale) for scale in scales]  # (B, K): one shift per row
                 for s in shifts])
p = maxt_adjust(observed, null)      # one adjusted p per scale; p.min() is the p of the whole family
```

| | `holm_adjust` | `maxt_adjust` |
|---|---|---|
| needs | one p-value per test, from any source | the null draws themselves, one realisation per row |
| strongly correlated tests | conservative | uses the correlation |
| smallest p it can return, 42 tests and 647 draws | 0.065, so it can never reject at 0.05 | 0.0015 |

!!! warning "Missing values need a decision, so they are refused"

    If a test is undefined for every set alike (too few observed events, say), drop it from both inputs. If the *observed*
    statistic itself failed in a test, drop that test and keep only the draws that fail in exactly the same tests. Keeping
    every draw that is complete in the remaining tests gave false-positive rates of up to 0.32 at a nominal 0.05 in
    simulations. The docstring has the three lines.

There is no two-sided option. For a two-sided test, pass the statistics and their negatives as one family:
`maxt_adjust(np.r_[obs, -obs], np.c_[null, -null])`. Its smallest p is the two-sided p of the family.

## Ties and rounding

A draw that equals the observed statistic counts against it. Statistics with few distinct values tie often, and rounding can
put a tied draw just short. `maxt_adjust` therefore counts values within 1e-9 of a test's largest magnitude as tied. That
default was measured on real null draws: rounding separated equal scores by up to about 1e-10, far more than machine
precision. `permutation_pvalue` offers a tolerance as `rtol`. Its default is 0 to keep every published p-value.

## Block-bootstrap intervals: use `arch`

modverif has no block bootstrap. For intervals on autocorrelated daily series, use
[`arch.bootstrap.MovingBlockBootstrap`](https://arch.readthedocs.io/en/latest/bootstrap/timeseries-bootstraps.html) (NCSA
licence). Short records give intervals that are too narrow, whichever code draws the blocks. In our own check, a 90 %
percentile interval for the difference of two paired ratios of sums excluded zero in 24 % of cases where there was no
difference. That was over 21 independent days with 5-day blocks (about four blocks).

!!! note "Eta-squared is an effect size, not evidence"

    [`eta_squared`](#modverif.stats.eta_squared) rises **mechanically** with the number of groups —
    one group per point explains any field perfectly. Always pair it with a permutation test
    (shuffle values across fixed labels) or with out-of-sample skill before concluding a grouping is
    real.

## API

::: modverif.stats
    options:
      show_root_heading: false
      show_source: false
