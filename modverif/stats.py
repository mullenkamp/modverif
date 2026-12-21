"""
Resampling inference and multiple-comparison corrections.

Deliberately **not** in `modverif.spatial`: nothing here is spatial. A permutation p-value, two
family-wise error corrections (Holm, and maxT for tests whose null draws were made together) and a
variance-explained ratio are general statistical tools, and the
next code to need them is as likely to be a teleconnection analysis as a variogram. Burying them in a
module named for one application is how a second consumer ends up writing its own copy.

**WARNING:**
   **Permutation tests are one-sided here, and the side is the caller's to choose.** The default
   (``'greater'``) asks "is the observed statistic unusually *high*?", which suits Moran's I and
   variance-explained. A test against a *negative* prior -- "is this correlation unusually low?" --
   needs ``side='less'``, and calling the default on it silently reports very nearly its complement.
"""
import numpy as np


def holm_adjust(pvals) -> np.ndarray:
    """
    Holm--Bonferroni step-down adjusted p-values, returned in the input order.

    Controls the family-wise error rate: the probability of *any* false positive across the whole
    family. Uniformly more powerful than plain Bonferroni at the same guarantee, so there is no
    reason to prefer Bonferroni.

    Use this when a single false positive would change the conclusion -- for example when scanning
    distance bands for spatial structure, where one spurious band is enough to claim structure that
    is not there. When the question is instead "what fraction of my many discoveries are false?",
    a false-discovery-rate procedure is the better tool and this is needlessly conservative.

    Parameters
    ----------
    pvals : array-like
        Unadjusted p-values.

    Returns
    -------
    np.ndarray
        Adjusted p-values, aligned to the input order, each capped at 1.0 and non-decreasing in the
        sorted order (the step-down monotonicity that makes the family interpretable).
    """
    p = np.asarray(pvals, float)
    if not np.isfinite(p).all():
        # Python's max() propagates NaN unpredictably through the step-down running maximum, so a
        # NaN input silently emerges as a finite -- and often significant -- adjusted value. A
        # p-value that could not be computed must not be laundered into one that can be reported.
        raise ValueError('holm_adjust received non-finite p-values; a p-value that could not be '
                         'computed cannot be corrected. Drop or handle them before calling.')
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, idx in enumerate(np.argsort(p)):
        run = max(run, (m - rank) * p[idx])
        adj[idx] = min(run, 1.0)
    return adj


def maxt_adjust(observed, null, side: str = 'greater', rtol: float | None = None) -> np.ndarray:
    """
    Single-step maxT adjusted p-values on permutation-standardised statistics, one per test.

    Controls the family-wise error rate over a family of tests whose null draws were made together, such as one score at
    several accumulation lengths and neighbourhood sizes. It uses the dependence between the tests, so it can reject
    more than :func:`holm_adjust` when they are strongly correlated.

    Each test is standardised by its mean and SD over all ``B + 1`` sets: the observed one and the ``B`` draws. A set's
    maximum is its largest standardised value over the family. A test's adjusted p is the share of sets whose maximum
    reaches the observed value's standardised value in that test. The smallest adjusted p is the p of the whole family.

    Parameters
    ----------
    observed : array-like, shape (K,)
        The statistic of each test on the real data.
    null : array-like, shape (B, K)
        The same statistics on the null draws. **Row b must be one null realisation across every test**, for example one
        random shift of the model scored at every scale. The function cannot check this.
    side : {'greater', 'less'}
        ``'greater'`` (default) tests whether the observed values are unusually **high**, ``'less'`` whether they are
        unusually **low**. In a family that mixes the two, negate the statistics that are better when low.
    rtol : float, optional
        Two values closer than ``rtol`` times the test's largest magnitude count as tied, and a tie counts against the
        observed. Default: 1e-9, or 100 machine epsilons where an input is stored at lower precision (1.2e-5 for
        float32). The precision is read from the dtypes, so float32 values already cast to float64 get 1e-9.

    Returns
    -------
    np.ndarray, shape (K,)
        Adjusted p-values, each at least ``1 / (B + 1)``. A level of 0.05 therefore needs 19 draws or more.

    Raises
    ------
    ValueError
        If the shapes do not match, there are no draws, a value is missing or infinite, a test's draws are equal to
        within the tolerance (the null says nothing about it), a test's values are too small or too large to
        standardise in float64 (a spread below about 1e-160 or above about 1e150), or ``side`` is unknown.

    Notes
    -----
    **Missing values are refused, because the easy ways round them can bias the test.** Fill a masked array with NaN
    first. There are two cases:

    - *The test is left out by a rule that looks at no set*, for example because the observations hold too few events.
      Drop it from ``observed`` and from ``null``, even where the draws have values: the rule treats every set alike.
    - *The observed statistic itself failed*, and might not have under another draw. Drop the test, and keep only the
      draws that fail in exactly the same tests. Keeping every draw that is complete in the remaining tests gave
      false-positive rates of up to 0.32 at a nominal 0.05 in simulations where failure depended on the scores::

          ok = np.isfinite(observed)
          keep = (np.isfinite(null) == ok).all(axis=1)
          p = maxt_adjust(observed[ok], null[np.ix_(keep, ok)])

      The smallest p is then ``1 / (B' + 1)`` for the ``B'`` draws kept. If no draw fails where the observed did, none
      is kept, and these draws hold no valid test.

    **What is controlled.** If no test has an effect, the chance of any false positive is at most the level, for any
    number of draws and any shape of null. If some tests do have an effect, the guarantee for the others needs subset
    pivotality: the joint null of a group of tests must not depend on whether the other tests have an effect. Tests with
    heavy-tailed nulls supply more of the maxima than the others, which costs the others power.

    **The tolerance** follows the test's largest magnitude, not the observed value as in
    ``scipy.stats.monte_carlo_test``. Two tests with the same set of discrete values tie exactly, and rounding in the
    standardising breaks such ties even where the observed value is 0. The default of 1e-9 was measured on the null
    draws of four storm evaluations: rounding separated equal scores by up to about 1e-10 of their largest magnitude,
    far more than machine precision, and genuinely different scores were rarely closer than 1e-9. A statistic that
    carries absolute rounding noise around 0 should be rounded before the call. :func:`permutation_pvalue` has no
    tolerance by default.

    **Name and reference.** The single-step maxT adjusted p is eq. 11 of Ge, Dudoit and Speed (2003, Berkeley technical
    report 633), who attribute it to Westfall and Young (1993). Standardising by the mean and SD over all sets makes it
    the studentised maximum deviation test of Myllymaki et al. (2017, arXiv 1307.0239, eq. 21), which is two-sided. The
    values of the R package GET are reproduced in modverif's tests: two-sided through a mirrored family (the statistics
    and their negatives), and one-sided on curves centred beforehand, because GET's one-sided form does not centre. Two
    conventions differ from GET's: GET gives a test whose sets are all equal a weight of 0, where this function refuses
    it, and GET has no tie tolerance.
    """
    if side not in ('greater', 'less'):
        raise ValueError(f"side must be 'greater' or 'less', got {side!r}")
    observed, null = np.ma.asarray(observed), np.ma.asarray(null)
    if observed.ndim != 1 or null.ndim != 2 or null.shape[1] != len(observed) or not observed.size:
        raise ValueError(
            f'maxt_adjust needs observed of shape (K,) and null of shape (B, K), got {observed.shape} and {null.shape}')
    if not len(null):
        raise ValueError('maxt_adjust received no draws. If they were dropped to match where the observed statistic '
                         'failed, no draw failed there, and these draws hold no valid test.')
    if rtol is None:  # read before the cast: a float32 statistic ties to float32 rounding
        kinds = [a.dtype for a in (observed, null) if a.dtype.kind == 'f']
        rtol = max([1e-9] + [100 * float(np.finfo(k).eps) for k in kinds])
    observed, null = (np.ma.filled(a.astype(float), np.nan) for a in (observed, null))
    if not (np.isfinite(observed).all() and np.isfinite(null).all()):
        raise ValueError(
            'maxt_adjust received missing or infinite values. Drop a test that is undefined for every set alike from '
            'both inputs. If an observed statistic failed, also keep only the draws that fail in the same tests (see '
            'the docstring): other ways of dropping draws can inflate the false-positive rate.')
    flat = np.ptp(null, axis=0) <= rtol * np.abs(null).max(0)
    if flat.any():
        raise ValueError(f'maxt_adjust: the draws of test(s) {np.flatnonzero(flat).tolist()} are all equal (to within '
                         'rtol), so they are no null to compare with. Drop those tests from both inputs.')
    sets = (1 if side == 'greater' else -1) * np.vstack([observed, null])
    by_test = np.ascontiguousarray(sets.T)  # numpy sums a contiguous row pairwise, so its rounding grows slowly with B
    with np.errstate(all='ignore'):
        sd = by_test.std(1)
        z = (sets - by_test.mean(1)) / sd
    if not (np.isfinite(sd).all() and (sd > 0).all() and np.isfinite(z).all()):
        raise ValueError('maxt_adjust: the values of a test are too small or too large to standardise in float64. '
                         'Rescale them.')
    tol = rtol * np.abs(sets).max(0) / sd
    return (z.max(1)[:, None] >= z[0] - tol).mean(0)


def permutation_pvalue(observed: float, null, side: str = 'greater', rtol: float = 0.0) -> float:
    """
    One-sided permutation p-value with the add-one correction.

    The ``+1`` in both numerator and denominator counts the observed statistic as one of its own
    null draws. Without it a p-value of exactly 0 is reportable, which is never true -- it just means
    the null sample was too small to resolve the tail.

    Parameters
    ----------
    observed : float
        The statistic computed on the real data.
    null : array-like
        Statistics from the permuted replicates. Non-finite entries are **dropped**, and the
        denominator counts only what survived -- a replicate whose statistic failed to compute is
        not evidence either way, and leaving it in the denominator deflates the p-value.
    side : {'greater', 'less'}
        ``'greater'`` (default) tests whether ``observed`` is unusually **high**; ``'less'`` whether
        it is unusually **low**. There is no two-sided option: the tests this serves all have a
        directional prior, and picking a side after seeing the data is what the correction above
        cannot save you from.
    rtol : float
        A draw within ``rtol * abs(observed)`` of the observed value counts as tied with it, hence as extreme. The
        default of 0 counts exact ties only, so a draw one rounding step short of the observed value counts as beaten.
        ``scipy.stats.monte_carlo_test`` uses 100 machine epsilons (2.2e-14 for float64, 1.2e-5 for float32), which is
        the better choice for statistics with repeated values. It is relative to the observed value, so it is 0 where
        that value is 0. :func:`maxt_adjust` has a tolerance by default.

    Returns
    -------
    float
        p-value in ``(0, 1]``.

    Raises
    ------
    ValueError
        If ``observed`` is not finite, or no finite null replicates remain.

    Notes
    -----
    **A non-finite ``observed`` is refused rather than scored.** Every comparison against NaN is
    False, so a NaN statistic would score zero extremes and return the *smallest reportable
    p-value* -- on **both** sides simultaneously. That is the most dangerous possible failure for
    this function: a statistic that could not be computed reported as maximally significant.
    Callers whose statistic can legitimately fail (too few samples, say) must check before calling.
    """
    null = np.asarray(null, float)
    if not np.isfinite(observed):
        raise ValueError(
            f'permutation_pvalue received a non-finite observed statistic ({observed!r}). NaN '
            f'compares False against everything, so scoring it would report maximum significance '
            f'on both sides. Check your statistic is computable before testing it.')
    finite = np.isfinite(null)
    if not finite.any():
        raise ValueError('permutation_pvalue received no finite null replicates')
    null = null[finite]
    tol = rtol * np.abs(observed)
    if side == 'greater':
        extreme = np.sum(null >= observed - tol)
    elif side == 'less':
        extreme = np.sum(null <= observed + tol)
    else:
        raise ValueError(f"side must be 'greater' or 'less', got {side!r}")
    return (extreme + 1) / (len(null) + 1)


def eta_squared(z, labels) -> float:
    """
    Fraction of a field's variance explained by group means (between-SS / total-SS).

    The natural effect size for "do these groups capture anything?" -- but on its own it is not
    evidence, because **eta-squared rises mechanically with the number of groups**. Enough clusters
    will explain any field perfectly. Pair it with a permutation test (shuffle the values across
    fixed group labels) or with out-of-sample skill before concluding the grouping is real.

    Parameters
    ----------
    z : array-like
        Field values.
    labels : array-like
        Group label per value; any hashable labels, not necessarily contiguous integers.

    Returns
    -------
    float
        Ratio in ``[0, 1]``, or NaN if the field has no variance to explain.
    """
    z = np.asarray(z, float)
    labels = np.asarray(labels)
    gmean = z.mean()
    tot = float(np.sum((z - gmean) ** 2))
    if tot <= 0:
        return np.nan
    between = 0.0
    for c in np.unique(labels):
        m = labels == c
        between += m.sum() * (z[m].mean() - gmean) ** 2
    return float(between / tot)
