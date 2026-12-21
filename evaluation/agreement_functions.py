"""
Agreement functions used by external_evaluator_analysis.py.

That script loads kripp_alpha, wkappa and holm from the agreement analysis of
the first revision (revision/results_revision/02_clinician_validation/analysis.py
in the study workspace), which is not part of this repository because it reads
the evaluators' ratings. The three functions are copied here without change, so
that the computation behind Table VII can be read.

Krippendorff's alpha uses the interval metric: observed disagreement is the
pairwise squared difference among the available ratings of an item, each item
weighted by 1 / (m - 1); expected disagreement is the population variance of all
pooled ratings.
"""
import itertools
import numpy as np


def kripp_alpha(mat):
    """Krippendorff's alpha, interval metric. mat: items x raters, NaN ok."""
    vals = mat.values
    pairs_do = n_do = 0.0
    allv = vals[np.isfinite(vals)]
    if len(allv) < 2:
        return np.nan
    for row in vals:
        v = row[np.isfinite(row)]
        m = len(v)
        if m < 2:
            continue
        d = sum((a - b) ** 2 for a, b in itertools.combinations(v, 2))
        pairs_do += d / (m - 1)
        n_do += m
    if n_do == 0:
        return np.nan
    Do = pairs_do / n_do
    De = allv.var()  # expected interval disagreement = variance of all codes
    return 1 - Do / De if De > 0 else np.nan


def wkappa(a, b):
    """Quadratic-weighted kappa for two rating vectors (1-5)."""
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 4:
        return np.nan
    cats = np.arange(1, 6)
    W = 1 - (cats[:, None] - cats[None, :]) ** 2 / (len(cats) - 1) ** 2
    O = np.zeros((5, 5))
    for x, y in zip(a, b):
        O[int(x) - 1, int(y) - 1] += 1
    O /= O.sum()
    r, c = O.sum(1), O.sum(0)
    E = np.outer(r, c)
    po, pe = (W * O).sum(), (W * E).sum()
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj
