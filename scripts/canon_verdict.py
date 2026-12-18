# Behavioral estimators from the receipt-pinned canon_verdict.py (see source manifest).
import numpy as np

B16_NBOOT = 10000

def b16_sdt(pred, lab):
    """Owner function sdt of the Fig 3 / Fig 4 scorers, verbatim: (d prime, criterion)."""
    from statistics import NormalDist
    zf = NormalDist().inv_cdf
    ap, tr = np.asarray(pred, int) // 2, np.asarray(lab, int) // 2
    n1, n0 = int((tr == 1).sum()), int((tr == 0).sum())
    h1, f1 = int(((ap == 1) & (tr == 1)).sum()), int(((ap == 1) & (tr == 0)).sum())
    zh, zfa = zf((h1 + .5) / (n1 + 1)), zf((f1 + .5) / (n0 + 1))
    return zh - zfa, -(zh + zfa) / 2


def _b16_draw(n):
    return np.random.default_rng(0).integers(n, size=(B16_NBOOT, n))


def _b16_boot(v, n=None):
    """(median, 95 percent network-bootstrap interval of the median); NaN entries (not scoreable) are left out of each median."""
    import warnings
    v = np.asarray(v, float)
    if not np.isfinite(v).any():
        return None, None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = np.nanmedian(v[_b16_draw(len(v))], axis=1)
    m = m[np.isfinite(m)]
    return float(np.nanmedian(v)), (None if m.size < 0.5 * B16_NBOOT else [float(x) for x in np.percentile(m, [2.5, 97.5])])
