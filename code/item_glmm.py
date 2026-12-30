"""Random-intercept logistic regression for item-level counts, by Gauss-Hermite quadrature, with profile-likelihood intervals.
The variance between raters was estimated as zero, so the item is the only random effect. Used in the notebook as an independent check of lme4."""
import numpy as np
from scipy.optimize import minimize, brentq
from scipy.stats import chi2
_x, _w = np.polynomial.hermite_e.hermegauss(40); _lw = np.log(_w / _w.sum())
def fit(k, n, X=None, level=.95):
    """k successes of n per item; X = item covariates (centring is up to the caller). Returns estimates, intervals and LR p-values (logit scale)."""
    k, n = np.asarray(k, float), np.asarray(n, float); Z = np.ones((len(k), 1)) if X is None else np.column_stack([np.ones(len(k)), X]); p = Z.shape[1]
    def nll(b, s):
        e = (Z @ b)[:, None] + np.exp(s) * _x; v = k[:, None] * e - n[:, None] * np.logaddexp(0, e) + _lw; m = v.max(1)
        return -(m + np.log(np.exp(v - m[:, None]).sum(1))).sum()
    o = minimize(lambda t: nll(t[:p], t[p]), np.zeros(p + 1), method="BFGS"); b = o.x[:p]; cut = chi2.ppf(level, 1) / 2; ci, pv = [], []
    for j in range(p):
        free = [i for i in range(p + 1) if i != j]
        def prof(z):
            def g(u): t = np.empty(p + 1); t[j] = z; t[free] = u; return nll(t[:p], t[p])
            return minimize(g, o.x[free], method="BFGS").fun
        h = lambda z: prof(z) - o.fun - cut; st = .25
        while h(b[j] - st) < 0 or h(b[j] + st) < 0: st *= 1.6
        ci.append((brentq(h, b[j] - st, b[j], xtol=1e-4), brentq(h, b[j], b[j] + st, xtol=1e-4))); pv.append(chi2.sf(max(0, 2 * (prof(0) - o.fun)), 1))
    return dict(b=b, ci=np.array(ci), p=np.array(pv), sd_item=float(np.exp(o.x[p])))
def share(k, n):
    r = fit(k, n); L = lambda z: 1 / (1 + np.exp(-z)); return dict(p=L(r["b"][0]), lo=L(r["ci"][0, 0]), hi=L(r["ci"][0, 1]), p_value=r["p"][0], sd_item=r["sd_item"], items=len(k), ratings=int(np.sum(n)))
