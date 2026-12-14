# Non-LLM generators: B0 independent marginals, B1 Gaussian copula, B2 graded response model.
import numpy as np
from scipy import optimize, special, stats

from .fidelity import polychoric_matrix


class IndependentMarginals:
    def __init__(self, x, levels=4):
        x = np.asarray(x, dtype=int)
        self.p = np.array([np.bincount(x[:, j], minlength=levels) / len(x) for j in range(x.shape[1])])

    def sample(self, n, seed=0):
        rng = np.random.default_rng(seed)
        return np.column_stack([rng.choice(len(p), size=n, p=p) for p in self.p])


def _nearest_correlation(r, eps=1e-6):
    w, v = np.linalg.eigh((r + r.T) / 2)
    r = v @ np.diag(np.clip(w, eps, None)) @ v.T
    d = np.sqrt(np.diag(r))
    return r / np.outer(d, d)


class GaussianCopula:
    # Latent normal (polychoric r) cut at each item's marginal thresholds.
    def __init__(self, x, levels=4):
        x = np.asarray(x, dtype=int)
        self.r = _nearest_correlation(polychoric_matrix(x))
        cum = np.array([np.cumsum(np.bincount(x[:, j], minlength=levels) / len(x))[:-1]
                        for j in range(x.shape[1])])
        self.tau = stats.norm.ppf(np.clip(cum, 1e-6, 1 - 1e-6))

    def sample(self, n, seed=0):
        rng = np.random.default_rng(seed)
        z = rng.multivariate_normal(np.zeros(len(self.r)), self.r, size=n)
        return (z[:, :, None] > self.tau[None, :, :]).sum(axis=2)


class GradedResponseModel:
    # Samejima GRM, marginal ML with Gauss-Hermite quadrature.
    def __init__(self, x, levels=4, n_quad=41):
        self.x = np.asarray(x, dtype=int)
        self.levels, self.k = levels, self.x.shape[1]
        nodes, weights = np.polynomial.hermite_e.hermegauss(n_quad)
        self.nodes, self.logw = nodes, np.log(weights / weights.sum())
        self.a, self.b = self._fit()
        del self.x

    def _unpack(self, params):
        k, m = self.k, self.levels - 1
        a = np.exp(params[:k])
        first = params[k:2 * k]
        steps = np.exp(params[2 * k:].reshape(k, m - 1))
        b = np.column_stack([first, first[:, None] + np.cumsum(steps, axis=1)])
        return a, b

    def _category_probs(self, a, b, theta):
        # (items, quadrature points, categories)
        cum = special.expit(a[:, None, None] * (theta[None, :, None] - b[:, None, :]))
        ones = np.ones(cum.shape[:2] + (1,))
        zeros = np.zeros(cum.shape[:2] + (1,))
        return np.clip(np.concatenate([ones, cum], axis=2) - np.concatenate([cum, zeros], axis=2), 1e-12, 1)

    def _negloglik(self, params):
        a, b = self._unpack(params)
        logp = np.log(self._category_probs(a, b, self.nodes))  # (k, Q, levels)
        ll = sum(logp[j][:, self.x[:, j]].T for j in range(self.k))  # (n, Q)
        return -special.logsumexp(ll + self.logw, axis=1).sum()

    def _fit(self):
        k, m = self.k, self.levels - 1
        cum = np.array([[(self.x[:, j] >= c).mean() for c in range(1, self.levels)] for j in range(k)])
        b0 = -stats.norm.ppf(np.clip(cum, 0.01, 0.99)) * 1.7
        b0 = np.maximum.accumulate(b0 + np.arange(m) * 1e-3, axis=1)
        start = np.concatenate([np.zeros(k), b0[:, 0], np.log(np.clip(np.diff(b0, axis=1), 0.05, None)).ravel()])
        res = optimize.minimize(self._negloglik, start, method="L-BFGS-B")
        self.converged, self.loglik = res.success, -res.fun
        return self._unpack(res.x)

    def sample(self, n, seed=0):
        rng = np.random.default_rng(seed)
        theta = rng.standard_normal(n)
        p = self._category_probs(self.a, self.b, theta)  # (k, n, levels)
        u = rng.random((self.k, n, 1))
        return (u > np.cumsum(p, axis=2)[:, :, :-1]).sum(axis=2).T


class PartialSumChain:
    # B4: items drawn in order from P(item j | sum of items before j), the same tables arm A7 retrieves.
    def __init__(self, x, levels=4, min_n=None, shrink=0.0):
        from . import sequential
        self.seq, self.k = sequential, np.asarray(x).shape[1]
        self.tables = sequential.conditional_tables(x, sequential.MIN_N if min_n is None else min_n, shrink)

    def sample(self, n, seed=0):
        rng = np.random.default_rng(seed)
        out = np.zeros((n, self.k), dtype=int)
        for i in range(n):
            for j in range(self.k):
                _, (p, _) = self.seq.lookup(self.tables, j, out[i, :j].sum())
                out[i, j] = rng.choice(len(p), p=p)
        return out


BASELINES = {"B0": ("independent marginals", IndependentMarginals),
             "B1": ("Gaussian copula", GaussianCopula),
             "B2": ("graded response model", GradedResponseModel),
             "B4": ("partial-sum chain (A7 tables, no LLM)", PartialSumChain)}
