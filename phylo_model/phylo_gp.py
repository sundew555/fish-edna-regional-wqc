"""Phylogenetic multi-task Gaussian-process model for interspecies toxicity inference (shared module).

log10 LC50 of species s for chemical c:
  y = mu0 + a_c + g(s) + h_MOA(c)(s) + v_c(s) + e
  a_c   ~ N(0, s_c^2)                       chemical intercept
  g     ~ GP(0, s_g^2 K_g) + iid N(0, s_gi^2)  general species sensitivity, phylogenetically structured
  h_m   ~ GP(0, s_m^2 K_g), independent per mode-of-action class m (absent when MOA unknown)
  v_c   ~ GP(0, s_v^2 K_v), independent per chemical (chemical-specific phylogenetic signal)
  e     ~ N(0, s_e^2 + tau^2 / n_studies)       cell noise (between-study scatter shrinks with n studies)
  K(s,s') = exp(-d(s,s') / l), d = patristic distance (tree or DNA) or taxonomic rank distance.
Hyperparameters by maximum marginal likelihood (torch, float64)."""
import numpy as np, torch
torch.set_default_dtype(torch.float64)
NAMES = ["mu0", "log_sc", "log_sg", "log_sgi", "log_sm", "log_sv", "log_se", "log_tau", "log_lg", "log_lv"]


class PhyloGP:
    def __init__(self, D, labels, use_phylo=True):
        self.D = torch.tensor(np.asarray(D, float)); self.lab = {l: i for i, l in enumerate(labels)}
        self.med = float(np.median(D[np.triu_indices_from(D, 1)])) if use_phylo else 1.0
        self.use_phylo = use_phylo
        self.p = None

    def _K(self, ia, ib, log_l):
        if not self.use_phylo:
            return (ia[:, None] == ib[None, :]).double()
        return torch.exp(-self.D[ia][:, ib] / (torch.exp(log_l) * self.med))

    def _cov(self, p, A, B, same=False):
        """covariance between latent f at points A and observations/latent at B. A, B dicts with s, c, m (tensors)."""
        sA, sB = A["s"], B["s"]
        Kg = self._K(sA, sB, p["log_lg"]); Kv = self._K(sA, sB, p["log_lv"])
        cc = (A["c"][:, None] == B["c"][None, :]).double()
        mm = ((A["m"][:, None] == B["m"][None, :]) & (A["m"][:, None] >= 0)).double()
        ss = (sA[:, None] == sB[None, :]).double()
        e = lambda k: torch.exp(2 * p[k])
        C = e("log_sc") * cc + e("log_sg") * Kg + e("log_sgi") * ss + e("log_sm") * Kg * mm + e("log_sv") * Kv * cc
        return C

    def _pts(self, s, c, m):
        return dict(s=torch.as_tensor(np.asarray([self.lab[x] for x in s])), c=torch.as_tensor(np.asarray(c)),
                    m=torch.as_tensor(np.asarray(m)))

    def set_data(self, s, c, m, y, nref):
        self.X = self._pts(s, c, m); self.y = torch.as_tensor(np.asarray(y, float)); self.nref = torch.as_tensor(np.asarray(nref, float))

    def _Sigma(self, p):
        S = self._cov(p, self.X, self.X)
        noise = torch.exp(2 * p["log_se"]) + torch.exp(2 * p["log_tau"]) / self.nref
        return S + torch.diag(noise)

    def nll(self, p):
        S = self._Sigma(p); L = torch.linalg.cholesky(S)
        r = (self.y - p["mu0"])[:, None]
        a = torch.cholesky_solve(r, L)
        return 0.5 * (r * a).sum() + torch.log(torch.diagonal(L)).sum()

    def fit(self, init=None, iters=150, fixed=(), verbose=False):
        init = init or dict(mu0=float(self.y.mean()), log_sc=np.log(1.0), log_sg=np.log(0.3), log_sgi=np.log(0.2),
                            log_sm=np.log(0.2), log_sv=np.log(0.3), log_se=np.log(0.2), log_tau=np.log(0.3),
                            log_lg=np.log(1.0), log_lv=np.log(1.0))
        p = {k: torch.tensor(float(init[k]), requires_grad=k not in fixed) for k in NAMES}
        opt = torch.optim.LBFGS([v for k, v in p.items() if k not in fixed], lr=0.5, max_iter=iters,
                                line_search_fn="strong_wolfe", tolerance_grad=1e-6, tolerance_change=1e-9)
        def closure():
            opt.zero_grad(); l = self.nll(p); l.backward(); return l
        opt.step(closure)
        self.p = {k: v.detach() for k, v in p.items()}
        self._prep()
        if verbose: print({k: round(float(v), 3) for k, v in self.p.items()}, "nll", float(self.nll(self.p)))
        return self

    def _prep(self):
        S = self._Sigma(self.p); self.L = torch.linalg.cholesky(S)
        self.alpha = torch.cholesky_solve((self.y - self.p["mu0"])[:, None], self.L)[:, 0]
        self.Sinv = None

    def hyper(self):
        out = {k: float(v) for k, v in self.p.items()}
        sd = {k.replace("log_", "sd_"): float(np.exp(v)) for k, v in out.items() if k.startswith("log_s") or k == "log_tau"}
        sd.update(lg=float(np.exp(out["log_lg"]) * self.med), lv=float(np.exp(out["log_lv"]) * self.med), mu0=out["mu0"], nll=float(self.nll(self.p)))
        return sd

    def predict(self, s, c, m, full_cov=False):
        """posterior of the latent cell value f (no observation noise)."""
        P = self._pts(s, c, m)
        Ks = self._cov(self.p, P, self.X)
        mean = self.p["mu0"] + Ks @ self.alpha
        V = torch.cholesky_solve(Ks.T, self.L)
        prior = self._cov(self.p, P, P)
        cov = prior - Ks @ V
        return (mean.numpy(), cov.numpy()) if full_cov else (mean.numpy(), np.sqrt(np.clip(np.diag(cov.numpy()), 1e-12, None)))

    def noise_var(self, nref):
        return float(torch.exp(2 * self.p["log_se"])) + float(torch.exp(2 * self.p["log_tau"])) / np.asarray(nref, float)

    def block_loo(self, groups):
        """exact Gaussian-process prediction of the observations in each held-out index set (hyperparameters fixed).
        returns mean and sd of the predicted observation y (incl. noise) per training row."""
        if self.Sinv is None:
            self.Sinv = torch.cholesky_inverse(self.L)
        mu = np.full(len(self.y), np.nan); sd = np.full(len(self.y), np.nan)
        a = self.alpha; y = self.y - self.p["mu0"]
        for I in groups:
            I = torch.as_tensor(np.asarray(I))
            B = self.Sinv[I][:, I]
            Binv = torch.linalg.inv(B)
            mu[I.numpy()] = (y[I] - Binv @ a[I] + self.p["mu0"]).numpy()
            sd[I.numpy()] = np.sqrt(np.diag(Binv.numpy()))
        return mu, sd
