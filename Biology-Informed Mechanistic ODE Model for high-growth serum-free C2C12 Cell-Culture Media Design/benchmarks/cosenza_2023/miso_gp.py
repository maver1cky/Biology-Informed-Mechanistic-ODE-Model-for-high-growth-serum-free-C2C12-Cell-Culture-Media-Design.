# -*- coding: utf-8 -*-
"""Cosenza's multi-information-source GP, rebuilt for current BoTorch/GPyTorch.

This is a *re-implementation*, not the unmodified official code.  The released
``MOBO_Solver.py`` / ``torchtoolbox.py`` cannot run on any current BoTorch
(``botorch.sampling.samplers``, ``FixedNoiseGP``, ``fit_gpytorch_model`` and
``fit_gpytorch_scipy`` no longer exist), so every element was transcribed and is
checked numerically against the original formulas in ``tests/``.

What is kept exactly (with the source line in the original)
-----------------------------------------------------------
* kernel  ``torchtoolbox.MultiIS_ARD_Kernel`` (lines 117-149), paper Eq. (4)::

      K(x_m, x'_m') = s0^2 exp(-|x/l0 - x'/l0|^2 / 2)
                      + sum_{j=1..3} 1[m = m' = j] s_j^2 exp(-|x/l_j - x'/l_j|^2 / 2)

  with 4 x 26 ARD length-scales ``l`` and 4 scales ``s`` used *raw* (the
  registered Interval constraints are never applied in ``forward``; BoTorch 0.4
  also derived no optimiser bounds from enforced constraints, so the original fit
  was unbounded).
* priors  ``l ~ N(1, 0.5^2 I)``, ``s ~ N(1, 0.5^2 I)`` (lines 124-127)
* likelihood  heteroscedastic fixed noise = per-row replicate variance floored at
  0.02, plus one learned homoscedastic term with a Gamma(1.1, 0.05) prior
  (``MOBO_Solver.py`` lines 85-93)
* mean  constant (BoTorch FixedNoiseGP default); **no** outcome transform - the
  targets are standardised by hand exactly as ``MOBO_Solver.py`` lines 34-44 do
* fitting  MAP by L-BFGS-B from random restarts ``l, s, noise ~ U(0, 2)``
  (``torchtoolbox.fit_gpytorch_multistart``)

One deliberate deviation, reported in docs/04
---------------------------------------------
``fit_gpytorch_multistart`` keeps ``argmax`` of ``info_dict["fopt"]``.  In BoTorch
0.4 ``fopt`` is the *minimised loss* ``-mll`` (botorch/optim/utils.py,
``loss = -mll(*args).sum()``), so the original selects the **worst** restart.
The default here (``select='best'``) keeps the lowest loss, i.e. what the paper
describes ("learned ... by maximizing the log-likelihood").  ``select='worst'``
reproduces the original behaviour for the sensitivity analysis.
"""
from __future__ import annotations

import warnings

import numpy as np
import torch
import gpytorch
from gpytorch.constraints import Positive
from gpytorch.likelihoods import FixedNoiseGaussianLikelihood
from gpytorch.means import ConstantMean
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.priors import GammaPrior, MultivariateNormalPrior
from botorch.models import SingleTaskGP
from botorch.optim.fit import fit_gpytorch_mll_scipy

NUM_IS = 4
NUM_DIM = 26
MIN_VAR = 0.02                 # MOBO_Solver.py line 42
DTYPE = torch.float64


class MultiISARDKernel(gpytorch.kernels.Kernel):
    """torchtoolbox.MultiIS_ARD_Kernel with the same parameter names and maths."""

    def __init__(self, num_IS: int = NUM_IS, num_dim: int = NUM_DIM):
        super().__init__()
        self.num_IS, self.num_dim = num_IS, num_dim
        self.register_parameter("l", torch.nn.Parameter(torch.ones(num_IS * num_dim, dtype=DTYPE)))
        self.register_parameter("s", torch.nn.Parameter(torch.ones(num_IS, dtype=DTYPE)))
        self.register_prior("l_prior", MultivariateNormalPrior(
            torch.ones(num_IS * num_dim, dtype=DTYPE),
            torch.eye(num_IS * num_dim, dtype=DTYPE) / 2 ** 2), "l")
        self.register_prior("s_prior", MultivariateNormalPrior(
            torch.ones(num_IS, dtype=DTYPE), torch.eye(num_IS, dtype=DTYPE) / 2 ** 2), "s")

    def forward(self, x1, x2, diag=False, last_dim_is_batch=False, **params):
        d = self.num_dim
        is1 = x1[..., -1].round().long().unsqueeze(-1)          # (..., n1, 1)
        is2 = x2[..., -1].round().long().unsqueeze(-2)          # (..., 1, n2)
        l0 = self.l[0:d]
        dist = torch.cdist(x1[..., :-1] / l0, x2[..., :-1] / l0).pow(2)
        K = self.s[0].pow(2) * torch.exp(-dist / 2)
        for j in range(1, self.num_IS):
            mask = (is1 == j) & (is2 == j)
            lj = self.l[j * d:(j + 1) * d]
            dj = torch.cdist(x1[..., :-1] / lj, x2[..., :-1] / lj).pow(2)
            K = K + torch.where(mask, self.s[j].pow(2) * torch.exp(-dj / 2),
                                torch.zeros_like(dj))
        if diag:
            return torch.diagonal(K, dim1=-2, dim2=-1)
        return K


def cosenza_standardise(Y_rep: np.ndarray):
    """MOBO_Solver.py lines 34-44 and 54, row by row.

    Returns per-row mean and variance on the common standardised scale, and the
    (mean, std) used, which the feasibility constraint needs to translate the
    unstandardised growth threshold.
    """
    flat = Y_rep[np.isfinite(Y_rep)]
    mu, sd = float(flat.mean()), float(flat.std(ddof=1))   # pandas .stack().std()
    Z = (Y_rep - mu) / sd
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        y = np.nanmean(Z, axis=1)
        v = np.nanvar(Z, axis=1, ddof=1)
    v = np.where(np.isfinite(v), v, MIN_VAR)
    return y, np.maximum(v, MIN_VAR), mu, sd


def build_model(X: np.ndarray, y: np.ndarray, yvar: np.ndarray) -> SingleTaskGP:
    Xt = torch.as_tensor(X, dtype=DTYPE)
    yt = torch.as_tensor(y, dtype=DTYPE).reshape(-1, 1)
    vt = torch.as_tensor(yvar, dtype=DTYPE).reshape(-1)
    lik = FixedNoiseGaussianLikelihood(
        noise=vt, learn_additional_noise=True,
        noise_prior=GammaPrior(torch.tensor(1.1, dtype=DTYPE), torch.tensor(0.05, dtype=DTYPE)),
        noise_constraint=Positive())
    model = SingleTaskGP(Xt, yt, likelihood=lik, covar_module=MultiISARDKernel(),
                         mean_module=ConstantMean(), outcome_transform=None)
    return model.to(DTYPE)


def _restart_init(model: SingleTaskGP, gen: torch.Generator) -> None:
    with torch.no_grad():
        k = model.covar_module
        k.l.copy_(torch.rand(k.l.shape, generator=gen, dtype=DTYPE) * 2)
        k.s.copy_(torch.rand(k.s.shape, generator=gen, dtype=DTYPE) * 2)
        model.mean_module.constant.zero_()
    model.likelihood.second_noise_covar.noise = (
        torch.rand(1, generator=gen, dtype=DTYPE) * 2).clamp_min(1e-4)


def neg_mll(model: SingleTaskGP) -> float:
    """The loss BoTorch minimises: -(log-likelihood + log-priors) / n."""
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    model.train()
    with torch.no_grad(), gpytorch.settings.cholesky_jitter(1e-6):
        out = model(*model.train_inputs)
        val = -mll(out, model.train_targets).sum().item()
    model.eval()
    return val


def fit_multistart(model: SingleTaskGP, n_restarts: int = 20, seed: int = 0,
                   select: str = "best", maxiter: int = 500) -> dict:
    """MAP fit from ``n_restarts`` random starts; returns a diagnostic record."""
    if select not in ("best", "worst"):
        raise ValueError(select)
    gen = torch.Generator().manual_seed(int(seed))
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    states, losses = [], []
    for _ in range(n_restarts):
        _restart_init(model, gen)
        mll.train()
        try:
            with warnings.catch_warnings(), gpytorch.settings.cholesky_jitter(1e-6):
                warnings.simplefilter("ignore")
                res = fit_gpytorch_mll_scipy(mll, options={"maxiter": maxiter})
            loss = float(res.fval)
        except Exception:                                   # noqa: BLE001
            loss = float("nan")
        if not np.isfinite(loss):
            continue
        states.append({k: v.detach().clone() for k, v in model.state_dict().items()})
        losses.append(loss)
    if not states:
        raise RuntimeError("every GP restart failed")
    losses = np.asarray(losses)
    pick = int(np.argmin(losses)) if select == "best" else int(np.argmax(losses))
    model.load_state_dict(states[pick])
    model.eval()
    return {"n_ok": len(losses), "losses": losses.tolist(), "picked": pick,
            "picked_loss": float(losses[pick]), "select": select}


def predict_is0(model: SingleTaskGP, x26: np.ndarray):
    """Posterior mean / variance of the latent high-fidelity (IS 0) function."""
    x = np.hstack([np.atleast_2d(x26), np.zeros((len(np.atleast_2d(x26)), 1))])
    with torch.no_grad():
        post = model.posterior(torch.as_tensor(x, dtype=DTYPE))
        return (post.mean.squeeze(-1).numpy(), post.variance.squeeze(-1).numpy())
