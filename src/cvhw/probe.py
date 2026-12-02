"""Linear probes on frozen features (E3-E5).

Multinomial logistic regression, full batch, L-BFGS, on L2-normalised features:

    min_W,b  CE(X W^T + b, y) + lam/2 * ||W - W_ref||^2

W_ref = 0 is the ordinary L2-regularised probe. W_ref = s * W_text (the zero-shot classifier, s = logit scale)
is the "text prior" probe of E4b: with lam -> inf it *is* the zero-shot classifier, with lam -> 0 it is the
unregularised probe. The problem is convex, so the result does not depend on initialisation.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

LAMBDAS = [10.0 ** e for e in np.arange(-6, 0.01, 0.5)]   # 1e-6 ... 1, half-decade steps
MIX_BETAS = [round(b, 2) for b in np.linspace(0, 1, 21)]


def fit_logreg(X, y, n_classes, lam, W_ref=None, init=None, max_iter=200):
    D = X.shape[1]
    if init is not None:
        W = init[0].clone().requires_grad_(True)
        b = init[1].clone().requires_grad_(True)
    else:
        W = (W_ref.clone() if W_ref is not None else torch.zeros(n_classes, D, device=X.device)).requires_grad_(True)
        b = torch.zeros(n_classes, device=X.device, requires_grad=True)
    ref = W_ref if W_ref is not None else torch.zeros_like(W)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=max_iter, history_size=20,
                            tolerance_grad=1e-7, tolerance_change=1e-10, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(X @ W.T + b, y) + 0.5 * lam * ((W - ref) ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach(), b.detach()


def accuracy(logits, y) -> float:
    return float((logits.argmax(1) == y).float().mean())


def select_and_fit(Xtr, ytr, Xva, yva, n_classes, W_ref=None, lambdas=LAMBDAS):
    """Fit along the regularisation path (strong -> weak, warm-started) and keep the lam with best val accuracy.
    Ties go to the stronger regularisation."""
    best, path, init = None, [], None
    for lam in sorted(lambdas, reverse=True):
        W, b = fit_logreg(Xtr, ytr, n_classes, lam, W_ref=W_ref, init=init)
        init = (W, b)
        acc = accuracy(Xva @ W.T + b, yva)
        path.append((lam, acc))
        if best is None or acc > best[1] + 1e-9:
            best = (lam, acc, W, b)
    lam, acc, W, b = best
    return {"lam": lam, "val_acc": acc, "W": W, "b": b, "path": path}


def mix_logprobs(logits_a, logits_b, beta):
    """(1-beta) * log p_a + beta * log p_b."""
    return (1 - beta) * F.log_softmax(logits_a, 1) + beta * F.log_softmax(logits_b, 1)


def select_beta(probe_va, zs_va, yva, betas=MIX_BETAS):
    accs = [accuracy(mix_logprobs(probe_va, zs_va, bt), yva) for bt in betas]
    i = int(np.argmax(accs))
    return betas[i], accs[i]
