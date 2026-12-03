"""GEAR core on recorded MoE traces. NumPy reference, not a model runtime.

Inputs: experts [tokens, experts, hidden], selected [tokens, experts] bool,
weights [tokens, experts]. Outputs must be unweighted expert outputs. Experts
not selected may contain arbitrary values and are never used.
"""
import numpy as np


def calibrate(experts, selected, mask, *, min_pairs=16, eps=1e-12):
    experts = np.asarray(experts, dtype=np.float64)
    selected = np.asarray(selected, dtype=bool)
    mask = np.asarray(mask, dtype=bool)  # True means retained
    if experts.ndim != 3 or selected.shape != experts.shape[:2] or mask.shape != (experts.shape[1],):
        raise ValueError('incompatible shapes')
    if not mask.any() or mask.all():
        raise ValueError('mask must retain and remove at least one expert')
    _, n, d = experts.shape
    mean = np.zeros((n, d)); scale = np.zeros((n, n)); error = np.full((n, n), np.inf)
    counts = selected.sum(0)
    for i in np.flatnonzero(~mask):
        if counts[i]:
            mean[i] = experts[selected[:, i], i].mean(0)
        for j in np.flatnonzero(mask):
            both = selected[:, i] & selected[:, j]
            if both.sum() < min_pairs: continue
            a = experts[both, i]
            b = experts[both, j]
            w = np.linalg.norm(a, axis=1)[:, None]
            scale[i, j] = np.clip(np.sum(w*a*b)/(np.sum(w*b*b)+1e-3), -4, 4)
            error[i, j] = np.sum(w*(a-scale[i, j]*b)**2)/(np.sum(w*a*a)+eps)
    return dict(mean=mean, scale=scale, error=error, counts=counts, mask=mask)


def predict(experts, selected, weights, stats, threshold):
    experts=np.asarray(experts); selected=np.asarray(selected, bool); weights=np.asarray(weights)
    n_tokens,n_exp,hidden=experts.shape
    if selected.shape != (n_tokens,n_exp) or weights.shape != selected.shape: raise ValueError('incompatible shapes')
    mask=stats['mask']; out=np.zeros((n_tokens,hidden), dtype=np.float64)
    missing=np.zeros(n_tokens, dtype=np.float64)
    for t in range(n_tokens):
        retained=np.flatnonzero(selected[t] & mask)
        for i in np.flatnonzero(selected[t]):
            if mask[i]: out[t] += weights[t,i]*experts[t,i]; continue
            missing[t] += weights[t,i]
            candidates=retained[stats['error'][i,retained] < threshold]
            if len(candidates):
                j=candidates[np.argmin(stats['error'][i,candidates])]
                estimate=stats['scale'][i,j]*experts[t,j]
            else: estimate=stats['mean'][i]
            out[t] += weights[t,i]*estimate
    return out,missing

def residual(x, missing_mass, A, B):
    """Equation (10): m(x) * B A x; no training is performed here."""
    x=np.asarray(x); missing_mass=np.asarray(missing_mass)
    return ((x @ np.asarray(A).T) @ np.asarray(B).T) * missing_mass[:, None]
