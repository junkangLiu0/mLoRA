"""Covariance-based input bases for mLoRA's frozen A factors.

These functions only choose the input subspace. They do not create another
expert or change the trainability and merge policy of the attention layer.
"""

import math

import torch


def _generalized_p_basis(
    M_prev: torch.Tensor, M_cur: torch.Tensor, rank: int, ridge: float
) -> torch.Tensor:
    """Construct a single mLoRA input basis with generalized-P geometry.

    The basis solves the whitened generalized covariance problem

        (M_prev + lambda I)^(-1/2) M_cur
        (M_prev + lambda I)^(-1/2) v = mu v,

    then maps the directions back to the original feature coordinates and
    orthonormalizes them.  This keeps mLoRA's single trainable B branch;
    generalized P changes only the fixed A initialization.
    """
    prev = M_prev.detach().float()
    cur = M_cur.detach().float()
    if prev.ndim != 2 or prev.shape != cur.shape or prev.shape[0] != prev.shape[1]:
        raise ValueError("mLoRA generalized-P initialization expects square covariance matrices")
    d = prev.shape[0]
    if not 1 <= int(rank) <= d:
        raise ValueError(f"rank={rank} must satisfy 1 <= rank <= {d}")
    # Match the other structured-subspace code: ridge is relative to dimension.
    lam = float(ridge) / float(d)
    if not math.isfinite(lam) or lam <= 0:
        raise ValueError("mlora_init_ridge must be finite and positive")
    eye = torch.eye(d, device=prev.device, dtype=prev.dtype)
    prev = (prev + prev.T) * 0.5
    cur = (cur + cur.T) * 0.5
    evals, evecs = torch.linalg.eigh(prev + lam * eye)
    invroot = (evecs * evals.clamp_min(1e-12).rsqrt()) @ evecs.T
    score = invroot @ cur @ invroot
    score = (score + score.T) * 0.5
    _, vecs = torch.linalg.eigh(score)
    mapped = invroot @ vecs[:, -int(rank) :]
    basis, _ = torch.linalg.qr(mapped, mode='reduced')
    return basis.T.contiguous()


def _nonwhite_p_basis(
    M_prev: torch.Tensor, M_cur: torch.Tensor, rank: int, mode: str, ridge: float
) -> torch.Tensor:
    """Non-whitening covariance/factor initializers for single-branch mLoRA.

    These variants deliberately rank directions in the original feature
    coordinates.  They never apply the historical inverse square root used by
    generalized P, so they provide a clean initialization ablation family.
    """
    old = M_prev.detach().float()
    cur = M_cur.detach().float()
    if old.ndim != 2 or old.shape != cur.shape or old.shape[0] != old.shape[1]:
        raise ValueError("mLoRA P initialization expects square covariance matrices")
    d = old.shape[0]
    if not 1 <= int(rank) <= d:
        raise ValueError(f"rank={rank} must satisfy 1 <= rank <= {d}")
    old = (old + old.T) * 0.5
    cur = (cur + cur.T) * 0.5
    old = old / old.trace().clamp_min(1e-12)
    cur = cur / cur.trace().clamp_min(1e-12)
    mode = str(mode).lower()
    # The suffixes encode the intended tradeoff; all scores remain unwhitened.
    if mode == 'aligned_split':
        score = 0.75 * old + 0.25 * cur
    elif mode == 'share':
        score = 0.50 * old + 0.50 * cur
    elif mode == 'share_dual':
        score = 0.35 * old + 0.65 * cur
    elif mode == 'intersection':
        score = (old @ cur + cur @ old) * 0.5
    elif mode == 'equal_energy':
        score = old + cur
    elif mode == 'spectral_soft':
        score = old.matrix_power(1) + cur.matrix_power(1)
    elif mode == 'orthogonal_p':
        _, u = torch.linalg.eigh(old)
        q = u[:, -min(int(rank), d) :]
        score = (
            (torch.eye(d, device=old.device) - q @ q.T)
            @ cur
            @ (torch.eye(d, device=old.device) - q @ q.T)
        )
    elif mode == 'share_small':
        score = 0.80 * old + 0.20 * cur
    elif mode == 'share_adaptive':
        a = float(cur.trace() / (old.trace() + cur.trace()).clamp_min(1e-12))
        score = (1 - a) * old + a * cur
    elif mode == 'share_split':
        score = 0.60 * old + 0.40 * cur
    elif mode == 'dual_split':
        score = 0.40 * old + 0.60 * cur
    elif mode == 'output_drift':
        score = cur - 0.25 * old
    elif mode == 'drift_joint':
        score = cur - 0.50 * old + 0.25 * (old @ cur + cur @ old)
    elif mode == 'aligned_adaptive':
        score = 0.70 * old + 0.30 * cur
    elif mode == 'share_dual_protect':
        score = 0.65 * old + 0.35 * cur
    elif mode == 'equal_energy_adaptive':
        score = 0.55 * old + 0.45 * cur
    elif mode == 'orthogonal_dynamic':
        _, u = torch.linalg.eigh(old)
        k = max(1, min(d, int(rank * 0.5)))
        q = u[:, -k:]
        eye = torch.eye(d, device=old.device)
        r = eye - q @ q.T
        score = r @ cur @ r
    elif mode == 'spectral_tradeoff':
        score = 0.25 * old + 0.75 * cur + 0.10 * (old @ cur + cur @ old)
    elif mode == 'drift_adaptive':
        score = cur - 0.35 * old
    elif mode == 'intersection_dynamic':
        score = 0.5 * (old @ cur + cur @ old) + 0.5 * cur
    else:
        raise ValueError(f"Unknown mlora_p_init mode: {mode}")
    score = (score + score.T) * 0.5
    # A small isotropic term makes degenerate task-0/low-rank moments stable,
    # without changing the method into whitening.
    score = score + (float(ridge) / float(d)) * torch.eye(d, device=score.device)
    _, vecs = torch.linalg.eigh(score)
    basis, _ = torch.linalg.qr(vecs[:, -int(rank) :], mode='reduced')
    return basis.T.contiguous()


def _legacy_whitened_basis(M_prev, M_cur, rank, task, basis_mode='whitened'):
    """Return [rank, dim] directions using the original mLoRA whitening.

    Keep the original Cholesky jitter, explicit inverse, randomized SVD and
    coordinate convention so existing experiment seeds remain reproducible.
    """
    if task == 0:
        directions, _, _ = torch.svd_lowrank(M_cur + M_prev, q=rank + 10)
        return directions[:, :rank].T

    matrix = M_prev.to(dtype=torch.float32)
    eye = torch.eye(matrix.size(0), device=matrix.device, dtype=matrix.dtype)
    jitter = 1e-12
    for _ in range(100):
        try:
            lower = torch.linalg.cholesky(matrix + jitter * eye)
            break
        except RuntimeError:
            jitter *= 10
    else:
        raise RuntimeError('Matrix not SPD even after regularization')
    inverse = torch.linalg.inv(lower)
    whitened = inverse @ M_cur.to(torch.float32) @ inverse.T
    _, _, directions = torch.svd_lowrank(whitened, q=min(M_cur.shape[0], rank + 10))
    directions = directions[:, :rank]
    if basis_mode == 'mapped':
        directions = torch.linalg.solve_triangular(lower.T, directions, upper=True)
        directions, _ = torch.linalg.qr(directions, mode='reduced')
    elif basis_mode != 'whitened':
        raise ValueError(f'Unknown mlora_basis: {basis_mode}')
    return directions.T
