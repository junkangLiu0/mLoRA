"""Transport stored class moments using paired current-task features only."""

import torch


@torch.no_grad()
def transport_moments(means, covariances, old_features, new_features,
                      mode='mean', ridge=10.0, strength=1.0):
    if mode not in ('mean', 'affine'):
        raise ValueError(f'Unknown CA statistics transport: {mode}')
    if old_features.shape != new_features.shape or old_features.ndim != 2:
        raise ValueError('Transport needs paired [samples, features] tensors')
    if ridge <= 0 or not 0 <= strength <= 1:
        raise ValueError('ridge must be positive and strength must be in [0, 1]')
    x = old_features.double()
    y = new_features.double()
    x_mean, y_mean = x.mean(0), y.mean(0)
    delta = y_mean - x_mean
    identity = torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
    transform = identity
    if mode == 'affine':
        centered = x - x_mean
        residual = (y - x) - delta
        gram = centered.T @ centered
        penalty = (gram.trace() / gram.shape[0]).clamp_min(1e-8) * ridge
        transform = identity + strength * torch.linalg.solve(
            gram + penalty * identity, centered.T @ residual)
    shifted_means = (means.double() - x_mean) @ transform + x_mean + strength * delta
    shifted_covs = covariances.double()
    if mode == 'affine':
        shifted_covs = transform.T @ shifted_covs @ transform
        shifted_covs = (shifted_covs + shifted_covs.transpose(-1, -2)) * 0.5
        shifted_covs += identity * 1e-6
    fitted = (x - x_mean) @ transform + x_mean + strength * delta
    info = dict(pair_rmse_before=(x-y).square().mean().sqrt().item(),
                pair_rmse_after=(fitted-y).square().mean().sqrt().item(),
                mean_shift_norm=delta.norm().item(), mode=mode,
                ridge=float(ridge), strength=float(strength))
    return shifted_means.to(means), shifted_covs.to(covariances), info
