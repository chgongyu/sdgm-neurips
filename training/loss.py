import torch
import math
from models.score_model import SDGM
from sde_lib.sde import marginal_prob_std, diffusion_coeff

def sdgm_loss_fn(model: SDGM,
            x: torch.Tensor,
            cov: torch.Tensor,
            eps: float = 1e-5,
            T: float = 2.0,
            objective: str = "weighted"):
    """
    Denoising score‐matching loss (three variants):
      - "sm":   vanilla uniform‐SM
      - "weighted": likelihood‐weighting
      - "is":  importance‐sampling
    """
    B, D = x.shape
    device = x.device

    if objective == "sm":
        t = (1 + eps) + (T - (1 + eps)) * torch.rand(B, device=device)
        sample_weight = torch.ones(B, device=device)
    elif objective == "weighted":
        t = (1 + eps) + (T - (1 + eps)) * torch.rand(B, device=device)
        alpha = diffusion_coeff(t)
        sample_weight = alpha.pow(2)
    elif objective == "is":
        e2_t0 = math.exp(2 * (1 + eps))
        e2_T  = math.exp(2 * T)
        u = torch.rand(B, device=device)
        t = 0.5 * torch.log(e2_t0 + u * (e2_T - e2_t0))
        sample_weight = torch.ones(B, device=device)
    else:
        raise ValueError(f"Unknown objective {objective!r}")

    if cov is None:
        var0 = model.sigma ** 2
        base = torch.full((B, D), var0, device=device)
    else:
        c = cov.to(device)
        if c.dim() == 0:
            base = c * torch.ones((B, D), device=device)
        elif c.dim() == 1 and c.shape[0] == D:
            base = c.unsqueeze(0).expand(B, D)
        elif c.dim() == 2 and c.shape == (B, D):
            base = c
        else:
            raise ValueError(f"Invalid cov shape {c.shape}")

    sigma_t = marginal_prob_std(t)
    sigma_1 = marginal_prob_std(torch.ones_like(t))
    factor = torch.sqrt(torch.clamp(sigma_t**2 - sigma_1**2, min=0.0))
    factor = torch.clamp(factor, min=1e-7)
    std = factor.unsqueeze(1) * torch.sqrt(base)

    z_noise = torch.randn_like(x)
    x_t = x + z_noise * std
    score = model(x_t, t, cov=cov)

    residual   = score + z_noise / std
    weighted_sq = (base * residual**2).sum(dim=1)

    loss = (sample_weight * weighted_sq).mean()
    return loss


def npmle_loss_fn(model: SDGM,
                  x: torch.Tensor,
                  cov: torch.Tensor,
                  **kwargs
                  ):
    return -torch.mean(model.log_likelihood(x, cov))