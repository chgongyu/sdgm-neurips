import torch
import torch.nn as nn
import math
import torch.nn.functional as F
from models.g_models import ContinuousG, DiscreteG


class SDGM(nn.Module):
    """
    Score-based Diffusion with explicit G-model (SDGM).
    Delegates latent sampling to a G-model (ContinuousG or DiscreteG).

    Args:
      G: nn.Module implementing `sample(batch_size)` -> (z: (B, N, D), w: (B, N))
      data_dim: dimensionality of data (D)
      n_samples: number of samples for estimating G during training loop
    """
    def __init__(self, G: nn.Module, data_dim: int, n_samples: int, **kwargs):
        super().__init__()
        self.G = G
        self.data_dim = data_dim
        self.n_samples = n_samples

    def forward(self, x: torch.Tensor, t, n_samples=None, cov=None):
        """
        Compute score s(x,t) = \nabla_x log p_t(x) via MC or discrete mixture.

        Args:
          x: Tensor of shape (B, D)
          t: Tensor of shape (B,) or scalar
          cov: None, scalar, 1D (D,), or 2D (B, D)
        Returns:
          score: Tensor of shape (B, D)
        """
        B, D = x.shape
        device = x.device

        if n_samples is None:
            n_samples = self.n_samples

        if not torch.is_tensor(t):
            t = torch.full((B,), float(t), device=device)
        t = t.view(B)

        cov = cov.to(device)
        if cov.dim() == 0:
            base = cov * torch.ones((B, D), device=device)
        elif cov.dim() == 1 and cov.shape[0] == D:
            base = cov.unsqueeze(0).expand(B, D)
        elif cov.dim() == 2 and cov.shape == (B, D):
            base = cov
        else:
            raise ValueError(f"Invalid cov shape {cov.shape} for batch_size={B}, data_dim={D}")

        coef = ((torch.exp(2 * t) - 1) / (math.exp(2) - 1)).unsqueeze(1)
        sigma_t2 = coef * base
        inv_std = sigma_t2.sqrt().reciprocal()

        z, prior_w = self.G.sample(n_samples)
        z = z.unsqueeze(0)

        diff = z - x.unsqueeze(1)
        log_pw = torch.log(prior_w + 1e-8)
        expo = -0.5 * torch.sum((diff * inv_std.unsqueeze(1)) ** 2, dim=-1)

        log_unnorm = log_pw + expo
        weights = F.softmax(log_unnorm, dim=1)

        _sigma_t2_clamped = torch.clamp(sigma_t2, min=1e-8)
        score = torch.sum(weights.unsqueeze(-1) * (diff / _sigma_t2_clamped.unsqueeze(1)), dim=1)
        return score

    def log_likelihood(self, x: torch.Tensor, cov: torch.Tensor, n_samples=None):
        """
        x:    Data points to evaluate [n, d]
        cov:  Per-sample observation variances for x_eval [n, d]
        """
        B, D = x.shape
        device = x.device

        if n_samples is None:
            n_samples = self.n_samples

        z, prior_w = self.G.sample(n_samples)
        z = z.unsqueeze(0)

        x = x.unsqueeze(1)
        mu = z.unsqueeze(0)
        var = cov.unsqueeze(1)

        log_phi = -0.5 * (((x - mu) ** 2 / var).sum(dim=-1) + (torch.log(2 * torch.pi * var)).sum(dim=-1))
        log_w = torch.log(prior_w.clamp(min=1e-40))

        terms_for_lse = log_w + log_phi
        max_terms = torch.max(terms_for_lse, dim=1, keepdim=True)[0]
        log_p = max_terms.squeeze(1) + torch.log(
            torch.sum(torch.exp(terms_for_lse - max_terms), dim=1).clamp(min=1e-40))

        return log_p