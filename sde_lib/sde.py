import torch
import numpy as np

def marginal_prob_std(t):
    """Compute standard deviation of p_{0t}(x(t)|x(0))."""
    if not torch.is_tensor(t):
        t = torch.tensor(t)
    return torch.sqrt((torch.exp(2*t) - 1.) / (np.exp(2) - 1.))

def diffusion_coeff(t):
    """Compute diffusion coefficient of forward SDE."""
    return torch.exp(t) * np.sqrt(2/(np.exp(2) - 1.))