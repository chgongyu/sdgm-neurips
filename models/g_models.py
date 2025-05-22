import torch
import torch.nn as nn
import torch.nn.functional as F

from nflows.flows import Flow
from nflows.distributions import StandardNormal
from nflows.transforms import CompositeTransform, ActNorm, RandomPermutation
from nflows.transforms.autoregressive import MaskedPiecewiseRationalQuadraticAutoregressiveTransform


class ContinuousG(nn.Module):
    """
    Continuous G-model: autoregressive neural spline flow.
    """
    def __init__(
        self,
        data_dim: int,
        M: float | None = None,
        num_blocks: int = 4,
        hidden_features: int = 256,
        num_bins: int = 8,
        tail_bound: float = 10,
        min_bin_width: float = 5e-3,
        min_bin_height: float = 5e-3,
        min_derivative: float = 5e-3,
    ):
        super().__init__()
        self.data_dim = data_dim
        self.M = M

        transforms = []
        for _ in range(num_blocks):
            transforms.append(ActNorm(features=data_dim))
            transforms.append(RandomPermutation(features=data_dim))
            transforms.append(
                MaskedPiecewiseRationalQuadraticAutoregressiveTransform(
                    features=data_dim,
                    hidden_features=hidden_features,
                    num_blocks=2,
                    num_bins=num_bins,
                    tails='linear',
                    tail_bound=tail_bound,
                    min_bin_width=min_bin_width,
                    min_bin_height=min_bin_height,
                    min_derivative=min_derivative,
                    activation=F.leaky_relu,
                    dropout_probability=0.0,
                    use_residual_blocks=True,
                    random_mask=False,
                    use_batch_norm=False,
                )
            )

        self.flow = Flow(
            CompositeTransform(transforms),
            StandardNormal([data_dim])
        ).float()

    def sample(self, n_samples: int):
        """
        Draws n_samples samples, reshapes to (n_samples, D).
        Returns z of shape (n_samples, D) and w of shape (1, n_samples).
        """
        device = next(self.flow.parameters()).device
        z_flat = self.flow.sample(n_samples).to(device)

        if self.M is not None:
            z_flat = self.M * torch.tanh(z_flat / self.M)

        w = torch.full((n_samples,), 1.0 / n_samples).unsqueeze(0).to(device)
        return z_flat, w


class DiscreteG(nn.Module):
    """
    Discrete G-model: trainable mixture of delta masses.
    """
    def __init__(
        self,
        data_dim: int,
        n_samples: int,
        M: float = None,
        support: torch.Tensor = None,
        logits: torch.Tensor = None,
    ):
        super().__init__()
        self.data_dim = data_dim
        self.n_samples = n_samples
        self.M = M

        if support is None:
            support = torch.randn(n_samples, data_dim)
        if logits is None:
            logits = torch.zeros(n_samples)
        self.support = nn.Parameter(support)
        self.logits = nn.Parameter(logits)

    def sample(self, n_samples: int):
        """
        Returns z of shape (n_samples, D) and w of shape (1, n_samples).
        """
        z = self.support
        if self.M is not None:
            z = self.M * torch.tanh(z / self.M)
        w = torch.softmax(self.logits, dim=0).unsqueeze(0)
        return z, w