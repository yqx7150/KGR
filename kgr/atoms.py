"""Complex Gabor–Gaussian atoms with shared geometry and coil-specific weights."""

import math

import torch
from torch import nn


def grid_axes(shape, device):
    return tuple(torch.arange(n, device=device, dtype=torch.float32) - n // 2 for n in shape)


class GaussianField(nn.Module):
    """One frequency band. Centers and carriers use (ky, kx) coordinates."""

    def __init__(self, shape, coils, inner, outer, band, rng, generator, device):
        super().__init__()
        self.inner = inner
        self.outer = min(outer, math.hypot(shape[0] / 2, shape[1] / 2))
        y, x = torch.meshgrid(*grid_axes(shape, "cpu"), indexing="ij")
        radius = torch.sqrt(y**2 + x**2)
        eligible = (radius >= self.inner) & (radius < self.outer)
        sites = torch.stack((y[eligible], x[eligible]), dim=1)
        j = band.atoms
        index = rng.choice(len(sites), size=j, replace=j > len(sites))
        self.nu = nn.Parameter(sites[index].to(device))
        width_shape = (j,) if band.per_atom_width else ()
        self.log_sigma = nn.Parameter(torch.full(width_shape, math.log(band.width), device=device))
        self.a = nn.Parameter(torch.zeros(coils, j, device=device))
        self.b = nn.Parameter(torch.zeros(coils, j, device=device))
        wave = (
            torch.randn(j, 2, generator=generator, device=device) * band.phase_std
            if band.phase_std
            else torch.zeros(j, 2, device=device)
        )
        self.xi = nn.Parameter(wave)

    def forward(self, points):
        """Evaluate a list of points, returning a complex [coil, point] array."""
        delta = points[:, None, :] - self.nu[None, :, :]
        width = self.log_sigma.exp().clamp(0.5, 30)
        envelope = torch.exp(-delta.square().sum(-1) / (2 * width**2))
        phase = (delta * self.xi[None, :, :]).sum(-1)
        real, imag = envelope * phase.cos(), envelope * phase.sin()
        return torch.complex(self.a @ real.T - self.b @ imag.T, self.a @ imag.T + self.b @ real.T)

    def grid(self, axes):
        """Factor the outer band into two 1D evaluations and a matrix product."""
        denom = 2 * self.log_sigma.exp().clamp(0.5, 30).square()

        def factor(i):
            d = axes[i][:, None] - self.nu[None, :, i]
            envelope = torch.exp(-d.square() / denom)
            phase = d * self.xi[None, :, i]
            return torch.complex(envelope * phase.cos(), envelope * phase.sin())

        # Ordinary transpose preserves the sign of both phase terms.
        y, x = factor(0), factor(1).T
        weights = torch.complex(self.a, self.b).T
        packed = (weights[:, :, None] * x[:, None, :]).flatten(1)
        field = (y @ packed).view(y.shape[0], weights.shape[1], x.shape[1])
        return field.transpose(0, 1).flatten(1)

    @torch.no_grad()
    def constrain_centers(self):
        radius = self.nu.norm(dim=-1).clamp(min=1e-3)
        target = radius.clamp(max(self.inner, 0.1), self.outer - 0.1)
        self.nu.copy_(self.nu * (target / radius).unsqueeze(-1))

    def amplitude_regularization(self):
        return (self.a**2 + self.b**2).mean()
