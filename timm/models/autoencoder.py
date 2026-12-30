"""Convolutional variational autoencoders for image reconstruction."""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class _Autoencoder(nn.Module):
    def __init__(self, in_chans: int, hidden_dim: int, latent_dim: int, encoder_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_chans, hidden_dim, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, hidden_dim, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, encoder_dim, 1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_dim, hidden_dim, 3, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(hidden_dim, hidden_dim, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(hidden_dim, in_chans, 4, stride=2, padding=1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the reconstructed image and a scalar latent loss to add to reconstruction loss."""
        height, width = x.shape[-2:]
        x = F.pad(x, (0, -width % 4, 0, -height % 4))
        latent, loss = self.encode(x)
        return self.decoder(latent)[..., :height, :width], loss


class VAE(_Autoencoder):
    """Gaussian VAE with a spatial latent grid and a standard normal prior."""

    def __init__(self, in_chans: int = 3, hidden_dim: int = 64, latent_dim: int = 16):
        super().__init__(in_chans, hidden_dim, latent_dim, 2 * latent_dim)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return a posterior sample (mean in evaluation) and mean KL divergence."""
        mean, log_var = self.encoder(x).chunk(2, dim=1)
        kl = 0.5 * (mean.square() + log_var.exp() - 1 - log_var).mean()
        if self.training:
            mean = mean + torch.randn_like(mean) * (0.5 * log_var).exp()
        return mean, kl


class VQVAE(_Autoencoder):
    """Vector-quantized VAE with a learned codebook and straight-through gradients."""

    def __init__(
            self,
            in_chans: int = 3,
            hidden_dim: int = 64,
            latent_dim: int = 16,
            num_embeddings: int = 512,
            commitment_weight: float = 0.25,
    ):
        super().__init__(in_chans, hidden_dim, latent_dim, latent_dim)
        self.codebook = nn.Embedding(num_embeddings, latent_dim)
        self.commitment_weight = commitment_weight

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return quantized latents and the combined codebook and commitment loss."""
        latent = self.encoder(x)
        vectors = latent.movedim(1, -1)
        with torch.no_grad():
            codes = self.codebook.weight
            # The input squared norm is constant across candidate codes.
            distances = codes.square().sum(dim=1) - 2 * (vectors @ codes.t())
            indices = distances.argmin(dim=-1)
        quantized = self.codebook(indices).movedim(-1, 1)
        loss = F.mse_loss(quantized, latent.detach())
        loss = loss + self.commitment_weight * F.mse_loss(latent, quantized.detach())
        return quantized.detach() + (latent - latent.detach()), loss
