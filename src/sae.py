"""TopK Sparse Autoencoder with AuxK dead-latent loss and residual-preserving editing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import SAEConfig


@dataclass
class SAEOutput:
    """Forward-pass outputs and diagnostics from TopKSAE."""

    x_hat: torch.Tensor
    latents: torch.Tensor
    total_loss: torch.Tensor
    mse_loss: torch.Tensor
    auxk_loss: torch.Tensor
    explained_variance: torch.Tensor
    l0: torch.Tensor
    dead_fraction: torch.Tensor


class TopKSAE(nn.Module):
    """TopK Sparse Autoencoder with unit-norm decoder columns and AuxK loss.

    Architecture follows Gao et al. (2024):
      1. Center input with learnable ``b_pre`` (initialized to dataset mean).
      2. Compute non-negative pre-activations via ``ReLU(W_enc (x - b_pre) + b_enc)``.
      3. Enforce exact k-sparsity via TopK selection (zero L1 activation shrinkage).
      4. Reconstruct via ``W_dec z + b_pre`` with unit-norm decoder columns.
      5. Optionally apply AuxK loss to revive dead latents.
    """

    def __init__(self, input_dim: int, cfg: SAEConfig) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.cfg = cfg
        self.hidden_dim = cfg.hidden_dim(self.input_dim)
        self.k = min(int(cfg.k), self.hidden_dim)
        self.auxk_k = min(int(cfg.auxk_k), self.hidden_dim)
        self.auxk_coef = float(cfg.auxk_coef)
        self.dead_token_threshold = int(cfg.dead_token_threshold)

        self.b_pre = nn.Parameter(torch.zeros(self.input_dim))
        self.encoder = nn.Linear(self.input_dim, self.hidden_dim, bias=True)
        self.decoder = nn.Linear(self.hidden_dim, self.input_dim, bias=False)

        self.register_buffer(
            "num_tokens_since_fired",
            torch.zeros(self.hidden_dim, dtype=torch.long),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.kaiming_uniform_(self.decoder.weight, nonlinearity="relu")
        if self.cfg.normalize_decoder:
            self.normalize_decoder_weights()
        # Tied initialization: W_enc = W_dec^T accelerates early convergence
        with torch.no_grad():
            self.encoder.weight.copy_(self.decoder.weight.t())
            self.encoder.bias.zero_()

    @torch.no_grad()
    def init_from_data(self, features: torch.Tensor) -> None:
        """Initialize pre-bias ``b_pre`` to the mean of training features."""
        if self.cfg.center_input:
            mean = features.float().mean(dim=0).to(self.b_pre.device)
            self.b_pre.copy_(mean)

    @torch.no_grad()
    def normalize_decoder_weights(self) -> None:
        """Project every decoder dictionary atom (column of W_dec) to unit L2 norm."""
        # decoder.weight has shape (input_dim, hidden_dim); columns are atoms
        w = self.decoder.weight
        norms = w.norm(dim=0, keepdim=True).clamp(min=1e-8)
        w.div_(norms)

    @torch.no_grad()
    def remove_parallel_decoder_grad(self) -> None:
        """Remove gradient component parallel to each unit-norm decoder column."""
        if self.decoder.weight.grad is None:
            return
        w = self.decoder.weight
        g = w.grad
        dot = (w * g).sum(dim=0, keepdim=True)
        g.sub_(dot * w)

    def _topk_sparse(self, pre_acts: torch.Tensor, k: int) -> torch.Tensor:
        if k <= 0:
            return torch.zeros_like(pre_acts)
        k_eff = min(k, pre_acts.shape[-1])
        vals, idx = torch.topk(pre_acts, k=k_eff, dim=-1)
        sparse = torch.zeros_like(pre_acts)
        sparse.scatter_(dim=-1, index=idx, src=vals)
        return sparse

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input features ``x`` of shape ``(B, D)`` into k-sparse latents ``z``."""
        x_centered = x - self.b_pre if self.cfg.center_input else x
        pre_acts = F.relu(self.encoder(x_centered))
        return self._topk_sparse(pre_acts, self.k)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode sparse latents ``z`` back to feature space."""
        recon = self.decoder(z)
        return recon + self.b_pre if self.cfg.center_input else recon

    def forward(self, x: torch.Tensor) -> SAEOutput:
        x_centered = x - self.b_pre if self.cfg.center_input else x
        pre_acts = F.relu(self.encoder(x_centered))
        z = self._topk_sparse(pre_acts, self.k)
        x_hat = self.decode(z)

        mse_loss = F.mse_loss(x_hat, x)

        # Update dead-latent tracker during training
        if self.training:
            with torch.no_grad():
                fired = (z > 0).any(dim=0)
                self.num_tokens_since_fired += x.shape[0]
                self.num_tokens_since_fired[fired] = 0

        dead_mask = self.num_tokens_since_fired >= self.dead_token_threshold
        dead_fraction = dead_mask.float().mean()

        # AuxK loss on dead latents to prevent dictionary collapse
        auxk_loss = x.new_tensor(0.0)
        n_dead = int(dead_mask.sum().item())
        if self.training and self.auxk_coef > 0.0 and n_dead > 0:
            residual = (x - x_hat).detach()
            dead_pre = pre_acts * dead_mask.to(pre_acts.dtype).unsqueeze(0)
            z_aux = self._topk_sparse(dead_pre, min(self.auxk_k, n_dead))
            residual_hat = self.decoder(z_aux)
            auxk_loss = F.mse_loss(residual_hat, residual)

        total_loss = mse_loss + self.auxk_coef * auxk_loss

        # Diagnostics
        with torch.no_grad():
            total_var = (x - x.mean(dim=0, keepdim=True)).pow(2).mean().clamp(min=1e-8)
            explained_variance = 1.0 - (mse_loss / total_var)
            l0 = (z > 0).float().sum(dim=-1).mean()

        return SAEOutput(
            x_hat=x_hat,
            latents=z,
            total_loss=total_loss,
            mse_loss=mse_loss,
            auxk_loss=auxk_loss,
            explained_variance=explained_variance,
            l0=l0,
            dead_fraction=dead_fraction,
        )

    @torch.inference_mode()
    def edit_features(
        self,
        x: torch.Tensor,
        suppress_indices: Sequence[int] | torch.Tensor,
        scale: float = 0.0,
    ) -> torch.Tensor:
        """Residual-preserving surgical intervention on selected SAE latents.

        Computes:
            ``h_edited = h + (decode(z_edited) - decode(z))``
        where ``z_edited[:, j] = scale * z[:, j]`` for ``j in suppress_indices``.
        """
        idx = (
            suppress_indices.to(device=x.device, dtype=torch.long)
            if isinstance(suppress_indices, torch.Tensor)
            else torch.tensor(list(suppress_indices), device=x.device, dtype=torch.long)
        )
        if idx.numel() == 0:
            return x.clone()

        z = self.encode(x)
        z_edited = z.clone()
        z_edited[:, idx] = z_edited[:, idx] * float(scale)

        delta = self.decode(z_edited) - self.decode(z)
        return x + delta
