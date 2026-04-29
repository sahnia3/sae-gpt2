"""Sparse Autoencoder for transformer activations.

This is the canonical "Anthropic-style" SAE used in Bricken et al. 2023
("Toward Monosemanticity"): one hidden ReLU layer, tied pre-encoder bias,
unit-norm decoder weights, and an L1 sparsity penalty on the hidden activations.

    z = ReLU(W_enc @ (x - b_dec) + b_enc)              # sparse codes
    x_hat = W_dec @ z + b_dec                          # reconstruction
    loss = MSE(x, x_hat) + l1_coef * z.abs().sum(-1).mean()

The decoder columns are kept at unit norm — this is what makes the L1 penalty
meaningful (otherwise the model can sneak around the penalty by scaling the
decoder up and the encoder down).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SAEConfig:
    d_in: int            # activation dimension (e.g. 768 for GPT-2 small residual)
    d_sae: int           # number of dictionary features (overcomplete: > d_in)
    l1_coef: float = 1e-3
    init_scale: float = 0.1


class SparseAutoencoder(nn.Module):
    def __init__(self, cfg: SAEConfig):
        super().__init__()
        self.cfg = cfg

        # Encoder: d_in -> d_sae
        self.W_enc = nn.Parameter(torch.empty(cfg.d_in, cfg.d_sae))
        self.b_enc = nn.Parameter(torch.zeros(cfg.d_sae))
        # Decoder: d_sae -> d_in. Initialized as W_enc.T then per-column normalized.
        self.W_dec = nn.Parameter(torch.empty(cfg.d_sae, cfg.d_in))
        self.b_dec = nn.Parameter(torch.zeros(cfg.d_in))

        nn.init.kaiming_uniform_(self.W_enc, a=5**0.5)
        with torch.no_grad():
            self.W_dec.copy_(self.W_enc.T)
            self.normalize_decoder()

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        """Project each decoder column onto the unit sphere.

        Called after every optimizer step so the L1 penalty stays meaningful.
        """
        norms = self.W_dec.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        self.W_dec.div_(norms)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, d_in). Subtract decoder bias (the SAE's "centering term").
        pre = (x - self.b_dec) @ self.W_enc + self.b_enc
        return F.relu(pre)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.W_dec + self.b_dec

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
        z = self.encode(x)
        x_hat = self.decode(z)

        recon_loss = F.mse_loss(x_hat, x)
        l1_loss = z.abs().sum(dim=-1).mean()
        loss = recon_loss + self.cfg.l1_coef * l1_loss

        with torch.no_grad():
            l0 = (z > 0).float().sum(dim=-1).mean()  # average # of active features
            # Variance explained: 1 - SS_res / SS_tot
            x_var = (x - x.mean(0)).pow(2).sum()
            res_var = (x - x_hat).pow(2).sum()
            var_explained = 1 - (res_var / x_var.clamp(min=1e-8))

        metrics = {
            # `loss` is left attached so callers can call .backward() on it.
            # The other metrics are detached for cheap logging.
            "loss": loss,
            "recon_loss": recon_loss.detach(),
            "l1_loss": l1_loss.detach(),
            "l0": l0.detach(),
            "var_explained": var_explained.detach(),
        }
        return x_hat, z, metrics
