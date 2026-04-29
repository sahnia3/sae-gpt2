"""Sanity tests for the SAE — shapes, gradients, and loss properties."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.sae import SAEConfig, SparseAutoencoder  # noqa: E402


def test_forward_shapes():
    cfg = SAEConfig(d_in=64, d_sae=128, l1_coef=1e-3)
    sae = SparseAutoencoder(cfg)
    x = torch.randn(32, 64)
    x_hat, z, metrics = sae(x)
    assert x_hat.shape == x.shape
    assert z.shape == (32, 128)
    assert (z >= 0).all(), "ReLU output must be non-negative"
    for k in ("loss", "recon_loss", "l1_loss", "l0", "var_explained"):
        assert k in metrics


def test_decoder_unit_norm():
    cfg = SAEConfig(d_in=32, d_sae=64)
    sae = SparseAutoencoder(cfg)
    sae.normalize_decoder()
    norms = sae.W_dec.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_loss_decreases_one_step():
    torch.manual_seed(0)
    cfg = SAEConfig(d_in=32, d_sae=64, l1_coef=1e-4)
    sae = SparseAutoencoder(cfg)
    x = torch.randn(256, 32)
    optim = torch.optim.Adam(sae.parameters(), lr=1e-2)

    _, _, m0 = sae(x)
    loss0 = m0["recon_loss"].item()
    for _ in range(50):
        _, _, m = sae(x)
        optim.zero_grad()
        m["loss"].backward()
        optim.step()
        sae.normalize_decoder()
    _, _, m1 = sae(x)
    assert m1["recon_loss"].item() < loss0, "recon loss should drop after 50 steps"


def test_higher_l1_yields_lower_l0():
    torch.manual_seed(0)
    x = torch.randn(512, 32)

    def trained_l0(l1: float) -> float:
        torch.manual_seed(0)
        cfg = SAEConfig(d_in=32, d_sae=64, l1_coef=l1)
        sae = SparseAutoencoder(cfg)
        optim = torch.optim.Adam(sae.parameters(), lr=1e-2)
        for _ in range(100):
            _, _, m = sae(x)
            optim.zero_grad()
            m["loss"].backward()
            optim.step()
            sae.normalize_decoder()
        _, _, m = sae(x)
        return m["l0"].item()

    low = trained_l0(0.001)
    high = trained_l0(0.05)
    assert high < low, f"larger L1 should yield sparser codes; got low={low} high={high}"
