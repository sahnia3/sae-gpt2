"""Train a Sparse Autoencoder on cached GPT-2 activations.

Single-machine training loop. No distributed, no mixed precision —
the dataset is small (~10K-100K activations) and the model is tiny
(~6M params for d_in=768, d_sae=4096), so MPS or CPU finishes in minutes.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .sae import SAEConfig, SparseAutoencoder


@dataclass
class TrainConfig:
    batch_size: int = 1024
    lr: float = 3e-4
    steps: int = 1000
    log_every: int = 50
    seed: int = 0


def train(
    activations: torch.Tensor,
    sae_cfg: SAEConfig,
    cfg: TrainConfig,
    device: str = "auto",
    out_dir: Path | None = None,
) -> tuple[SparseAutoencoder, list[dict]]:
    if device == "auto":
        device = (
            "mps" if torch.backends.mps.is_available()
            else "cuda" if torch.cuda.is_available()
            else "cpu"
        )
    torch.manual_seed(cfg.seed)

    sae = SparseAutoencoder(sae_cfg).to(device)
    optim = torch.optim.Adam(sae.parameters(), lr=cfg.lr, betas=(0.9, 0.999))

    ds = TensorDataset(activations.to(device))
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True)

    history: list[dict] = []
    iter_loader = _infinite(loader)

    pbar = tqdm(range(cfg.steps), desc=f"train d_sae={sae_cfg.d_sae}")
    t0 = time.time()
    for step in pbar:
        (x,) = next(iter_loader)
        _, _, metrics = sae(x)
        loss = metrics["loss"]
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        sae.normalize_decoder()

        if step % cfg.log_every == 0 or step == cfg.steps - 1:
            row = {
                "step": step,
                "loss": metrics["loss"].item(),
                "recon_loss": metrics["recon_loss"].item(),
                "l1_loss": metrics["l1_loss"].item(),
                "l0": metrics["l0"].item(),
                "var_explained": metrics["var_explained"].item(),
            }
            history.append(row)
            pbar.set_postfix(
                loss=f"{row['loss']:.3f}",
                l0=f"{row['l0']:.1f}",
                ve=f"{row['var_explained']:.2f}",
            )

    elapsed = time.time() - t0

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(sae.state_dict(), out_dir / "sae.pt")
        with (out_dir / "config.json").open("w") as f:
            json.dump({"sae": asdict(sae_cfg), "train": asdict(cfg)}, f, indent=2)
        with (out_dir / "history.json").open("w") as f:
            json.dump({"history": history, "elapsed_sec": elapsed, "device": device}, f, indent=2)

    return sae, history


def _infinite(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch
