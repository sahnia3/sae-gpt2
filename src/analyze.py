"""Find what each SAE feature 'looks at'.

For each feature, run all harvested activations through the encoder, find
the top-K activations, and report the source-token context. This is the
basic interpretability move from Bricken et al. — it lets you see whether
features are firing on something semantically coherent or just noise.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import GPT2TokenizerFast

from .sae import SparseAutoencoder


@dataclass
class FeatureExample:
    sample_idx: int
    token_pos: int
    activation: float
    context: str  # ~10 tokens around the activation, with the focal token in <<>>


def top_activations_per_feature(
    sae: SparseAutoencoder,
    activations: torch.Tensor,
    coords: list[tuple[int, int]],
    texts: list[str],
    tokenizer: GPT2TokenizerFast,
    top_k: int = 8,
    feature_subset: list[int] | None = None,
    context_window: int = 8,
    device: str = "cpu",
) -> dict[int, list[FeatureExample]]:
    sae = sae.to(device).eval()
    activations = activations.to(device)

    with torch.no_grad():
        # Encode in chunks to avoid OOM at d_sae > 8K.
        chunk = 4096
        codes_chunks = []
        for i in range(0, activations.shape[0], chunk):
            z = sae.encode(activations[i : i + chunk])
            codes_chunks.append(z.cpu())
        codes = torch.cat(codes_chunks, dim=0)  # (N, d_sae)

    n_features = codes.shape[1]
    if feature_subset is None:
        feature_subset = list(range(n_features))

    out: dict[int, list[FeatureExample]] = {}
    # Pre-tokenize each text once so we can get the same byte-pair tokens
    # the harvester saw.
    cached_tokens: dict[int, list[int]] = {}
    for f_idx in feature_subset:
        col = codes[:, f_idx]
        topv, topi = torch.topk(col, k=min(top_k, col.shape[0]))
        examples: list[FeatureExample] = []
        for v, i in zip(topv.tolist(), topi.tolist()):
            if v == 0.0:
                continue
            sample_idx, token_pos = coords[i]
            if sample_idx not in cached_tokens:
                cached_tokens[sample_idx] = tokenizer(texts[sample_idx]).input_ids
            tokens = cached_tokens[sample_idx]
            lo = max(0, token_pos - context_window)
            hi = min(len(tokens), token_pos + context_window + 1)
            window = tokens[lo:hi]
            decoded = tokenizer.decode(window).replace("\n", " ")
            # Highlight the focal token.
            focal = tokenizer.decode([tokens[token_pos]])
            highlighted = decoded.replace(focal, f"<<{focal}>>", 1)
            examples.append(
                FeatureExample(
                    sample_idx=sample_idx,
                    token_pos=token_pos,
                    activation=v,
                    context=highlighted,
                )
            )
        out[f_idx] = examples
    return out


def feature_density(
    sae: SparseAutoencoder, activations: torch.Tensor, device: str = "cpu"
) -> torch.Tensor:
    """Fraction of inputs for which each feature fires (>0). Useful for
    spotting dead features (~0 density) and over-active "always-on" features."""
    sae = sae.to(device).eval()
    with torch.no_grad():
        chunk = 4096
        counts = torch.zeros(sae.cfg.d_sae)
        n = 0
        for i in range(0, activations.shape[0], chunk):
            x = activations[i : i + chunk].to(device)
            z = sae.encode(x)
            counts += (z > 0).float().sum(dim=0).cpu()
            n += x.shape[0]
    return counts / n
