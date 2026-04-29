"""Harvest GPT-2 residual-stream activations from a corpus.

For each text passage we tokenize, run GPT-2 with hidden_states=True, and snip
out the residual stream at a chosen layer. The resulting tensor is what the
SAE will be trained on — every row is one token's view of "the model's
internal state at this layer."

Why the residual stream? It's the additive accumulator that every block
reads from and writes to, so it carries the model's distilled features
between layers.
"""
from __future__ import annotations

from pathlib import Path

import torch
from tqdm import tqdm
from transformers import GPT2LMHeadModel, GPT2TokenizerFast


def load_gpt2(model_name: str = "gpt2", device: str = "auto") -> tuple[GPT2LMHeadModel, GPT2TokenizerFast, str]:
    if device == "auto":
        device = (
            "mps" if torch.backends.mps.is_available()
            else "cuda" if torch.cuda.is_available()
            else "cpu"
        )
    tokenizer = GPT2TokenizerFast.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    model = GPT2LMHeadModel.from_pretrained(model_name, output_hidden_states=True)
    model.to(device)
    model.eval()
    return model, tokenizer, device


def harvest_activations(
    texts: list[str],
    model: GPT2LMHeadModel,
    tokenizer: GPT2TokenizerFast,
    device: str,
    layer: int = 6,
    seq_len: int = 128,
    batch_size: int = 8,
    max_tokens: int = 20_000,
) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    """Returns:
      acts: (N, d_model) float32 tensor — one row per token.
      coords: list of (sample_idx, token_pos) for each row, so we can map
              activations back to source tokens during feature analysis.
    """
    all_acts: list[torch.Tensor] = []
    all_coords: list[tuple[int, int]] = []

    pbar = tqdm(range(0, len(texts), batch_size), desc=f"harvest L{layer}")
    for start in pbar:
        if sum(a.shape[0] for a in all_acts) >= max_tokens:
            break
        batch = texts[start : start + batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=seq_len,
        )
        input_ids = enc.input_ids.to(device)
        attn = enc.attention_mask.to(device)

        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attn, output_hidden_states=True)
        # hidden_states is a tuple of (n_layers + 1) tensors, each (B, T, d_model).
        # hidden_states[0] is the embedding layer; hidden_states[i] is *after* block i-1.
        h = out.hidden_states[layer]  # (B, T, d_model)

        # Drop padding tokens.
        for i in range(h.shape[0]):
            mask = attn[i].bool()
            kept = h[i][mask]                        # (n_real_tokens, d)
            all_acts.append(kept.cpu().float())
            for pos in mask.nonzero(as_tuple=False).flatten().tolist():
                all_coords.append((start + i, pos))

        pbar.set_postfix(tokens=sum(a.shape[0] for a in all_acts))

    acts = torch.cat(all_acts, dim=0)
    return acts, all_coords


def save_activations(acts: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"acts": acts}, path)


def load_activations(path: Path) -> torch.Tensor:
    return torch.load(path, weights_only=True)["acts"]
