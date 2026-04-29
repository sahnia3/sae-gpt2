<div align="center">

# sae-gpt2

### Sparse Autoencoder for GPT-2 residual-stream activations.

A reproduction of the Anthropic / Bricken et al. 2023 SAE recipe applied to a small open model.
Trains a one-hidden-layer ReLU autoencoder on cached GPT-2 hidden states with an L1 sparsity penalty,
then surfaces the top-activating tokens for each learned feature.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/HF_Transformers-4.46-FFD21E?style=flat-square)
![Tests](https://img.shields.io/badge/tests-4%20passing-22c55e?style=flat-square)

</div>

---

## Why SAEs

Transformer activations are dense and polysemantic — a single neuron in the residual stream often participates in many unrelated computations. Sparse Autoencoders try to recover an **overcomplete dictionary of monosemantic features** by reconstructing each activation as a sparse linear combination of feature directions.

If it works, you get features that look like:
- "the token is a quoted name in scientific writing"
- "the previous token was a Roman numeral"
- "this token is part of a Python function signature"

This is the central tool of the modern interpretability program at Anthropic, and reproducing it cleanly on a small model is the standard interview-ready demo for ML engineering / interpretability roles.

## Algorithm

Following Bricken et al. (2023):

```
z      = ReLU(W_enc @ (x − b_dec) + b_enc)        # sparse codes  ∈ ℝ^d_sae
x_hat  = W_dec @ z + b_dec                         # reconstruction
loss   = ‖x − x_hat‖² + λ · Σ |z|                  # MSE + L1 sparsity
```

Three details that make this actually work:

1. **Tied pre-encoder bias.** The decoder bias `b_dec` is subtracted *before* encoding, which centers the data and removes a free degree of freedom that would otherwise leak around the L1 penalty.
2. **Unit-norm decoder columns.** After every optimizer step, every `W_dec[:, i]` is renormalized. Without this, the model can scale the encoder up and decoder down to game the L1 loss.
3. **Variance-explained metric.** Reconstruction loss alone is misleading; we report `1 − Var(residual)/Var(input)` so we can tell whether the SAE is actually capturing the activation distribution.

## Pipeline

```mermaid
flowchart LR
    A[WikiText-103<br/>2K passages] --> B[GPT-2 small<br/>output_hidden_states=True]
    B --> C[Layer-6 residual stream<br/>~50K tokens × 768 dims]
    C --> D[SAE training<br/>d_sae=4096<br/>2K Adam steps]
    D --> E[(sae.pt)]
    E --> F[Feature analysis<br/>top-K activating tokens<br/>per feature]
    F --> G[feature_report.txt]
```

## Quickstart

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Smoke run — completes in ~10 seconds on Apple Silicon (MPS).
.venv/bin/python -m scripts.run_train --steps 200 --d_sae 1024 \
    --max_tokens 3000 --n_corpus 200 --batch_size 256

# Real training — ~5 minutes on Apple Silicon.
.venv/bin/python -m scripts.run_train \
    --steps 4000 --d_sae 4096 --l1 3e-3 \
    --max_tokens 100_000 --n_corpus 4000

# Inspect what each feature fires on
less artifacts/feature_report.txt
```

The training script outputs to `artifacts/`:

```
artifacts/
├── acts_layer6.pt        # cached GPT-2 hidden states (reusable)
├── sae.pt                # trained SAE weights
├── config.json           # hyperparameters used
├── history.json          # per-log-step loss / L0 / variance-explained
├── feature_report.txt    # top activating tokens for ~16 sampled features
└── summary.json          # final metrics
```

## What the metrics mean

| Metric | What to look for |
|---|---|
| `recon_loss` | Goes down monotonically. Should be small relative to input variance. |
| `var_explained` | Should approach 1.0. Below 0.9 means the SAE is missing real structure. |
| `l0` (avg active features per token) | Should be **small** — 30-100 ideal for d_sae=4096. High L0 means insufficient sparsity. |
| `feature density` | Per-feature firing rate. Dead features (~0%) waste capacity. Always-on features (>50%) aren't really features. |

## Repository layout

```
sae-gpt2/
├── src/
│   ├── sae.py            SAE model: encoder, decoder, L1 loss, unit-norm projection
│   ├── harvest.py        GPT-2 loader + residual-stream activation extraction
│   ├── train.py          Adam training loop with metric logging
│   ├── analyze.py        Top activations per feature; feature-density profile
│   └── data.py           Corpus loader (WikiText with offline fallback)
├── scripts/
│   └── run_train.py      End-to-end pipeline entry point
├── tests/
│   └── test_sae.py       Shape, gradient, sparsity-vs-L1 sanity tests
├── configs/              (reserved for YAML configs)
└── artifacts/            (generated)
```

## Tests

```bash
.venv/bin/pytest -q
```

Asserts that:
- Forward shapes are `(B, d_in) → (B, d_in), (B, d_sae)` and codes are non-negative.
- `normalize_decoder()` makes every `W_dec[:, i]` unit norm.
- Reconstruction loss strictly decreases over 50 training steps on synthetic data.
- A larger L1 coefficient yields a smaller post-training L0 (sparsity ↑ when penalty ↑).

## Design notes

- **MPS / CUDA / CPU autodetection** — the code picks the best device available. On Apple Silicon, layer-6 harvest of 50K tokens runs in tens of seconds.
- **Two-pass design.** The expensive bit (running GPT-2) is decoupled from the cheap bit (training the SAE). Activations are cached to disk; rerun training with different L1 / d_sae values without re-harvesting.
- **No deduplication or filtering of activations.** Real production SAEs sample activations from a much larger corpus and apply careful normalization. This is a single-machine teaching implementation.
- **L1 only, not Top-K.** Anthropic has since moved to Top-K SAEs (Gao et al. 2024) for tighter sparsity control. Adding a Top-K mode is a straightforward extension.

## Limitations

- **In-memory log.** All activations live in RAM. d_in=768 × 50K tokens × 4 bytes ≈ 150 MB — fine. For 1M tokens you'd want a chunked dataset.
- **No resampling of dead features.** A real implementation periodically reinitializes features whose density falls below a threshold to recover capacity.
- **One layer at a time.** To analyze a full model you'd train one SAE per layer (or per sublayer).

## References

- Bricken, T. et al. (2023). [*Towards Monosemanticity: Decomposing Language Models with Dictionary Learning*](https://transformer-circuits.pub/2023/monosemantic-features). Anthropic Transformer Circuits Thread.
- Gao, L. et al. (2024). [*Scaling and evaluating sparse autoencoders*](https://arxiv.org/abs/2406.04093). OpenAI.
- Cunningham, H. et al. (2023). [*Sparse Autoencoders Find Highly Interpretable Features in Language Models*](https://arxiv.org/abs/2309.08600).

## License

MIT.
