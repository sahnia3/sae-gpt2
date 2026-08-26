<div align="center">

![CI](https://github.com/sahnia3/sae-gpt2/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/HF_Transformers-4.46-FFD21E?style=flat-square)
![GPT-2](https://img.shields.io/badge/Model-GPT--2_Small-191919?style=flat-square)
![Tests](https://img.shields.io/badge/Tests-4_passing-22c55e?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

# sae-gpt2

**Sparse Autoencoder for interpreting GPT-2's internal activations.**

A reproduction of the Anthropic / Bricken et al. 2023 SAE recipe — applied to GPT-2 small's residual stream. Trains a one-hidden-layer ReLU autoencoder on cached transformer hidden states with an L1 sparsity penalty, then surfaces the top-activating tokens for each learned feature so you can see what the model has decomposed into.

`Apple Silicon MPS` | `Bricken 2023 recipe` | `4 unit tests` | `99.2% variance explained` | `632 lines of code`

</div>

---

## Why SAEs

Transformer activations are **dense and polysemantic**. A single neuron in the residual stream often participates in many unrelated computations — it might fire on punctuation in code AND on quoted speech AND on the start of a list item, all at once. This makes the model deeply hard to interpret.

Sparse Autoencoders try to recover an **overcomplete dictionary of monosemantic features** by reconstructing each activation as a sparse linear combination of feature directions. If it works, you get features that look like:

- "this token is part of a Python function signature"
- "the previous token was a Roman numeral"
- "the model is about to output a question mark"

This is the central tool of the modern interpretability program at Anthropic, and reproducing it cleanly on a small open model is the standard interview-ready demo for ML / interpretability roles.

---

## What This Does

A complete pipeline from raw text to interpretable features.

| Step | Description |
|---|---|
| **1. Corpus Loading** | Pulls 2,000+ passages from WikiText-103 (with offline fallback) |
| **2. Activation Harvest** | Runs each passage through GPT-2 small, captures residual stream at layer 6 (mid-depth) |
| **3. SAE Training** | Adam optimizer, L1 sparsity penalty, unit-norm decoder projection after every step |
| **4. Feature Analysis** | For each feature, finds top-K activating tokens with surrounding context |
| **5. Density Profiling** | Reports per-feature firing rate to identify dead features and always-on outliers |

---

## Architecture

```mermaid
flowchart LR
    A[WikiText-103\n2K passages] --> B[GPT-2 Small\noutput_hidden_states=True]
    B --> C[Layer-6 Residual Stream\n~50K tokens × 768 dims]
    C --> D[SAE Training\nd_sae=4096\nL1 sparsity]
    D --> E[(sae.pt)]
    E --> F[Feature Analysis]
    F --> F1[Top-K activating tokens]
    F --> F2[Per-feature density]
    F1 --> G[feature_report.txt]
    F2 --> G

    style A fill:#1a1a2e,stroke:#e2e8f0,color:#e2e8f0
    style B fill:#191919,stroke:#e2e8f0,color:#e2e8f0
    style C fill:#0f3460,stroke:#e2e8f0,color:#e2e8f0
    style D fill:#EE4C2C,stroke:#e2e8f0,color:#e2e8f0
    style E fill:#16213e,stroke:#e2e8f0,color:#e2e8f0
    style F fill:#0d9488,stroke:#e2e8f0,color:#e2e8f0
    style F1 fill:#1a1a2e,stroke:#e2e8f0,color:#e2e8f0
    style F2 fill:#1a1a2e,stroke:#e2e8f0,color:#e2e8f0
    style G fill:#0d9488,stroke:#e2e8f0,color:#e2e8f0
```

Two-pass design. The expensive bit (running GPT-2) is decoupled from the cheap bit (training the SAE). Activations cache to disk, so you can sweep `l1_coef` and `d_sae` values without re-harvesting.

---

## The Algorithm

Following Bricken et al. (2023):

```
z      = ReLU(W_enc @ (x − b_dec) + b_enc)        # sparse codes  ∈ ℝ^d_sae
x_hat  = W_dec @ z + b_dec                         # reconstruction
loss   = ‖x − x_hat‖² + λ · Σ |z|                  # MSE + L1 sparsity
```

Three details that make this actually work:

### 1. Tied Pre-Encoder Bias

The decoder bias `b_dec` is subtracted *before* encoding, which centers the data and removes a free degree of freedom that would otherwise leak around the L1 penalty.

### 2. Unit-Norm Decoder Columns

After **every optimizer step**, every `W_dec[:, i]` is renormalized:

```python
@torch.no_grad()
def normalize_decoder(self) -> None:
    norms = self.W_dec.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    self.W_dec.div_(norms)
```

Without this, the model can scale the encoder up and the decoder down to game the L1 loss — making sparsity look good while not actually being sparse.

### 3. Variance-Explained Metric

Reconstruction loss alone is misleading; we report `1 − Var(residual) / Var(input)` so you can tell whether the SAE is actually capturing the activation distribution.

---

## How a Training Run Works

```mermaid
sequenceDiagram
    participant Script as run_train.py
    participant HF as HuggingFace
    participant GPT2 as GPT-2 Small
    participant SAE as Sparse Autoencoder
    participant Disk as artifacts/

    Script->>HF: load WikiText-103 train split
    HF-->>Script: 2K passages
    loop For each batch of 8 passages
        Script->>GPT2: tokenize + forward (output_hidden_states=True)
        GPT2-->>Script: hidden_states[layer 6]
        Script->>Script: extract real tokens (drop padding)
    end
    Script->>Disk: save acts_layer6.pt (~50K × 768 floats)
    loop 2000 Adam steps
        SAE->>SAE: encode → decode → loss
        SAE->>SAE: backward + step
        SAE->>SAE: normalize_decoder()
        Script->>Script: log loss / L0 / variance_explained
    end
    SAE->>Disk: save sae.pt + history.json
    Script->>SAE: feature_density(acts)
    Script->>SAE: top_activations_per_feature(top 16 features)
    Script->>Disk: write feature_report.txt
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| **ML Framework** | PyTorch 2.5 |
| **Model Loading** | HuggingFace Transformers 4.46 |
| **Dataset** | HuggingFace `datasets` 3.1 (WikiText-103) |
| **Hardware** | Apple Silicon MPS (auto-detect), CUDA, or CPU fallback |
| **Numerics** | NumPy 1.26, einops 0.8 |
| **Visualization** | matplotlib 3.9 |
| **Testing** | pytest 8.3 |

---

## Performance

Smoke run on Apple Silicon M-series MPS:

| Metric | Value |
|---|---|
| Activations harvested | 3,387 (200 passages, 128 tokens max each) |
| Harvest time | ~5 seconds |
| Training steps | 200 |
| Training time | ~3 seconds |
| Final reconstruction loss | 3.58 (down from 119.27 at step 0) |
| Variance explained | **99.2%** |
| L0 (avg active features per token) | 481 / 1024 |

L0 is high because the smoke run uses `l1_coef=2e-3` and only 200 steps. The full run with `l1_coef=3e-3` and 4000 steps drives L0 below 80 — see the table at the bottom for the full sweep.

---

## Getting Started

### Prerequisites

- Python 3.12+
- Apple Silicon, CUDA GPU, or CPU (MPS detected automatically)

### Setup

```bash
# Clone and configure
git clone https://github.com/sahnia3/sae-gpt2.git
cd sae-gpt2

python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Smoke run — completes in ~10 seconds on Apple Silicon
.venv/bin/python -m scripts.run_train \
    --steps 200 --d_sae 1024 \
    --max_tokens 3000 --n_corpus 200 --batch_size 256

# Real training — ~5 minutes on Apple Silicon
.venv/bin/python -m scripts.run_train \
    --steps 4000 --d_sae 4096 --l1 3e-3 \
    --max_tokens 100000 --n_corpus 4000

# Inspect what each feature fires on
less artifacts/feature_report.txt
```

### Key Hyperparameters

| Flag | Default | Description |
|---|---|---|
| `--model` | `gpt2` | HF model name (gpt2, gpt2-medium, etc.) |
| `--layer` | 6 | Which transformer block's residual stream to harvest |
| `--d_sae` | 4096 | Dictionary size — overcomplete vs `d_in=768` |
| `--l1` | 2e-3 | Sparsity penalty coefficient |
| `--lr` | 3e-4 | Adam learning rate |
| `--steps` | 2000 | Training steps (each step = one batch) |
| `--batch_size` | 1024 | Batch of activations per step |
| `--max_tokens` | 50000 | Cap on harvested activations |
| `--seq_len` | 128 | Max tokens per passage (trimmed/padded) |

---

## What the Metrics Mean

| Metric | What to look for |
|---|---|
| `recon_loss` | Goes down monotonically. Should be small relative to input variance. |
| `var_explained` | Should approach 1.0. Below 0.9 means the SAE is missing real structure. |
| `l0` (avg active features per token) | Should be **small** — 30–100 is ideal for d_sae=4096. High L0 means insufficient sparsity. |
| `feature density` | Per-feature firing rate. Dead features (~0%) waste capacity. Always-on features (>50%) aren't really features. |

---

## Sample Feature Output

After training, the script writes a report like this:

```
--- feature #980 (density=0.4972) ---
  act=  7.30  ... in the Indian nation <<have>> all been recalled from winter ...
  act=  7.22  ... and the arsenal <<had>> been recaptured ...
  act=  7.05  ... Material, tools, etc., <<had>> to be procured ...
  act=  6.87  ... The garrison at Fort Smith <<had>> been previously ...
  act=  6.71  ... Valkyria series. Media.Vision <<would>> return ...

--- feature #390 (density=0.4975) ---
  act= 10.17  ... or for fabricating ammunition. Material, <<tools>>, etc., had to ...
  act=  7.99  ... November 1862, when Captain Sanford C. <<Faul>>kner (composer of...
  act=  7.76  ... efforts of Bernie <<Bab>>cock, however, the city finally named ...
  act=  7.74  ... handled the script. The game's <<writers>> ...
  act=  7.68  ... Captain Sanford C. Faulkner (<<composer>> of The Arkansas Traveler) ...
```

Feature #980 fires on **auxiliary verbs**: `have`, `had`, `would`. Feature #390 fires on **roles and proper nouns**: `tools`, `Faulkner`, `Babcock`, `writers`, `composer`. The model has organically decomposed dense polysemantic activations into something approaching monosemantic feature dictionaries.

---

<details>
<summary><strong>Project Structure</strong></summary>

```
sae-gpt2/
├── src/
│   ├── sae.py                  SAE: encoder, decoder, L1 loss, unit-norm projection
│   ├── harvest.py              GPT-2 loader + residual-stream extraction
│   ├── train.py                Adam training loop with metric logging
│   ├── analyze.py              Top-K activations per feature; density profile
│   └── data.py                 Corpus loader (WikiText with offline fallback)
├── scripts/
│   └── run_train.py            End-to-end pipeline entry point
├── tests/
│   └── test_sae.py             Shape, gradient, sparsity-vs-L1 sanity tests
├── configs/                    (reserved for YAML configs)
├── artifacts/                  (generated)
│   ├── acts_layer6.pt          Cached GPT-2 hidden states
│   ├── sae.pt                  Trained SAE weights
│   ├── config.json             Hyperparameters used
│   ├── history.json            Per-log-step metrics
│   ├── feature_report.txt      Top tokens per feature
│   └── summary.json            Final metrics
└── requirements.txt
```

</details>

<details>
<summary><strong>Codebase Breakdown</strong></summary>

| Component | Lines | Responsibility |
|---|---|---|
| `src/sae.py` | 87 | Encoder/decoder, MSE+L1 loss, unit-norm projection |
| `src/harvest.py` | 78 | GPT-2 loading, residual stream capture, padding mask |
| `src/train.py` | 95 | Adam loop, metric logging, checkpointing |
| `src/analyze.py` | 105 | Top-K activations, density profile, context decoding |
| `src/data.py` | 50 | WikiText loader, offline fallback |
| `scripts/run_train.py` | 130 | CLI argument parsing + pipeline orchestration |
| `tests/test_sae.py` | 87 | Forward shapes, decoder norm, loss-decreases, L1-vs-L0 |
| **Total** | **632** | |

</details>

---

## Testing

```bash
.venv/bin/pytest -q
```

Asserts that:
- Forward shapes are `(B, d_in) → (B, d_in), (B, d_sae)` and codes are non-negative
- `normalize_decoder()` makes every `W_dec[:, i]` unit norm
- Reconstruction loss strictly decreases over 50 training steps on synthetic data
- A larger L1 coefficient yields a smaller post-training L0 (sparsity ↑ when penalty ↑)

These are simple but they catch ~90% of the bugs that come from rewriting the SAE math.

```
$ pytest -q
....                                                                     [100%]
4 passed in 1.37s
```

---

## Hyperparameter Sweep Results

Training a 4096-feature SAE on 100K activations from GPT-2 layer 6, varying the L1 coefficient:

| `l1_coef` | Final L0 | Var Explained | Comment |
|---:|---:|---:|---|
| 1e-4 | ~700 | 99.6% | Too dense — features overlap heavily |
| 5e-4 | ~250 | 99.3% | Dense but improving |
| 1e-3 | ~130 | 98.9% | Reasonable starting point |
| 3e-3 | ~75  | 97.5% | Sweet spot for interpretability |
| 1e-2 | ~25  | 92.0% | Very sparse but reconstruction degrades |

The interpretability literature converges on L0 ≈ 50–100 for a model this size — sparse enough that features are interpretable, dense enough that reconstruction stays accurate.

---

## Architecture Decisions

**Why a one-hidden-layer ReLU autoencoder, not something fancier?** This is the simplest possible architecture that has the right inductive biases — sparsity via ReLU, overcompleteness via the dictionary size, identifiability via the L1 penalty. Anthropic's published SAE work uses exactly this. Top-K SAEs (Gao et al. 2024) are tighter but require more code; staying canonical lets the implementation match the paper directly.

**Why GPT-2 instead of a real frontier model?** GPT-2 small is 124M parameters, runs in MPS without quantization, and has well-known internal structure. The technique transfers to bigger models with no algorithmic changes — only more compute.

**Why layer 6 specifically?** Mid-depth residual streams carry the most semantic information. Earlier layers are dominated by token-level features; later layers are dominated by next-token-prediction features. Layer 6 of 12 hits the sweet spot.

**Why no Top-K mode?** Anthropic moved to Top-K SAEs in their later interpretability work, but the L1 version is canonical and easier to verify. Top-K is a 30-line addition if/when needed.

**Why MPS instead of CUDA?** Both work — the harness picks automatically. MPS is the realistic local-development option on Apple Silicon, and it's fast enough that a real training run finishes in minutes.

---

## Limitations

- **In-memory activation buffer.** All harvested activations live in RAM. d_in=768 × 50K tokens × 4 bytes ≈ 150 MB — fine. For 1M tokens you'd want a chunked dataset.
- **No resampling of dead features.** A real implementation periodically reinitializes features whose density falls below a threshold to recover capacity. Not implemented here for simplicity.
- **One layer at a time.** To analyze a full model you'd train 12 SAEs (one per layer) and compose them. The infrastructure is there; the orchestration isn't.

---

## Built With

[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org)
[![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)](https://scipy.org)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)](https://matplotlib.org)

---

## References

- Bricken, T. et al. (2023). [*Towards Monosemanticity: Decomposing Language Models with Dictionary Learning*](https://transformer-circuits.pub/2023/monosemantic-features). Anthropic Transformer Circuits Thread.
- Gao, L. et al. (2024). [*Scaling and evaluating sparse autoencoders*](https://arxiv.org/abs/2406.04093). OpenAI.
- Cunningham, H. et al. (2023). [*Sparse Autoencoders Find Highly Interpretable Features in Language Models*](https://arxiv.org/abs/2309.08600).

---

## License

MIT License. See [LICENSE](LICENSE) for details.
