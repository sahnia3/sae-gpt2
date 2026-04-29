"""End-to-end training entry point.

Pipeline:
  1. Load a corpus.
  2. Harvest GPT-2 layer-N residual activations.
  3. Train an SAE on those activations.
  4. Print top-activating tokens per feature for a sample of features.
  5. Save model + history + report to artifacts/.

Run:
    python -m scripts.run_train
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.analyze import feature_density, top_activations_per_feature
from src.data import load_corpus
from src.harvest import harvest_activations, load_activations, load_gpt2, save_activations
from src.sae import SAEConfig
from src.train import TrainConfig, train


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gpt2")
    p.add_argument("--layer", type=int, default=6)
    p.add_argument("--n_corpus", type=int, default=2000)
    p.add_argument("--max_tokens", type=int, default=50_000)
    p.add_argument("--seq_len", type=int, default=128)
    p.add_argument("--d_sae", type=int, default=4096)
    p.add_argument("--l1", type=float, default=2e-3)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--out", type=Path, default=Path("artifacts"))
    p.add_argument("--reuse_acts", action="store_true", help="Skip harvest if cache exists")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    acts_path = args.out / f"acts_layer{args.layer}.pt"

    print("[1/4] loading corpus...")
    texts = load_corpus(args.n_corpus)
    print(f"      {len(texts)} passages")

    print("[2/4] harvesting activations...")
    if args.reuse_acts and acts_path.exists():
        acts = load_activations(acts_path)
        coords = []  # not reused; analysis below would skip context
        print(f"      reused {acts.shape[0]} activations from {acts_path}")
    else:
        model, tokenizer, device = load_gpt2(args.model)
        acts, coords = harvest_activations(
            texts, model, tokenizer, device,
            layer=args.layer, seq_len=args.seq_len,
            max_tokens=args.max_tokens,
        )
        save_activations(acts, acts_path)
        print(f"      harvested {acts.shape[0]} activations, d_in={acts.shape[1]}")
        # Free the LM since SAE training doesn't need it.
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    print("[3/4] training SAE...")
    sae_cfg = SAEConfig(d_in=acts.shape[1], d_sae=args.d_sae, l1_coef=args.l1)
    train_cfg = TrainConfig(batch_size=args.batch_size, lr=args.lr, steps=args.steps)
    sae, history = train(acts, sae_cfg, train_cfg, out_dir=args.out)
    final = history[-1]
    print(
        f"      final: loss={final['loss']:.3f}  l0={final['l0']:.1f}  "
        f"var_explained={final['var_explained']:.3f}"
    )

    print("[4/4] feature analysis...")
    if coords:
        # Pick the 16 highest-density non-dead features for inspection.
        density = feature_density(sae, acts).cpu()
        # Active features only (density > 0.001 and < 0.5 — skip near-dead and always-on)
        valid = ((density > 0.001) & (density < 0.5)).nonzero(as_tuple=False).flatten()
        if valid.numel() == 0:
            valid = (density > 0).nonzero(as_tuple=False).flatten()
        order = density[valid].argsort(descending=True)
        chosen = valid[order[:16]].tolist()

        from transformers import GPT2TokenizerFast

        tokenizer = GPT2TokenizerFast.from_pretrained(args.model)
        examples = top_activations_per_feature(
            sae, acts, coords, texts, tokenizer,
            top_k=5, feature_subset=chosen, context_window=8,
        )

        report_path = args.out / "feature_report.txt"
        with report_path.open("w") as f:
            for fid in chosen:
                f.write(f"\n--- feature #{fid} (density={density[fid].item():.4f}) ---\n")
                for ex in examples[fid]:
                    f.write(f"  act={ex.activation:6.2f}  ...{ex.context}...\n")
        print(f"      wrote {report_path}")
    else:
        print("      (skipped: no coords available with --reuse_acts)")

    summary = {
        "final_metrics": final,
        "n_acts": int(acts.shape[0]),
        "d_in": int(acts.shape[1]),
        "d_sae": int(args.d_sae),
        "l1_coef": float(args.l1),
        "steps": int(args.steps),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"      summary -> {args.out/'summary.json'}")


if __name__ == "__main__":
    main()
