"""Tiny corpus loader. We need diverse text but not much of it for a demo SAE.

Default source: a small slice of WikiText-103 (already cached in HF datasets).
Falls back to a hardcoded sample if HF isn't reachable.
"""
from __future__ import annotations


SAMPLE_TEXTS = [
    # A handful of public-domain passages so the harvester can run offline.
    "The quick brown fox jumps over the lazy dog. The dog watched the fox carefully.",
    "Photosynthesis converts light energy into chemical energy stored in glucose.",
    "In computer science, a hash table is a data structure that maps keys to values.",
    "The Treaty of Westphalia in 1648 ended the Thirty Years' War in the Holy Roman Empire.",
    "Quantum mechanics describes the behavior of matter at the atomic and subatomic scale.",
    "Shakespeare's Hamlet opens on the battlements of Elsinore Castle, where a ghost appears.",
    "A binary search algorithm finds an element in a sorted array in O(log n) time.",
    "The mitochondria are organelles found in eukaryotic cells, often called the powerhouse.",
    "Neural networks learn representations of data through layers of nonlinear transformations.",
    "The French Revolution began in 1789 with the storming of the Bastille in Paris.",
    "Natural language processing combines linguistics and machine learning to analyze text.",
    "The Pythagorean theorem states that a^2 + b^2 = c^2 for a right-angled triangle.",
    "Charles Darwin proposed the theory of evolution by natural selection in On the Origin of Species.",
    "Distributed systems must handle network partitions, node failures, and concurrent writes.",
    "Jazz emerged in New Orleans in the late 19th century, blending African and European musical traditions.",
    "An operating system manages hardware resources and provides services to application programs.",
    "DNA is composed of two strands forming a double helix, held together by hydrogen bonds.",
    "Cryptography uses mathematical techniques to secure communication against adversaries.",
    "The Roman Empire reached its greatest extent under Emperor Trajan in the 2nd century AD.",
    "A relational database organizes data into tables with rows and columns linked by keys.",
]


def load_corpus(n: int = 4000) -> list[str]:
    """Return a list of text passages of length close to a paragraph each."""
    try:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")
        # Filter out empty/short rows.
        texts: list[str] = []
        for row in ds:
            t = (row["text"] or "").strip()
            if 80 <= len(t) <= 800:
                texts.append(t)
            if len(texts) >= n:
                break
        if texts:
            return texts
    except Exception:
        pass

    # Offline fallback: tile the sample list up to n.
    return (SAMPLE_TEXTS * ((n // len(SAMPLE_TEXTS)) + 1))[:n]
