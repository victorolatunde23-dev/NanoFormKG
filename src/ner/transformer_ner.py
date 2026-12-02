"""BioBERT / PubMedBERT token-classification NER (optional).

The base checkpoints are not fine-tuned for formulation labels; pass a checkpoint fine-tuned on
DRUG/POLYMER/SURFACTANT/METHOD/PROPERTY tags (e.g. produced by ``train_token_classifier`` with
silver labels from ``RuleBasedNER``) for meaningful output.
"""

from __future__ import annotations

from ..schema import Entity
from ..utils import optional_import

LABELS = ["O", "B-DRUG", "I-DRUG", "B-POLYMER", "I-POLYMER", "B-SURFACTANT", "I-SURFACTANT",
          "B-METHOD", "I-METHOD", "B-PROPERTY", "I-PROPERTY", "B-PROCESS_VAR", "I-PROCESS_VAR"]


class TransformerNER:
    def __init__(self, model_name: str = "dmis-lab/biobert-base-cased-v1.2", device: int = -1):
        transformers = optional_import("transformers", "ner")
        self.pipe = transformers.pipeline("token-classification", model=model_name,
                                          aggregation_strategy="simple", device=device)

    def extract(self, text: str, max_chars: int = 2000) -> list[Entity]:
        out: list[Entity] = []
        for offset in range(0, len(text), max_chars):
            chunk = text[offset: offset + max_chars]
            for r in self.pipe(chunk):
                out.append(Entity(text=r["word"], label=r["entity_group"], start=offset + r["start"],
                                  end=offset + r["end"], score=float(r["score"]), source="transformer"))
        return out


def silver_bio_tags(text: str) -> list[tuple[str, str]]:
    """Whitespace-tokenised BIO tags from the rule-based NER, usable as silver training data."""
    from .rule_ner import RuleBasedNER

    ents = RuleBasedNER().extract(text)
    tokens, pos = [], 0
    for tok in text.split():
        start = text.index(tok, pos)
        end = start + len(tok)
        pos = end
        tag = "O"
        for e in ents:
            if start >= e.start and end <= e.end + 1:
                tag = ("B-" if start == e.start else "I-") + e.label
                break
        tokens.append((tok, tag))
    return tokens
