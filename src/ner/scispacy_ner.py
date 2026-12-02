"""SciSpacy-based NER (optional). Generic biomedical entities are re-labelled using the lexicon."""

from __future__ import annotations

from ..schema import Entity
from ..utils import optional_import
from .lexicon import LEXICONS, normalize


class SciSpacyNER:
    def __init__(self, model: str = "en_core_sci_sm"):
        spacy = optional_import("spacy", "ner")
        self.nlp = spacy.load(model)

    def extract(self, text: str) -> list[Entity]:
        doc = self.nlp(text)
        out = []
        for ent in doc.ents:
            label = None
            for lab in ("DRUG", "POLYMER", "SURFACTANT", "METHOD"):
                canon = normalize(ent.text, lab)
                if canon in LEXICONS[lab]:
                    label = lab
                    break
            out.append(Entity(text=ent.text, label=label or f"SCI_{ent.label_}", start=ent.start_char,
                              end=ent.end_char, normalized=normalize(ent.text, label), source="scispacy"))
        return out
