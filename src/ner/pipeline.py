"""Combine NER backends and turn a paper into entities + candidate formulation records."""

from __future__ import annotations

from collections import Counter

from ..schema import Entity, Formulation, Paper
from ..utils import get_logger
from .rule_ner import RuleBasedNER, extract_property_values

log = get_logger(__name__)


def _is_fatal_api_error(exc: Exception) -> bool:
    """Errors every remaining paper would hit: server down, model missing, bad key, no credit."""
    from ..llm.clients import LLMFatalError
    if isinstance(exc, LLMFatalError):
        return True
    code = getattr(exc, "status_code", None)
    return code in (401, 403) or (code == 400 and "credit balance" in str(exc).lower())


class NERPipeline:
    def __init__(self, backends: list[str] | None = None, config=None, llm_complete_fn=None):
        self.backends = backends or ["rules"]
        self.rule = RuleBasedNER()
        self._extra = []
        self.llm = None
        for b in self.backends:
            if b == "scispacy":
                from .scispacy_ner import SciSpacyNER
                self._extra.append(SciSpacyNER(config.get("ner.scispacy_model") if config else "en_core_sci_sm"))
            elif b == "transformer":
                from .transformer_ner import TransformerNER
                self._extra.append(TransformerNER(config.get("ner.transformer_model") if config else
                                                  "dmis-lab/biobert-base-cased-v1.2"))
            elif b == "llm":
                from ..llm.committee import ExtractionCommittee
                from .llm_extractor import LLMExtractor
                if llm_complete_fn is not None or config is None:  # custom backend (tests, scripts)
                    if llm_complete_fn is None:
                        raise ValueError("The llm backend needs a config (llm.roles) or llm_complete_fn")
                    self.llm = ExtractionCommittee(LLMExtractor(complete_fn=llm_complete_fn))
                else:
                    from ..llm.roles import build_committee
                    self.llm = build_committee(config)

    def entities(self, text: str) -> list[Entity]:
        ents = self.rule.extract(text)
        for backend in self._extra:
            ents.extend(backend.extract(text))
        return ents

    def text_formulation(self, paper: Paper, ents: list[Entity]) -> Formulation | None:
        """Paper-level summary formulation from text: most-mentioned components + first reported values."""
        def top(label):
            c = Counter(e.normalized for e in ents if e.label == label and e.normalized)
            return c.most_common(1)[0][0] if c else None

        drug, polymer = top("DRUG"), top("POLYMER")
        if not (drug or polymer):
            return None
        text = " ".join([paper.abstract or "", paper.full_text or ""]) or paper.title
        vals = extract_property_values(text)
        first = {k: v[0] for k, v in vals.items()}
        return Formulation(formulation_id=f"{paper.paper_id}_text_0", paper_id=paper.paper_id,
                           drug=drug, polymer=polymer, surfactant=top("SURFACTANT"), method=top("METHOD"),
                           size_nm=first.get("size_nm"), pdi=first.get("pdi"), zeta_mv=first.get("zeta_mv"),
                           ee_pct=first.get("ee_pct"), drug_loading_pct=first.get("drug_loading_pct"),
                           sonication_time_min=first.get("sonication_time_min"), ph=first.get("ph"),
                           temperature_c=first.get("temperature_c"),
                           mixing_rate_rpm=first.get("mixing_rate_rpm"), source="text")

    def process_paper(self, paper: Paper, tables_text: str = "", llm_cache: dict | None = None) -> dict:
        """Entities + formulations for one paper.

        ``tables_text`` (the paper's tables as CSV with captions) is given to the LLM right after the
        abstract, so table values survive truncation of long papers. ``llm_cache`` maps paper_id to
        previously extracted LLM formulations; cached papers are not sent to the API again.
        """
        text = "\n".join(filter(None, [paper.title, paper.abstract, paper.full_text]))
        ents = self.entities(text)
        forms: list[Formulation] = []
        audit: list[dict] = []
        if self.llm is not None and llm_cache is not None and paper.paper_id in llm_cache:
            forms = [Formulation.from_dict(d) for d in llm_cache[paper.paper_id]]
        elif self.llm is not None:
            llm_text = "\n\n".join(filter(None, [paper.title, paper.abstract,
                                                 f"TABLES:\n{tables_text}" if tables_text else "",
                                                 paper.full_text]))
            try:
                final, audit = self.llm.extract(llm_text, paper_id=paper.paper_id, tables_text=tables_text)
                forms.extend(final)
                if llm_cache is not None:
                    llm_cache[paper.paper_id] = [f.to_dict() for f in forms]
            except Exception as exc:  # keep the pipeline running on per-paper LLM failures...
                if _is_fatal_api_error(exc):
                    raise  # ...but stop at once on bad credentials: every other paper would fail too
                log.warning("LLM extraction failed for %s: %s", paper.paper_id, exc)
        if not forms:
            f = self.text_formulation(paper, ents)
            if f:
                forms.append(f)
        return {"paper_id": paper.paper_id,
                "entities": [e.to_dict() for e in ents],
                "formulations": [f.to_dict() for f in forms],
                "llm_audit": audit}
