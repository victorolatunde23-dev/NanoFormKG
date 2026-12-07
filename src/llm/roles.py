"""Build the three role clients (extractor, grounder, judge) from the ``llm`` config section."""

from __future__ import annotations

from .clients import ChatClient, make_client
from .committee import ExtractionCommittee

ROLES = ("extractor", "grounder", "judge")
ROLE_DESCRIPTIONS = {
    "extractor": "main LLM: reads the paper, proposes formulations with evidence quotes",
    "grounder": "evidence verifier: quotes the span supporting each fact, flags unsupported ones",
    "judge": "final decision: accept / revise / reject each formulation",
}


def role_spec(cfg, role: str) -> dict:
    spec = dict(cfg.get(f"llm.roles.{role}") or {})
    if not spec:
        raise ValueError(f"No llm.roles.{role} section in the config")
    if spec.get("provider", "ollama") == "ollama":
        spec.setdefault("host", cfg.get("llm.ollama_host") or "http://localhost:11434")
    return spec


def build_role(cfg, role: str) -> ChatClient:
    return make_client(role_spec(cfg, role))


def build_roles(cfg, roles=ROLES) -> dict[str, ChatClient]:
    return {r: build_role(cfg, r) for r in roles}


def build_committee(cfg) -> ExtractionCommittee:
    from ..ner.llm_extractor import LLMExtractor
    max_chars = cfg.get("llm.max_chars") or 60000
    extractor = LLMExtractor(build_role(cfg, "extractor"), max_chars=max_chars)
    use = cfg.get("llm.committee")
    use = True if use is None else bool(use)
    return ExtractionCommittee(extractor, build_role(cfg, "grounder") if use else None,
                               build_role(cfg, "judge") if use else None, max_chars)
