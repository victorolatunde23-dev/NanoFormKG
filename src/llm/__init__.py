"""Open-weight LLM layer: provider-agnostic chat clients and the extractor / grounder / judge committee."""

from .clients import (
    AnthropicClient,
    ChatClient,
    LLMError,
    LLMFatalError,
    OllamaClient,
    OpenAICompatibleClient,
    TransformersClient,
    chat_json,
    make_client,
    parse_json_response,
)
from .committee import ExtractionCommittee, check_grounding
from .roles import ROLES, build_committee, build_role, build_roles

__all__ = [
    "ROLES",
    "AnthropicClient",
    "ChatClient",
    "ExtractionCommittee",
    "LLMError",
    "LLMFatalError",
    "OllamaClient",
    "OpenAICompatibleClient",
    "TransformersClient",
    "build_committee",
    "build_role",
    "build_roles",
    "chat_json",
    "check_grounding",
    "make_client",
    "parse_json_response",
]
