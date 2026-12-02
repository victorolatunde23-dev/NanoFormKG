"""Stage 11 (future extension): formulation foundation model with Masked Formulation Modeling.

This is a skeleton: the tokenizer and masking are complete and tested; the model and training loop
are a minimal starting point to be scaled up once enough formulations have been extracted.
"""

from .tokenizer import FormulationTokenizer, mask_tokens

__all__ = ["FormulationTokenizer", "mask_tokens"]
