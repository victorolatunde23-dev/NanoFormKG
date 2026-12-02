"""Skeleton Masked Formulation Model (BERT-style encoder over formulation tokens).

TODO (future work): scale up the corpus, add numeric-value regression heads, pre-train, then
fine-tune for property prediction and compare against the Stage 8 fusion models.
"""

from __future__ import annotations

import pandas as pd

from ..utils import optional_import
from .tokenizer import FormulationTokenizer, mask_tokens

torch = optional_import("torch", "ml")
nn = torch.nn


class MaskedFormulationModel(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128, nhead: int = 4, layers: int = 4, max_len: int = 32):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, nhead, 4 * d_model, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, ids):
        pos = torch.arange(ids.shape[1], device=ids.device)
        h = self.encoder(self.tok(ids) + self.pos(pos), src_key_padding_mask=ids.eq(0))
        return self.lm_head(h), h[:, 0]


def pretrain(df: pd.DataFrame, epochs: int = 10, max_len: int = 32, lr: float = 1e-3, seed: int = 0):
    """Minimal MFM pre-training loop. Returns (model, tokenizer, losses)."""
    torch.manual_seed(seed)
    tok = FormulationTokenizer().fit(df)
    encoded = [tok.encode(r, max_len) for r in df.to_dict("records")]
    model = MaskedFormulationModel(len(tok.vocab), max_len=max_len)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    losses = []
    for ep in range(epochs):
        pairs = [mask_tokens(e, tok.vocab, seed=seed * 1000 + ep * len(encoded) + i) for i, e in enumerate(encoded)]
        x = torch.tensor([p[0] for p in pairs])
        y = torch.tensor([p[1] for p in pairs])
        logits, _ = model(x)
        loss = nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    return model, tok, losses
