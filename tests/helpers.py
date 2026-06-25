"""Fake HF model + tokenizer so the tests run fast without a real model."""

from __future__ import annotations

from unittest.mock import MagicMock

import torch

SEQ_LEN = 4
HIDDEN_SIZE = 8
NUM_LABELS = 3
INTENTS = ["card_not_working", "transfer_not_received", "verify_identity"]


class FakeEncoding(dict):
    def __init__(self, batch_size: int = 1, seq_len: int = SEQ_LEN):
        super().__init__(
            input_ids=torch.ones(batch_size, seq_len, dtype=torch.long),
            attention_mask=torch.ones(batch_size, seq_len, dtype=torch.long),
        )

    def to(self, device):
        return self


class FakeModel:
    """Pretend transformer that returns fixed logits/hidden states for tests."""

    def __init__(self):
        self.config = type(
            "Cfg",
            (),
            {"id2label": {i: INTENTS[i] for i in range(NUM_LABELS)}},
        )()

    def __call__(
        self,
        input_ids=None,
        attention_mask=None,
        output_hidden_states: bool = False,
        **_kw,
    ):
        batch = input_ids.shape[0] if input_ids is not None else 1
        out = type("Out", (), {})()
        out.logits = torch.zeros(batch, NUM_LABELS)
        if output_hidden_states:
            out.hidden_states = [torch.ones(batch, SEQ_LEN, HIDDEN_SIZE)]
        return out

    def to(self, device):
        return self

    def eval(self):
        return self


def make_tokenizer(seq_len: int = SEQ_LEN):
    tok = MagicMock()

    def _call(texts, **_kw):
        n = len(texts) if isinstance(texts, list) else 1
        return FakeEncoding(batch_size=n, seq_len=seq_len)

    tok.side_effect = _call
    return tok
