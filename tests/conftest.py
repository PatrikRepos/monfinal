from __future__ import annotations

import pandas as pd
import pytest
from helpers import INTENTS, FakeModel, make_tokenizer


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "text": [
                "card not working",
                "my card declined",
                "transfer not received",
                "money not arrived",
                "verify identity",
                "need identity verification",
            ],
            "category": [
                INTENTS[0],
                INTENTS[0],
                INTENTS[1],
                INTENTS[1],
                INTENTS[2],
                INTENTS[2],
            ],
        }
    )


@pytest.fixture
def fake_model() -> FakeModel:
    return FakeModel()


@pytest.fixture
def fake_tokenizer():
    return make_tokenizer()
