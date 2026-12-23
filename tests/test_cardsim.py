import os
import sys

import pytest

pytest.importorskip("cardsim")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from generate_cardsim import generate  # noqa: E402


def test_cardsim_generation_has_canonical_fields():
    train, test, params = generate(
        out="unused", seed=7, payers=50, days=540, start="2025-01-01",
        fraud_rate=0.005, fraud_threshold=0.003, payer_payee_factor=2,
        grid_size=200,
    )
    assert len(train) and len(test)
    required = {"cc_num", "unix_time", "amt", "category", "lat", "long",
                "merch_lat", "merch_long", "city_pop", "merchant",
                "trans_date_trans_time", "is_fraud", "trans_num",
                "dist_home_km", "_row_id"}
    assert required.issubset(train.columns)
    assert not train[list(required)].isna().any().any()
    assert train["trans_num"].is_unique
    assert test["trans_num"].is_unique
    assert params["seed"] == 7
