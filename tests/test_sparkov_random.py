import os

import numpy as np
import pandas as pd
import pytest

from fraudagent.datasets import sparkov_parquet_fingerprint, sparkov_random_splits


def _toy(n=4000, cards=200, seed=7):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "cc_num": rng.integers(1, cards + 1, n),
        "is_fraud": (rng.random(n) < 0.03).astype(int),
        "part": np.where(rng.random(n) < 0.7, "tv", "test"),
    })


def test_sparkov_random_split_is_disjoint_and_reproducible():
    df = _toy()
    a = sparkov_random_splits(df, seed=7)
    b = sparkov_random_splits(df, seed=7)
    for ma, mb in zip(a, b):
        np.testing.assert_array_equal(ma, mb)

    train, val_cal, val_thr, test = a
    assert not (train & val_cal).any()
    assert not (train & val_thr).any()
    assert not (train & test).any()
    assert not (val_cal & val_thr).any()
    assert not (val_cal & test).any()
    assert not (val_thr & test).any()

    # validation halves are card-disjoint
    assert not set(df.loc[val_cal, "cc_num"]).intersection(set(df.loc[val_thr, "cc_num"]))


def test_sparkov_random_split_matches_main_benchmark_counts():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    path = os.path.join(root, "work", "sparkov_enriched.parquet")
    if not os.path.exists(path):
        pytest.skip("sparkov_enriched.parquet not available")
    if not os.environ.get("FA_SLOW"):
        pytest.skip("set FA_SLOW=1 to check the full Sparkov parquet")
    df = pd.read_parquet(path, columns=["cc_num", "is_fraud", "part"])
    train, val_cal, val_thr, test = sparkov_random_splits(df, seed=7)
    assert int(test.sum()) == 277_860
    assert int(df.loc[test, "is_fraud"].sum()) == 1_448


def test_sparkov_parquet_fingerprint(tmp_path):
    path = tmp_path / "sparkov_enriched.parquet"
    pd.DataFrame({"a": [1, 2]}).to_parquet(path, index=False)
    fp = sparkov_parquet_fingerprint(str(path))
    assert list(fp) == ["sparkov_enriched.parquet"]
    assert len(fp["sparkov_enriched.parquet"]["sha256"]) == 64
