import os

import pandas as pd

from fraudagent.config import Config
from fraudagent.datasets import load_dataset, make_splits, spec_for
from fraudagent.features import build_features


def _write_fraudx(path):
    rows = []
    for i in range(40):
        day = 1 + i % 30
        rows.append({
            "CLIENT_ID": i % 5,
            "TX_DATETIME": f"2024-01-{day:02d} 12:{i % 60:02d}:00",
            "AMOUNT": 10.0 + i,
            "MERCHANT_ID": i % 7,
            "MCC": 5411,
            "Category": "Grocery Stores",
            "x_client": 10.0 + i,
            "y_client": 20.0 + i,
            "x_merchant": 30.0 + i,
            "y_merchant": 40.0 + i,
            "geo_distance": 1.0 + i,
            "is_fraud": int(i % 11 == 0),
            "channel": ["POS", "Mobile", "Web"][i % 3],
            "currency": ["USD", "EUR", "GBP"][i % 3],
            "device_id": f"dev_{i % 5}",
            "HighRiskMCC": bool(i % 2),
            "visit_count": 1 + (i % 5),
        })
    pd.DataFrame(rows).to_csv(path, index=False)


def test_fraudx_adapter_and_splits(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _write_fraudx(data / "FraudX_SimS.csv")

    spec = spec_for("fraudx", str(data), fold=1)
    raw = load_dataset(spec, str(data))
    assert len(raw) == 40
    assert raw["cc_num"].dtype.kind in "iu"
    assert raw["trans_num"].is_unique
    assert raw["_row_id"].is_monotonic_increasing
    assert raw["dist_home_km"].notna().all()

    feat = build_features(raw)
    assert "dist_home_km" in feat.columns
    assert "age" not in feat.columns
    train, cal, thr, test = make_splits(feat, spec, Config())
    assert train.any() and cal.any() and thr.any() and test.any()


def test_fraudx_fingerprint_has_hashes(tmp_path):
    from fraudagent.datasets import file_fingerprint
    data = tmp_path / "data"
    data.mkdir()
    _write_fraudx(data / "FraudX_SimS.csv")
    spec = spec_for("fraudx", str(data), fold=1)
    fp = file_fingerprint(spec, str(data))
    assert "sha256" in fp["FraudX_SimS.csv"]
    assert len(fp["FraudX_SimS.csv"]["sha256"]) == 64


def test_sparkov_adapter_keeps_legacy_fingerprint(tmp_path):
    from fraudagent.datasets import file_fingerprint
    for name in ("fraudTrain.csv", "fraudTest.csv"):
        pd.DataFrame({"a": [1]}).to_csv(tmp_path / name, index=False)
    spec = spec_for("sparkov", str(tmp_path))
    fp = file_fingerprint(spec, str(tmp_path))
    assert set(fp) == {"fraudTrain.csv", "fraudTest.csv"}
    assert "sha256" not in fp["fraudTrain.csv"]
