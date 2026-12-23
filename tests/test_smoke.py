"""Run with:  python -m pytest -q   (or  python tests/test_smoke.py)"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fraudagent.config import Config
from fraudagent.features import build_features
from fraudagent.scorer import choose_band
from fraudagent.tools import CaseTools, FeatureStore
from fraudagent.verifier import verify


def _tiny():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from make_synthetic import make
    return make(20, "2019-01-01", 120, np.random.default_rng(3))


def test_tools_never_see_the_future():
    df = build_features(_tiny())
    store = FeatureStore(df, np.ones(len(df), bool))
    for i in np.random.default_rng(0).integers(0, len(df), 30):
        ct = CaseTools(store, int(i))
        assert (df["unix_time"].to_numpy()[ct.prior] <= df.iloc[i]["unix_time"]).all()
        assert (df["cc_num"].to_numpy()[ct.prior] == df.iloc[i]["cc_num"]).all()
        assert ct.call("velocity")["c24h"] <= ct.call("velocity")["c7d"]


def test_verifier_rejects_invented_numbers():
    cfg = Config()
    log = [{"tool": "geo_check", "result": {"speed_kmh": 812.4}}]
    good = {"decision": "block", "confidence": 0.9, "rationale": "x",
            "evidence": [{"tool": "geo_check", "field": "speed_kmh", "value": 812.4, "claim": "c"}]}
    bad = {**good, "evidence": [{"tool": "geo_check", "field": "speed_kmh", "value": 90.0, "claim": "c"}]}
    assert verify(good, log, cfg)["accepted"]
    assert not verify(bad, log, cfg)["accepted"]
    assert not verify({"decision": "maybe"}, log, cfg)["schema_ok"]


def test_band_handles_tied_scores():
    cfg = Config()
    y = np.r_[np.ones(50), np.zeros(950)]
    p = np.r_[np.full(50, 1.0), np.zeros(950)]          # perfectly separated, heavy ties
    lo, hi = choose_band(p, y, np.ones(1000), cfg)
    assert hi > 0.5


def test_end_to_end_mock():
    with tempfile.TemporaryDirectory() as d:
        subprocess.check_call([sys.executable, os.path.join(ROOT, "scripts", "make_synthetic.py"), d],
                              stdout=subprocess.DEVNULL)
        subprocess.check_call([sys.executable, "-m", "fraudagent.run_experiment", "--data-dir", d, "--out",
                               os.path.join(d, "run"), "--backend", "mock", "--bootstrap-reps", "20"],
                              cwd=ROOT, stdout=subprocess.DEVNULL)
        assert os.path.exists(os.path.join(d, "run", "results.json"))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
