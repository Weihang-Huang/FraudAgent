"""Generate a canonical CardSim dataset for the FraudAgent benchmark.

CardSim is a Bayesian payment-card simulator from the Federal Reserve
(FEDS 2025-017).  It is statistical, not LLM-generated.  This script adds the
merchant metadata the agent's tools need and writes the canonical train/test
pair used by ``fraudagent.datasets``.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

from cardsim import Cardsim

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from fraudagent.cache import atomic_write_json, file_sha256


ONLINE_CATEGORIES = ["Digital Wallets", "Money Transfer", "Electronics"]
IN_PERSON_CATEGORIES = ["Grocery Stores", "Gas Stations", "Fast Food",
                        "Clothing Stores", "Department Stores", "Jewelry",
                        "Gambling"]


def _xy_to_lat_lon(x, y):
    return 40.0 + (np.asarray(y) - 50.0) / 111.0, -75.0 + (np.asarray(x) - 50.0) / 85.0


def _category(remote, payee_id):
    pool = ONLINE_CATEGORIES if int(remote) else IN_PERSON_CATEGORIES
    return pool[int(payee_id) % len(pool)]


def _manifest(path, params):
    files = {}
    for name in ("cardsimTrain.csv", "cardsimTest.csv"):
        p = os.path.join(path, name)
        df = pd.read_csv(p, usecols=["is_fraud"])
        files[name] = {"rows": int(len(df)), "frauds": int(df["is_fraud"].sum()),
                       "sha256": file_sha256(p)}
    return {"format": 1, "params": params, "files": files}


def generate(out, seed=7, payers=5000, days=540, start="2025-01-01",
             fraud_rate=0.005, fraud_threshold=0.003, payer_payee_factor=2,
             grid_size=200):
    import cardsim as cardsim_pkg
    dcpc = os.path.join(os.path.dirname(cardsim_pkg.__file__), "dcpc")
    sim = Cardsim(
        seed=seed, log_level="ERROR", dcpc_folder=dcpc,
        fraud_rate=fraud_rate, fraud_flag_threshold=fraud_threshold,
        payer_payee_factor=payer_payee_factor, grid_size=grid_size,
    )
    raw = sim.simulate(n_payers=payers, n_days=days, start_date=start)
    if raw is None or raw.empty:
        raise RuntimeError("CardSim returned no transactions")

    raw = raw[raw["credit_card"] == 1].copy()
    payers_df = sim.payers.set_index("payer_id")
    payees_df = sim.payees.set_index("payee_id")

    lat, lon = _xy_to_lat_lon(
        payers_df.loc[raw["payer_id"], "payer_x"].to_numpy(),
        payers_df.loc[raw["payer_id"], "payer_y"].to_numpy(),
    )
    mlat, mlon = _xy_to_lat_lon(
        payees_df.loc[raw["payee_id"], "payee_x"].to_numpy(),
        payees_df.loc[raw["payee_id"], "payee_y"].to_numpy(),
    )

    raw["date_time"] = pd.to_datetime(raw["date_time"])
    out_df = pd.DataFrame({
        "cc_num": raw["payer_id"].astype(int).to_numpy(),
        "unix_time": raw["date_time"].astype("int64").to_numpy() // 10**9,
        "amt": raw["amount"].astype(float).to_numpy(),
        "category": [_category(r, p) for r, p in zip(raw["remote"], raw["payee_id"])],
        "lat": lat,
        "long": lon,
        "merch_lat": mlat,
        "merch_long": mlon,
        "city_pop": 100000,
        "merchant": "M" + raw["payee_id"].astype(int).astype(str).to_numpy(),
        "trans_date_trans_time": raw["date_time"].astype(str).to_numpy(),
        "is_fraud": raw["fraud"].astype(int).to_numpy(),
        "trans_num": [f"cardsim_{i:08d}" for i in range(len(raw))],
        "dist_home_km": raw["distance"].astype(float).to_numpy(),
        "_row_id": np.arange(len(raw), dtype=np.int64),
    })
    out_df = out_df.sort_values(["cc_num", "unix_time", "_row_id"]).reset_index(drop=True)
    out_df["_row_id"] = np.arange(len(out_df), dtype=np.int64)

    train = out_df[out_df["trans_date_trans_time"] < "2025-12-01"]
    test = out_df[(out_df["trans_date_trans_time"] >= "2025-12-01") &
                  (out_df["trans_date_trans_time"] < "2026-07-01")]
    if train.empty or test.empty:
        raise RuntimeError("CardSim split produced an empty train or test file")

    params = {"seed": seed, "payers": payers, "days": days, "start": start,
              "fraud_rate": fraud_rate, "fraud_threshold": fraud_threshold,
              "payer_payee_factor": payer_payee_factor, "grid_size": grid_size}
    return train, test, params


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--payers", type=int, default=5000)
    ap.add_argument("--days", type=int, default=540)
    ap.add_argument("--start", default="2025-01-01")
    ap.add_argument("--fraud-rate", type=float, default=0.005)
    ap.add_argument("--fraud-threshold", type=float, default=0.003)
    ap.add_argument("--payer-payee-factor", type=int, default=2)
    ap.add_argument("--grid-size", type=int, default=200)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    out = os.path.abspath(args.out)
    manifest_path = os.path.join(out, "cardsim_manifest.json")
    params = {"seed": args.seed, "payers": args.payers, "days": args.days,
              "start": args.start, "fraud_rate": args.fraud_rate,
              "fraud_threshold": args.fraud_threshold,
              "payer_payee_factor": args.payer_payee_factor,
              "grid_size": args.grid_size}
    if os.path.exists(manifest_path) and not args.force:
        try:
            old = json.load(open(manifest_path, encoding="utf-8"))
            if old.get("params") == params and old == _manifest(out, params):
                print("CardSim output already complete and matches manifest")
                return
        except Exception:
            pass

    parent = os.path.dirname(out)
    os.makedirs(parent, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="cardsim_", dir=parent)
    try:
        train, test, params = generate(
            out=tmp, seed=args.seed, payers=args.payers, days=args.days,
            start=args.start, fraud_rate=args.fraud_rate,
            fraud_threshold=args.fraud_threshold,
            payer_payee_factor=args.payer_payee_factor, grid_size=args.grid_size,
        )
        train.to_csv(os.path.join(tmp, "cardsimTrain.csv"), index=False)
        test.to_csv(os.path.join(tmp, "cardsimTest.csv"), index=False)
        manifest = _manifest(tmp, params)
        atomic_write_json(os.path.join(tmp, "cardsim_manifest.json"), manifest)
        if os.path.exists(out):
            shutil.rmtree(out)
        os.replace(tmp, out)
        print(json.dumps({"out": out, "train": manifest["files"]["cardsimTrain.csv"],
                          "test": manifest["files"]["cardsimTest.csv"]}, indent=2))
    finally:
        if os.path.exists(tmp):
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
