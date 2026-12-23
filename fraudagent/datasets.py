"""Dataset adapters for the Sparkov, FraudX SimS and CardSim benchmarks.

All adapters return the same canonical columns consumed by ``features.py`` and
``tools.py``.  The Sparkov path is deliberately byte-for-byte compatible with
the original loader so an existing run journal can be resumed.
"""
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .cache import file_sha256


CANONICAL_REQUIRED = [
    "cc_num", "unix_time", "amt", "category", "lat", "long",
    "merch_lat", "merch_long", "city_pop", "merchant",
    "trans_date_trans_time", "is_fraud", "trans_num",
]

FRAUDX_FOLDS = {
    1: {"train_end": "2024-01-13", "val_cal_end": "2024-01-16",
        "val_thr_end": "2024-01-19", "test_end": "2024-01-22"},
    2: {"train_end": "2024-01-16", "val_cal_end": "2024-01-19",
        "val_thr_end": "2024-01-22", "test_end": "2024-01-25"},
    3: {"train_end": "2024-01-19", "val_cal_end": "2024-01-22",
        "val_thr_end": "2024-01-25", "test_end": "2024-01-28"},
    4: {"train_end": "2024-01-22", "val_cal_end": "2024-01-25",
        "val_thr_end": "2024-01-28", "test_end": "2024-01-31"},
}

CARDSIM_SPLIT = {"train_end": "2025-10-01", "val_cal_end": "2025-11-01",
                 "val_thr_end": "2025-12-01", "test_end": "2026-07-01"}


@dataclass
class DatasetSpec:
    name: str
    files: list = field(default_factory=list)
    split: dict = field(default_factory=dict)
    fold: int = 0
    sort_tiebreaker: str = None
    legacy_fingerprint: bool = False
    extra_features: list = field(default_factory=list)


def spec_for(name, data_dir, fold=0):
    if name == "sparkov":
        return DatasetSpec(
            name="sparkov",
            files=[("fraudTrain.csv", "tv"), ("fraudTest.csv", "test")],
            split={"train_end": None},  # kept in Config for compatibility
            legacy_fingerprint=True,
        )
    if name == "fraudx":
        if fold not in FRAUDX_FOLDS:
            raise ValueError(f"FraudX fold must be one of {sorted(FRAUDX_FOLDS)}")
        return DatasetSpec(
            name="fraudx",
            files=[("FraudX_SimS.csv", "all")],
            split=FRAUDX_FOLDS[fold],
            fold=fold,
            sort_tiebreaker="_row_id",
            extra_features=["channel_code", "currency_code", "device_code",
                            "high_risk_mcc", "visit_count"],
        )
    if name == "cardsim":
        return DatasetSpec(
            name="cardsim",
            files=[("cardsimTrain.csv", "tv"), ("cardsimTest.csv", "test")],
            split=dict(CARDSIM_SPLIT),
            sort_tiebreaker="_row_id",
        )
    if name == "ulb":
        # European cardholders dataset (284,807 rows, 492 frauds, 0.17%).
        # PCA features V1..V28 are passed through as extra_features; there is no
        # card id, so per-card causal features are degenerate but harmless.
        return DatasetSpec(
            name="ulb",
            files=[("ulb/creditcard.csv", "all")],
            # Time is seconds from the first tx; the dataset spans exactly 48h.
            # Split: day 1 trains, day 2 is split into cal/thr/test 8h slices.
            split={"train_end": "1970-01-02", "val_cal_end": "1970-01-02 08:00:00",
                   "val_thr_end": "1970-01-02 16:00:00", "test_end": "1970-01-03 00:00:01"},
            sort_tiebreaker="_row_id",
            extra_features=[f"v{i}" for i in range(1, 29)] + ["log_amount"],
        )
    raise ValueError(f"unknown dataset: {name}")


def _load_sparkov(spec, data_dir):
    parts = []
    for name, tag in spec.files:
        d = pd.read_csv(os.path.join(data_dir, name))
        d = d.drop(columns=[c for c in d.columns if c.startswith("Unnamed")], errors="ignore")
        d["part"] = tag
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def _xy_to_lat_lon(x, y):
    # One synthetic grid unit is approximately one kilometre around 40N.
    return 40.0 + (y - 50.0) / 111.0, -75.0 + (x - 50.0) / 85.0


def _load_fraudx(spec, data_dir):
    path = os.path.join(data_dir, spec.files[0][0])
    d = pd.read_csv(path)
    ts = pd.to_datetime(d["TX_DATETIME"])
    lat, lon = _xy_to_lat_lon(d["x_client"].astype(float), d["y_client"].astype(float))
    mlat, mlon = _xy_to_lat_lon(d["x_merchant"].astype(float), d["y_merchant"].astype(float))
    out = pd.DataFrame({
        "cc_num": d["CLIENT_ID"].astype(int),
        "unix_time": ts.astype("int64") // 10**9,
        "amt": d["AMOUNT"].astype(float),
        "category": d["Category"].astype(str),
        "lat": lat,
        "long": lon,
        "merch_lat": mlat,
        "merch_long": mlon,
        "city_pop": 100000,
        "merchant": "M" + d["MERCHANT_ID"].astype(int).astype(str),
        "trans_date_trans_time": ts.astype(str),
        "is_fraud": d["is_fraud"].astype(int),
        "trans_num": [f"fraudx_{i:08d}" for i in range(len(d))],
        "dist_home_km": d["geo_distance"].astype(float),
        "channel_code": pd.factorize(d["channel"])[0],
        "currency_code": pd.factorize(d["currency"])[0],
        "device_code": pd.factorize(d["device_id"])[0],
        "high_risk_mcc": d["HighRiskMCC"].astype(int),
        "visit_count": d["visit_count"].astype(int),
        "_row_id": np.arange(len(d), dtype=np.int64),
        "part": "all",
    })
    return out


def _load_cardsim(spec, data_dir):
    parts = []
    for name, tag in spec.files:
        path = os.path.join(data_dir, name)
        d = pd.read_csv(path)
        d["part"] = tag
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    if "_row_id" not in df.columns:
        df["_row_id"] = np.arange(len(df), dtype=np.int64)
    return df


def _load_ulb(spec, data_dir):
    path = os.path.join(data_dir, spec.files[0][0])
    d = pd.read_csv(path)
    d["Class"] = d["Class"].astype(int)
    ts = pd.to_datetime(d["Time"], unit="s")
    out = pd.DataFrame({
        # one synthetic card: per-card features reduce to global recency; kept
        # so the canonical pipeline runs unchanged.
        "cc_num": np.ones(len(d), dtype=np.int64),
        "unix_time": (ts.astype("int64") // 10**9).to_numpy(),
        "amt": d["Amount"].astype(float).clip(lower=0.01),
        "category": "ulb",
        "lat": 0.0, "long": 0.0, "merch_lat": 0.0, "merch_long": 0.0,
        "city_pop": 1,
        "merchant": "ulb",
        "trans_date_trans_time": ts.astype(str),
        "is_fraud": d["Class"].to_numpy(),
        "trans_num": [f"ulb_{i:07d}" for i in range(len(d))],
        "dist_home_km": 0.0,
        "log_amount": np.log1p(d["Amount"].astype(float)).to_numpy(),
        "_row_id": np.arange(len(d), dtype=np.int64),
        "part": "all",
    })
    for i in range(1, 29):
        out[f"v{i}"] = d[f"V{i}"].astype(float).to_numpy()
    return out


def load_dataset(spec, data_dir):
    if spec.name == "sparkov":
        df = _load_sparkov(spec, data_dir)
    elif spec.name == "fraudx":
        df = _load_fraudx(spec, data_dir)
    elif spec.name == "cardsim":
        df = _load_cardsim(spec, data_dir)
    elif spec.name == "ulb":
        df = _load_ulb(spec, data_dir)
    else:
        raise ValueError(spec.name)
    validate_canonical(df, spec)
    return df


def validate_canonical(df, spec):
    missing = [c for c in CANONICAL_REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{spec.name}: missing canonical columns: {missing}")
    for col in CANONICAL_REQUIRED:
        if df[col].isna().any():
            raise ValueError(f"{spec.name}: null values in required column {col}")
    if not pd.api.types.is_numeric_dtype(df["amt"]) or (df["amt"] <= 0).any():
        raise ValueError(f"{spec.name}: amt must be positive and numeric")
    if not pd.api.types.is_numeric_dtype(df["is_fraud"]):
        raise ValueError(f"{spec.name}: is_fraud must be numeric")
    return df


def make_splits(df, spec, cfg):
    """Return train, val_cal, val_thr, test masks.

    Sparkov keeps the original split exactly.  The new datasets use explicit
    date boundaries from the spec.
    """
    if spec.name == "sparkov":
        ts = pd.to_datetime(df["trans_date_trans_time"])
        tv = df["part"] == "tv"
        train = (tv & (ts < pd.Timestamp(cfg.train_end))).to_numpy()
        val = (tv & (ts >= pd.Timestamp(cfg.train_end))).to_numpy()
        test = (df["part"] == "test").to_numpy()
        mid = df.loc[val, "unix_time"].median()
        val_cal = val & (df["unix_time"] < mid).to_numpy()
        val_thr = val & (df["unix_time"] >= mid).to_numpy()
        return train, val_cal, val_thr, test

    ts = pd.to_datetime(df["trans_date_trans_time"])
    s = spec.split
    train = (ts < pd.Timestamp(s["train_end"])).to_numpy()
    val_cal = ((ts >= pd.Timestamp(s["train_end"])) &
               (ts < pd.Timestamp(s["val_cal_end"]))).to_numpy()
    val_thr = ((ts >= pd.Timestamp(s["val_cal_end"])) &
               (ts < pd.Timestamp(s["val_thr_end"]))).to_numpy()
    test = ((ts >= pd.Timestamp(s["val_thr_end"])) &
            (ts < pd.Timestamp(s["test_end"]))).to_numpy()
    return train, val_cal, val_thr, test


def sparkov_random_splits(df, seed=7):
    """Exact main-benchmark 70/15/15 split for Sparkov.

    The test mask is the one used by the other methods: all rows (train and
    test files combined), stratified by fraud x source part, seed 7.  The
    validation block is split by card into calibration and threshold halves so
    no card contributes to both.
    """
    from sklearn.model_selection import GroupShuffleSplit, train_test_split

    strat = (df["is_fraud"].to_numpy().astype(int) * 2
             + (df["part"] == "test").to_numpy().astype(int))
    idx = np.arange(len(df))
    tr_idx, rest = train_test_split(idx, test_size=0.30, random_state=seed,
                                    stratify=strat)
    _rest2, te_idx = train_test_split(rest, test_size=0.5, random_state=seed,
                                      stratify=strat[rest])
    tr_idx2, va_idx = train_test_split(tr_idx, test_size=0.15, random_state=seed,
                                       stratify=strat[tr_idx])

    gss = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    cal_pos, thr_pos = next(gss.split(va_idx, groups=df["cc_num"].to_numpy()[va_idx]))
    val_cal_idx, val_thr_idx = va_idx[cal_pos], va_idx[thr_pos]

    def mask(ix):
        m = np.zeros(len(df), dtype=bool)
        m[ix] = True
        return m

    return mask(tr_idx2), mask(val_cal_idx), mask(val_thr_idx), mask(te_idx)


def sparkov_parquet_fingerprint(path):
    st = os.stat(path)
    return {os.path.basename(path): {"size": st.st_size,
                                     "mtime": int(st.st_mtime),
                                     "sha256": file_sha256(path)}}


def file_fingerprint(spec, data_dir):
    if spec.legacy_fingerprint:
        out = {}
        for name, _ in spec.files:
            path = os.path.join(data_dir, name)
            st = os.stat(path)
            out[name] = {"size": st.st_size, "mtime": int(st.st_mtime)}
        return out
    out = {}
    for name, _ in spec.files:
        path = os.path.join(data_dir, name)
        st = os.stat(path)
        out[name] = {"size": st.st_size, "mtime": int(st.st_mtime),
                     "sha256": file_sha256(path)}
    return out
