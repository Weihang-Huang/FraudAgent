"""Prepared-data cache for feature matrices, splits, scores and band edges."""
import json
import os
import shutil

import numpy as np
import pandas as pd

from .cache import atomic_write_json, file_sha256, object_sha256
from .datasets import file_fingerprint, load_dataset, make_splits
from .features import ENRICH_FEATURES, FEATURES, build_features
from .scorer import Scorer, best_single_threshold, choose_band


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
CACHE_ROOT = os.path.join(ROOT, "cache")
CACHE_FORMAT = 1


def _code_hash():
    parts = []
    base = os.path.dirname(__file__)
    for name in ("datasets.py", "features.py", "scorer.py", "config.py", "prepare.py",
                 "nn_scorer.py", "seq_scorer.py"):
        path = os.path.join(base, name)
        if os.path.exists(path):
            parts.append(file_sha256(path))
    return object_sha256(parts)


def _tuned_hash():
    path = os.environ.get("FA_TUNED")
    if path and os.path.exists(path):
        return file_sha256(path)
    return ""


def _key(spec, data_dir, cfg):
    return object_sha256({
        "cache_format": CACHE_FORMAT,
        "dataset": spec.name,
        "fold": spec.fold,
        "files": file_fingerprint(spec, data_dir),
        "split": spec.split,
        "extra_features": spec.extra_features,
        "code": _code_hash(),
        "scorer": cfg.scorer,
        "tuned": _tuned_hash(),
        "seed": cfg.seed,
        "block_precision": cfg.block_precision,
        "miss_tolerance": cfg.miss_tolerance,
        "band_budget": cfg.band_budget,
    })


def _paths(spec, data_dir, cfg):
    key = _key(spec, data_dir, cfg)
    path = os.path.join(CACHE_ROOT, f"{spec.name}_f{spec.fold}_{key[:12]}")
    return path, key


def _valid(path, key):
    try:
        man = json.load(open(os.path.join(path, "manifest.json"), encoding="utf-8"))
        if man.get("key") != key:
            return None
        df = pd.read_parquet(os.path.join(path, "features.parquet"))
        masks = np.load(os.path.join(path, "splits.npz"))
        p_all = np.load(os.path.join(path, "p_all.npy"))
        band = json.load(open(os.path.join(path, "band.json"), encoding="utf-8"))
        if len(df) != len(p_all):
            return None
        return (df, masks["train"], masks["val_cal"], masks["val_thr"], masks["test"],
                p_all, band["lo"], band["hi"], band["single_threshold"])
    except Exception:
        return None


def load_prepared(spec, data_dir, cfg):
    path, key = _paths(spec, data_dir, cfg)
    cached = _valid(path, key)
    if cached is not None:
        return cached

    raw = load_dataset(spec, data_dir)
    df = build_features(raw)
    train, val_cal, val_thr, test = make_splits(df, spec, cfg)
    feature_names = list(FEATURES) + list(spec.extra_features)
    feature_names += [f for f in ENRICH_FEATURES if f in df.columns and f not in feature_names]
    # raw amount and city population carry signal the log/derived versions lose
    for extra in ("amt", "city_pop"):
        if extra in df.columns and extra not in feature_names:
            feature_names.append(extra)
    scorer = Scorer(cfg.seed, cfg.scorer, features=feature_names).fit(df[train], df[val_cal])
    p_all = scorer.predict(df)
    y_all, amt_all = df["is_fraud"].to_numpy(), df["amt"].to_numpy()
    lo, hi = choose_band(p_all[val_thr], y_all[val_thr], amt_all[val_thr], cfg)
    t_single = best_single_threshold(p_all[val_thr], y_all[val_thr], amt_all[val_thr], cfg)

    tmp = path + ".tmp"
    if os.path.exists(tmp):
        shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    try:
        df.to_parquet(os.path.join(tmp, "features.parquet"), index=False)
        np.savez(os.path.join(tmp, "splits.npz"), train=train, val_cal=val_cal,
                 val_thr=val_thr, test=test)
        np.save(os.path.join(tmp, "p_all.npy"), p_all)
        atomic_write_json(os.path.join(tmp, "band.json"),
                          {"lo": float(lo), "hi": float(hi),
                           "single_threshold": float(t_single)})
        atomic_write_json(os.path.join(tmp, "manifest.json"), {
            "format": CACHE_FORMAT, "key": key, "dataset": spec.name,
            "fold": spec.fold, "rows": int(len(df)),
            "train_rows": int(train.sum()), "val_cal_rows": int(val_cal.sum()),
            "val_thr_rows": int(val_thr.sum()), "test_rows": int(test.sum()),
        })
        if os.path.exists(path):
            shutil.rmtree(path)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            shutil.rmtree(tmp, ignore_errors=True)
    return df, train, val_cal, val_thr, test, p_all, lo, hi, t_single
