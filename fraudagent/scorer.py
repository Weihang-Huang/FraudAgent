"""Stage 1: calibrated gradient-boosted scorer and the routing band."""
import json
import os

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression

from .features import FEATURES


def tuned_params(kind):
    """Optuna parameters from work/tuned/*.json, selected with FA_TUNED."""
    path = os.environ.get("FA_TUNED")
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            return dict(json.load(fh).get("params", {}))
    except Exception:
        return {}


class Scorer:
    def __init__(self, seed=7, kind="hgb", features=None):
        self.features = list(features or FEATURES)
        self.kind = kind
        if kind == "rf":      # the model that won in our earlier random-split study
            self.model = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1,
                                                class_weight="balanced_subsample", random_state=seed)
        elif kind == "lgbm":
            import lightgbm as lgb
            cat_idx = [i for i, f in enumerate(self.features)
                       if f in ("category_code", "chan_x_cat", "hour_x_chan")]
            params = dict(
                n_estimators=600, learning_rate=0.05, num_leaves=63,
                min_child_samples=40, subsample=0.9, subsample_freq=1,
                colsample_bytree=0.8, class_weight="balanced",
                categorical_feature=cat_idx, random_state=seed, n_jobs=-1, verbose=-1)
            allowed = {"n_estimators", "learning_rate", "num_leaves", "min_child_samples",
                       "subsample", "colsample_bytree"}
            params.update({k: v for k, v in tuned_params(kind).items() if k in allowed})
            self.model = lgb.LGBMClassifier(**params)
        elif kind == "ftt":
            from .nn_scorer import FTScorer
            self.model = FTScorer(seed=seed, features=self.features)
        elif kind == "seq":
            from .seq_scorer import SeqScorer
            self.model = SeqScorer(seed=seed, features=self.features)
        elif kind == "catboost":
            from catboost import CatBoostClassifier
            cat_cols = [f for f in ("category_code", "chan_x_cat", "hour_x_chan") if f in self.features]
            self.model = CatBoostClassifier(
                iterations=800, learning_rate=0.06, depth=8,
                auto_class_weights="Balanced", cat_features=cat_cols,
                random_seed=seed, verbose=False, allow_writing_files=False, thread_count=-1)
        else:
            self.model = HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                class_weight="balanced", random_state=seed,
                categorical_features=[self.features.index("category_code")] if "category_code" in self.features else None)
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)

    def fit(self, train, val):
        if self.kind in ("ftt", "seq"):
            self.model.fit(train, val)          # FTScorer handles its own calibration
            return self
        self.model.fit(train[self.features], train["is_fraud"])
        raw = self.model.predict_proba(val[self.features])[:, 1]
        self.iso.fit(raw, val["is_fraud"])      # calibration on validation, not on training rows
        return self

    def predict(self, df):
        if self.kind in ("ftt", "seq"):
            return self.model.predict(df)
        return self.iso.predict(self.model.predict_proba(df[self.features])[:, 1])


def choose_band(p_val, y_val, amt_val, cfg):
    """Return (lo, hi).  p >= hi -> auto-block, p < lo -> auto-approve, otherwise agent.
    hi : smallest score with validation precision >= cfg.block_precision
    lo : largest score leaving <= cfg.miss_tolerance of validation fraud below it,
         raised if needed so that no more than cfg.band_budget of traffic is in the band."""
    order = np.argsort(-p_val)
    ps, ys = p_val[order], y_val[order]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    edge = np.r_[ps[1:] != ps[:-1], True]            # evaluate only at ends of tie groups
    ok = np.where(edge & (prec >= cfg.block_precision))[0]
    hi = ps[ok.max()] if len(ok) else 1.01
    fraud_scores = np.sort(p_val[y_val == 1])
    k = int(np.floor(cfg.miss_tolerance * len(fraud_scores)))
    lo = fraud_scores[k] if len(fraud_scores) else 0.0
    lo = min(lo, hi)
    in_band = (p_val >= lo) & (p_val < hi)
    if in_band.mean() > cfg.band_budget:
        cand = np.sort(p_val[p_val < hi])
        lo_budget = cand[max(0, len(cand) - int(cfg.band_budget * len(p_val)))] if len(cand) else lo
        lo = max(lo, lo_budget)
    return float(lo), float(hi)


def best_single_threshold(p_val, y_val, amt_val, cfg):
    """Cost-optimal single threshold for the scorer-only baseline (validation data)."""
    cand = np.unique(np.quantile(p_val, np.linspace(0.5, 0.9995, 400)))
    best, best_t = np.inf, 0.5
    for t in cand:
        flag = p_val >= t
        c = amt_val[(~flag) & (y_val == 1)].sum() + cfg.cost_false_block * ((flag) & (y_val == 0)).sum()
        if c < best:
            best, best_t = c, t
    return float(best_t)

