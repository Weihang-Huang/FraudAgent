"""End-to-end experiment:  python -m fraudagent.run_experiment --data-dir data --backend anthropic --out runs/r1

Every completed case is appended to ``<out>/predictions.jsonl`` and fsynced
before the worker moves on, so a crash or a provider quota stop loses at most
the cases that were in flight.  Re-running with the same ``--out`` resumes:
completed cases are reconstructed from the journal and never billed again.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import metrics as M
from .agent import AgentResult, run_agent
from .cache import CachedBackend, RunLock
from .config import Config
from .datasets import (file_fingerprint as dataset_fingerprint, spec_for,
                       sparkov_parquet_fingerprint, sparkov_random_splits)
from .features import build_features
from .journal import Journal, load_records, write_json_atomic
from .llm import SessionLimitError, get_backend
from .prepare import load_prepared
from .scorer import Scorer, best_single_threshold, choose_band
from .tools import CaseTools, FeatureStore
from .verifier import DECISIONS, verify

JOURNAL_FORMAT = 2


def load(data_dir):
    parts = []
    for name, tag in (("fraudTrain.csv", "tv"), ("fraudTest.csv", "test")):
        d = pd.read_csv(os.path.join(data_dir, name))
        d = d.drop(columns=[c for c in d.columns if c.startswith("Unnamed")], errors="ignore")
        d["part"] = tag
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def make_splits(df, cfg):
    ts = pd.to_datetime(df["trans_date_trans_time"])
    tv = df["part"] == "tv"
    train = (tv & (ts < pd.Timestamp(cfg.train_end))).to_numpy()
    val = (tv & (ts >= pd.Timestamp(cfg.train_end))).to_numpy()
    test = (df["part"] == "test").to_numpy()
    mid = df.loc[val, "unix_time"].median()
    val_cal = val & (df["unix_time"] < mid).to_numpy()   # calibrate the scorer here
    val_thr = val & (df["unix_time"] >= mid).to_numpy()  # choose thresholds here (later in time)
    return train, val_cal, val_thr, test


def best_f1_threshold(p_val, y_val):
    """Threshold maximising F1 on validation (reported alongside the cost-optimal one)."""
    best, best_t = -1.0, 0.5
    for t in np.unique(np.quantile(p_val, np.linspace(0.0, 0.999, 500))):
        _, _, f1 = M.prf(y_val, p_val >= t)
        if f1 > best:
            best, best_t = f1, t
    return float(best_t), float(best)


def actions_for(p, lo, hi, t_single, band_actions=None):
    a = np.where(p >= t_single, "block", "approve").astype(object)
    if band_actions is None:               # scorer-only
        return a
    a = np.where(p >= hi, "block", np.where(p < lo, "approve", a)).astype(object)
    for k, v in band_actions.items():
        a[k] = v
    return a


def case_keys(band_local, te_idx, df):
    raw = []
    for k in band_local:
        tn = df.iloc[te_idx[k]].get("trans_num")
        raw.append(str(tn) if tn is not None and str(tn) != "nan" else f"row:{int(te_idx[k])}")
    counts = Counter(raw)
    return [x if counts[x] == 1 else f"{x}#{int(te_idx[i])}" for i, x in enumerate(raw)]


def file_fingerprint(data_dir):
    out = {}
    for name in ("fraudTrain.csv", "fraudTest.csv"):
        path = os.path.join(data_dir, name)
        st = os.stat(path)
        out[name] = {"size": st.st_size, "mtime": int(st.st_mtime)}
    return out


def prompt_hash():
    from .agent import SYSTEM_NO_TOOLS, SYSTEM_SUMMARY, SYSTEM_TOOLS
    h = hashlib.sha256()
    for s in (SYSTEM_TOOLS, SYSTEM_NO_TOOLS, SYSTEM_SUMMARY):
        h.update(s.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()[:16]


def keys_hash(keys):
    h = hashlib.sha256()
    for k in sorted(keys):
        h.update(k.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()[:16]


def build_record(key, i, p, y, amt, out, seconds):
    def pack(res, ver):
        return {"final": res.final, "parse_ok": res.parse_ok, "steps": res.steps,
                "tokens_in": res.tokens_in, "tokens_out": res.tokens_out,
                "tool_log": res.tool_log, "transcript": res.transcript, "verifier": ver}

    return {"key": key, "row": int(i), "p": float(p), "label": int(y), "amt": float(amt),
            **{tag: pack(*out[tag]) for tag in out},
            "seconds": round(seconds, 2),
            "ts": datetime.now(timezone.utc).isoformat()}


def unpack(tag):
    r = AgentResult(final=tag.get("final"), parse_ok=bool(tag.get("parse_ok", False)),
                    steps=int(tag.get("steps", 0)), tokens_in=int(tag.get("tokens_in", 0)),
                    tokens_out=int(tag.get("tokens_out", 0)),
                    tool_log=tag.get("tool_log") or [], transcript=tag.get("transcript") or [])
    v = tag.get("verifier") or {"schema_ok": False, "n_evidence": 0, "n_supported": 0,
                                "grounding": 0.0, "accepted": False}
    return r, v


def archive(path):
    if os.path.exists(path):
        os.replace(path, f"{path}.old-{time.strftime('%Y%m%d-%H%M%S')}")


def start_heartbeat(interval=10):
    """Print a dot periodically so long silent phases are visible to wrappers."""
    if not os.environ.get("FA_HEARTBEAT"):
        return None
    import threading

    stop = threading.Event()

    def _beat():
        while not stop.wait(interval):
            print(".", flush=True)

    t = threading.Thread(target=_beat, daemon=True)
    t.start()
    return stop


def main(argv=None):
    heartbeat = start_heartbeat()
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--data-dir", required=True)
    ap_.add_argument("--out", required=True)
    ap_.add_argument("--dataset", default="sparkov", choices=["sparkov", "fraudx", "cardsim", "ulb"])
    ap_.add_argument("--fold", type=int, default=0, help="FraudX fold 1-4")
    ap_.add_argument("--sparkov-split", default="temporal", choices=["temporal", "random"],
                     help="Sparkov split protocol: temporal file boundary or the main random 70/15/15 split")
    ap_.add_argument("--sparkov-parquet", default=os.path.join("work", "sparkov_enriched.parquet"),
                     help="enriched Sparkov parquet used by --sparkov-split random")
    ap_.add_argument("--backend", default="mock",
                     choices=["mock", "anthropic", "openai", "ollama", "featherless"])
    ap_.add_argument("--model", default=None)
    ap_.add_argument("--workers", type=int, default=4)
    ap_.add_argument("--llm-concurrency", type=int, default=0,
                     help="max parallel provider requests in this process (0 = strict serialisation)")
    ap_.add_argument("--band-sample-seed", type=int, default=None,
                     help="deterministic band-case sampling across runs (hash-based)")
    ap_.add_argument("--arms", default="tools,notools",
                     help="comma list of agent arms: tools, notools, summary")
    ap_.add_argument("--risk-tools", action="store_true",
                     help="expose causal past-label merchant/device risk tools")
    ap_.add_argument("--max-tokens", type=int, default=None,
                     help="per-reply token cap for the provider (default 2500)")
    ap_.add_argument("--max-steps", type=int, default=None,
                     help="tool calls allowed per case (default 5)")
    ap_.add_argument("--max-agent-cases", type=int, default=0)
    ap_.add_argument("--max-new-cases", type=int, default=0,
                     help="stop gracefully after this many NEW cases in this launch (0 = no cap)")
    ap_.add_argument("--scorer", default="hgb", choices=["hgb", "rf", "lgbm", "catboost", "ftt", "seq"])
    ap_.add_argument("--hide-score", action="store_true", help="do not show the scorer probability to the LLM")
    ap_.add_argument("--cost-agent-call", type=float, default=None)
    ap_.add_argument("--price-in-per-1m", type=float, default=None,
                     help="provider input price per 1M tokens (optional; reports measured token cost)")
    ap_.add_argument("--price-out-per-1m", type=float, default=None,
                     help="provider output price per 1M tokens (optional; reports measured token cost)")
    ap_.add_argument("--bootstrap-reps", type=int, default=None)
    ap_.add_argument("--journal", default="predictions.jsonl")
    ap_.add_argument("--no-resume", action="store_true", help="archive the old journal and start fresh")
    ap_.add_argument("--progress-every", type=int, default=50)
    ap_.add_argument("--max-consecutive-errors", type=int, default=10,
                     help="abort after this many consecutive case errors (quota contention)")
    args = ap_.parse_args(argv)

    args.arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    bad = [a for a in args.arm_list if a not in ("tools", "notools", "summary")]
    if bad or not args.arm_list:
        print(f"ERROR: unknown arms {bad}; choose from tools,notools,summary", flush=True)
        sys.exit(3)


    cfg = Config(max_agent_cases=args.max_agent_cases, scorer=args.scorer)
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.cost_agent_call is not None:
        cfg.cost_agent_call = args.cost_agent_call
    if args.bootstrap_reps is not None:
        cfg.bootstrap_reps = args.bootstrap_reps
    os.makedirs(args.out, exist_ok=True)
    run_lock = RunLock(os.path.join(args.out, "run.lock"))
    try:
        run_lock.__enter__()
    except RuntimeError as exc:
        print(f"ERROR: {exc}", flush=True)
        sys.exit(5)
    rng = np.random.default_rng(cfg.seed)

    spec = spec_for(args.dataset, args.data_dir, args.fold)
    sparkov_random = args.dataset == "sparkov" and args.sparkov_split == "random"
    sparkov_fp = None
    if args.dataset == "sparkov":
        if sparkov_random:
            parquet = os.path.abspath(args.sparkov_parquet)
            if not os.path.exists(parquet):
                print(f"ERROR: Sparkov parquet not found: {parquet}", flush=True)
                sys.exit(3)
            df = pd.read_parquet(parquet)
            train, val_cal, val_thr, test = sparkov_random_splits(df, cfg.seed)
            sparkov_fp = sparkov_parquet_fingerprint(parquet)
        else:
            raw = load(args.data_dir)
            df = build_features(raw)
            train, val_cal, val_thr, test = make_splits(df, cfg)
            sparkov_fp = file_fingerprint(args.data_dir)
    else:
        df, train, val_cal, val_thr, test, p_all, lo, hi, t_single = load_prepared(
            spec, args.data_dir, cfg)
    print(f"dataset={args.dataset} fold={args.fold} "
          f"rows train={train.sum()} val_cal={val_cal.sum()} val_thr={val_thr.sum()} test={test.sum()}", flush=True)

    if args.dataset == "sparkov":
        from .features import ENRICH_FEATURES, FEATURES
        feats = list(FEATURES) + [f for f in ENRICH_FEATURES if f in df.columns]
        feats += [f for f in ("amt", "city_pop") if f in df.columns and f not in feats]
        scorer = Scorer(cfg.seed, cfg.scorer, features=feats).fit(df[train], df[val_cal])
        p_all = scorer.predict(df)
        y_all, amt_all = df["is_fraud"].to_numpy(), df["amt"].to_numpy()
        lo, hi = choose_band(p_all[val_thr], y_all[val_thr], amt_all[val_thr], cfg)
        t_single = best_single_threshold(p_all[val_thr], y_all[val_thr], amt_all[val_thr], cfg)
    y_all, amt_all = df["is_fraud"].to_numpy(), df["amt"].to_numpy()
    t_f1, f1_val = best_f1_threshold(p_all[val_thr], y_all[val_thr])
    print(f"band lo={lo:.4f} hi={hi:.4f} single threshold={t_single:.4f} "
          f"f1 threshold={t_f1:.4f} (val F1 {f1_val:.4f})", flush=True)

    te_idx = np.where(test)[0]
    p, y, amt = p_all[te_idx], y_all[te_idx], amt_all[te_idx]
    band_all = np.where((p >= lo) & (p < hi))[0]
    band_total = int(len(band_all))
    band_local = band_all
    if cfg.max_agent_cases and len(band_local) > cfg.max_agent_cases:
        if args.band_sample_seed is not None:
            # hash-based selection: the same cases are used by every model in a
            # model-selection pilot, independent of RNG state or dataset order
            def _h(i):
                tn = str(df.iloc[te_idx[i]].get("trans_num", f"row:{i}"))
                return hashlib.sha256(f"{args.band_sample_seed}:{tn}".encode()).hexdigest()
            chosen = sorted(band_local, key=_h)[:cfg.max_agent_cases]
            band_local = np.sort(np.asarray(chosen, dtype=int))
        else:
            band_local = np.sort(rng.choice(band_local, cfg.max_agent_cases, replace=False))
    print(f"test={len(te_idx)} fraud={int(y.sum())} "
          f"band_cases={len(band_local)} band_total={band_total}", flush=True)
    keys = case_keys(band_local, te_idx, df)
    keys_by_local = {int(k): key for k, key in zip(band_local, keys)}
    key_to_local = {key: int(k) for key, k in zip(keys, band_local)}
    backend = CachedBackend(
        get_backend(args.backend, args.model, cfg.temperature,
                    args.max_tokens or 2500),
        os.path.join(args.out, "llm_cache.jsonl"),
        serialise=args.backend != "mock",
        max_concurrency=(args.llm_concurrency if args.llm_concurrency > 1 else None),
    )
    store = FeatureStore(df, train, risk_tools=args.risk_tools)
    fingerprint = {
        "journal_format": JOURNAL_FORMAT,
        "backend": backend.name,
        "model": args.model,
        "temperature": cfg.temperature,
        "max_tokens": getattr(backend, "max_tokens", None),
        "hide_score": bool(args.hide_score),
        "band_sample_seed": args.band_sample_seed,
        "arms": list(args.arm_list),
        "risk_tools": bool(args.risk_tools),
        "prompt_hash": prompt_hash(),
        "config": {k: v for k, v in cfg.__dict__.items()
                   if k not in ("max_agent_cases", "bootstrap_reps", "tool_names",
                                "cost_false_block", "cost_false_challenge", "cost_agent_call")},
        "tool_names": list(cfg.tool_names),
        "data": {"files": (sparkov_fp if args.dataset == "sparkov"
                           else dataset_fingerprint(spec, args.data_dir)),
                 "train_rows": int(train.sum()), "val_cal_rows": int(val_cal.sum()),
                 "val_thr_rows": int(val_thr.sum()), "test_rows": int(test.sum())},
        "band": {"lo": lo, "hi": hi, "single_threshold": t_single,
                 "n_cases": int(len(band_local)), "keys_hash": keys_hash(keys)},
    }
    if args.dataset != "sparkov":
        fingerprint["dataset"] = args.dataset
        fingerprint["fold"] = args.fold
    if sparkov_random:
        fingerprint["sparkov_split"] = "random"

    jpath = os.path.join(args.out, args.journal)
    spath = os.path.join(args.out, "run_state.json")
    ppath = os.path.join(args.out, "progress.json")
    have_journal = os.path.exists(jpath) and os.path.getsize(jpath) > 0
    have_state = os.path.exists(spath)

    if args.no_resume:
        archive(jpath)
        archive(spath)
        have_journal = have_state = False
    elif have_journal or have_state:
        if not (have_journal and have_state):
            print("ERROR: journal/state mismatch in --out. Use --no-resume to start fresh.", flush=True)
            sys.exit(3)
        prev = json.load(open(spath, encoding="utf-8"))
        if prev.get("fingerprint") != fingerprint:
            print("ERROR: run configuration or data changed since this journal was created.", flush=True)
            print("       Refusing to mix predictions. Use a new --out or --no-resume.", flush=True)
            sys.exit(3)

    if not have_state:
        write_json_atomic(spath, {"fingerprint": fingerprint,
                                  "created_at": datetime.now(timezone.utc).isoformat()})
    journal = Journal(jpath)
    results = {}
    for rec in load_records(jpath):
        key = rec.get("key")
        k = key_to_local.get(key)
        if k is None or k in results:
            continue
        results[k] = {tag: unpack(rec[tag]) for tag in args.arm_list if tag in rec}
        results[k]["seconds"] = rec.get("seconds")
    print(f"journal: {len(results)} completed of {len(band_local)} band cases", flush=True)

    todo = [int(k) for k in band_local if int(k) not in results]
    if args.max_new_cases:
        todo = todo[:args.max_new_cases]
    print(f"this launch: {len(todo)} new cases", flush=True)

    def investigate(k):
        i = te_idx[k]
        row = df.iloc[i]
        t0 = time.time()
        out = {}
        for tag in args.arm_list:
            tools = CaseTools(store, i)
            r = run_agent(backend, row, p[k], tools, cfg, use_tools=(tag == "tools"),
                          show_score=not args.hide_score, mode=tag)
            out[tag] = (r, verify(r.final, r.tool_log, cfg) if r.parse_ok else
                        {"schema_ok": False, "n_evidence": 0, "n_supported": 0,
                         "grounding": 0.0, "accepted": False})
        journal.append(build_record(keys_by_local[int(k)], i, p[k], y[k], amt[k], out, time.time() - t0))
        return k, out

    stop_reason = None
    consecutive_errors = 0
    completed_this_launch = 0
    t_launch = time.time()

    def progress(extra=None):
        done = len(results)
        elapsed = max(time.time() - t_launch, 1e-9) / 60.0
        rate = completed_this_launch / elapsed if completed_this_launch else 0.0
        remaining = len(band_local) - done
        obj = {"updated": datetime.now(timezone.utc).isoformat(),
               "band_total": int(len(band_local)), "completed": int(done),
               "remaining": int(remaining), "this_launch": completed_this_launch,
               "rate_cases_per_min": round(rate, 2),
               "eta_min": round(remaining / rate, 1) if rate else None,
               "stop_reason": stop_reason, "errors_consecutive": consecutive_errors}
        if extra:
            obj.update(extra)
        write_json_atomic(ppath, obj)

    progress()
    ex = ThreadPoolExecutor(max_workers=max(1, args.workers))
    futures = {ex.submit(investigate, k): k for k in todo}
    print(f"submitted {len(futures)} cases to {args.workers} workers", flush=True)
    try:
        for fut in as_completed(futures):
            try:
                k, out = fut.result()
            except SessionLimitError as e:
                stop_reason = "session_limit"
                print(f"STOP: provider session usage limit: {e}", flush=True)
                for f in futures:
                    f.cancel()
                break
            except Exception as e:
                consecutive_errors += 1
                print(f"case error ({consecutive_errors} consecutive): {type(e).__name__}: {e}", flush=True)
                if consecutive_errors >= args.max_consecutive_errors:
                    stop_reason = "errors"
                    for f in futures:
                        f.cancel()
                    break
                continue
            results[int(k)] = out
            completed_this_launch += 1
            consecutive_errors = 0
            if args.progress_every and completed_this_launch % args.progress_every == 0:
                progress()
    finally:
        ex.shutdown(wait=True)
        journal.close()

    # cases that completed while we were shutting down are in the journal but not
    # yet in ``results``; pick them up so the partial report/metrics stay accurate
    for rec in load_records(jpath):
        k = key_to_local.get(rec.get("key"))
        if k is None or k in results:
            continue
        results[k] = {tag: unpack(rec[tag]) for tag in args.arm_list if tag in rec}
        results[k]["seconds"] = rec.get("seconds")

    progress()
    full = len(results) == len(band_local)
    if stop_reason is None and not full and args.max_new_cases:
        stop_reason = "max_new_cases"
    print(f"completed {len(results)}/{len(band_local)}; stop_reason={stop_reason}", flush=True)

    # ---- metrics -------------------------------------------------------------------
    def decision(r, v, need_accept):
        f = r.final
        if not (r.parse_ok and v["schema_ok"] and f.get("decision") in DECISIONS):
            return None
        if need_accept and not v["accepted"]:
            return None
        return f["decision"]

    fallback = {int(k): ("block" if p[k] >= t_single else "approve") for k in band_local}
    completed_positions = np.array([int(k) for k in band_local if int(k) in results], dtype=int)
    completed_mask = np.zeros(len(p), bool)
    completed_mask[completed_positions] = True

    sys_actions = {"scorer_only": actions_for(p, lo, hi, t_single),
                   "router_only": actions_for(p, lo, hi, t_single, fallback)}
    arm_systems = [("llm_no_tools", "notools", False),
                   ("agent_tools_raw", "tools", False),
                   ("agent_tools_verified", "tools", True),
                   ("llm_summary", "summary", False)]
    if args.risk_tools:
        arm_systems.append(("agent_tools_risk", "tools", False))
    for name, tag, need in arm_systems:
        if tag not in args.arm_list:
            continue
        ba = {}
        for k in band_local:
            entry = results.get(int(k))
            if entry is None:
                ba[int(k)] = fallback[int(k)]
                continue
            r, v = entry[tag]
            ba[int(k)] = decision(r, v, need) or fallback[int(k)]
        sys_actions[name] = actions_for(p, lo, hi, t_single, ba)

    # confidence-gated variants: accept the LLM only when it is confident
    # (threshold fixed a priori, no test-set tuning); otherwise keep the scorer.
    GATE = 0.75
    for base_name in list(sys_actions):
        if base_name in ("scorer_only", "router_only"):
            continue
        tag = {"llm_no_tools": "notools", "llm_summary": "summary",
               "agent_tools_raw": "tools", "agent_tools_verified": "tools",
               "agent_tools_risk": "tools"}.get(base_name)
        if tag is None:
            continue
        ba = {}
        for k in band_local:
            entry = results.get(int(k))
            if entry is None:
                ba[int(k)] = fallback[int(k)]
                continue
            r, v = entry[tag]
            conf = 0.0
            try:
                conf = float((r.final or {}).get("confidence", 0.0))
            except Exception:
                conf = 0.0
            if conf >= GATE:
                ba[int(k)] = decision(r, v, base_name == "agent_tools_verified") or fallback[int(k)]
            else:
                ba[int(k)] = fallback[int(k)]
        sys_actions[base_name + "_gated"] = actions_for(p, lo, hi, t_single, ba)

    n_calls = len(results)
    base_cost = M.total_cost(y, sys_actions["scorer_only"], amt, cfg)
    report = {"backend": backend.name,
              "dataset": args.dataset,
              "cost_prices": {"in_per_1m": args.price_in_per_1m,
                              "out_per_1m": args.price_out_per_1m},
              "fold": args.fold,
              "config": cfg.__dict__ | {"tool_names": list(cfg.tool_names)},
              "band": {"lo": lo, "hi": hi, "single_threshold": t_single,
                       "f1_threshold": t_f1, "val_f1_at_f1_threshold": f1_val,
                       "n_cases": int(len(band_local)),
                       "n_cases_total": int(band_total),
                       "share_of_test": float(band_total / len(p)),
                       "fraud_in_band": int(y[(p >= lo) & (p < hi)].sum())},
              "test": {"n": int(len(p)), "n_fraud": int(y.sum())},
              "scorer": {"ap": M.ap(y, p), "recall_at_p90": M.recall_at_precision(y, p, 0.9),
                         "ece": M.ece(y, p)},
              "partial": not full,
              "progress": {"band_total": int(len(band_local)), "completed": int(len(results)),
                           "remaining": int(len(band_local) - len(results)),
                           "stop_reason": stop_reason,
                           "completed_this_launch": completed_this_launch},
              "systems": {}}
    def arm_tag(name):
        return {"llm_no_tools": "notools", "llm_summary": "summary",
                "agent_tools_raw": "tools", "agent_tools_verified": "tools",
                "agent_tools_risk": "tools",
                "llm_no_tools_gated": "notools", "llm_summary_gated": "summary",
                "agent_tools_raw_gated": "tools", "agent_tools_verified_gated": "tools",
                "agent_tools_risk_gated": "tools"}.get(name)

    groups = df["cc_num"].to_numpy()[te_idx]
    for name, act in sys_actions.items():
        act = np.asarray(act)
        flag = act != "approve"
        pr, rc, f1 = M.prf(y, flag)
        uses_agent = name not in ("scorer_only", "router_only")
        calls = n_calls if uses_agent else 0
        cost = M.total_cost(y, act, amt, cfg, calls)
        score = p.copy()
        tag = arm_tag(name)
        if tag is not None:
            for k in band_local:
                entry = results.get(int(k))
                if entry is None or tag not in entry:
                    continue
                a_flag = act[k] != "approve"
                r, _ = entry[tag]
                try:
                    c = float(r.final.get("confidence", 0.5))
                except Exception:
                    c = 0.5
                c = min(max(c, 0.0), 1.0)
                score[k] = lo + (hi - lo) * (c if a_flag else 1 - c) * 0.999
        f1_fn = lambda ix, f=flag: M.prf(y[ix], f[ix])[2]
        cost_fn = lambda ix, a=act, u=uses_agent: M.total_cost(
            y[ix], a[ix], amt[ix], cfg, int(completed_mask[ix].sum()) * u)
        entry = {"precision": pr, "recall": rc, "f1": f1, "cost": cost,
                 "amount_recall": float(amt[(y == 1) & flag].sum() / max(amt[y == 1].sum(), 1e-9)),
                 "flag_rate": float(flag.mean()), "ap": M.ap(y, score), "agent_calls": calls,
                 "f1_ci": M.bootstrap(f1_fn, groups, cfg.bootstrap_reps, cfg.seed),
                 "cost_ci": M.bootstrap(cost_fn, groups, cfg.bootstrap_reps, cfg.seed),
                 "cost_saving_vs_scorer_only": base_cost - cost}
        token_in = token_out = 0
        if tag is not None:
            for k in band_local:
                item = results.get(int(k))
                if item is not None and tag in item:
                    rr, _vv = item[tag]
                    token_in += rr.tokens_in
                    token_out += rr.tokens_out
        entry["tokens_in_total"] = int(token_in)
        entry["tokens_out_total"] = int(token_out)
        entry["tokens_per_case"] = float((token_in + token_out) / max(n_calls, 1)) if uses_agent else 0.0
        if args.price_in_per_1m is not None and args.price_out_per_1m is not None:
            measured = (token_in / 1e6 * args.price_in_per_1m
                        + token_out / 1e6 * args.price_out_per_1m)
            entry["measured_token_cost"] = float(measured)
            if uses_agent:
                entry["cost_with_measured_tokens"] = float(
                    cost - cfg.cost_agent_call * calls + measured)
        if name != "scorer_only":
            b = sys_actions["scorer_only"]
            diff = lambda ix, a=act: (M.total_cost(y[ix], b[ix], amt[ix], cfg)
                                       - M.total_cost(y[ix], a[ix], amt[ix], cfg,
                                                      int(completed_mask[ix].sum())))
            entry["cost_saving_ci"] = M.bootstrap(diff, groups, cfg.bootstrap_reps, cfg.seed)
        if name == "scorer_only":
            # F1 at the threshold that maximises F1 on validation (the paper's
            # headline metric), reported next to the cost-optimal operating point.
            flag_f1 = p >= t_f1
            p1, r1, f1b = M.prf(y, flag_f1)
            entry["precision_f1_thr"] = p1
            entry["recall_f1_thr"] = r1
            entry["f1_at_f1_threshold"] = f1b
            entry["f1_threshold"] = t_f1
        if completed_mask.any():
            entry["band_f1"] = M.prf(y[completed_mask], flag[completed_mask])[2]
            entry["band_accuracy"] = float(((y[completed_mask] == 1) == flag[completed_mask]).mean())
        report["systems"][name] = entry

    report["llm_cache"] = backend.stats()

    if results:
        def diagnostics(tag):
            rs = [results[k][tag] for k in sorted(results) if tag in results[k]]
            if not rs:
                return None
            vs = [v for _, v in rs]
            tin = int(sum(r.tokens_in for r, _ in rs))
            tout = int(sum(r.tokens_out for r, _ in rs))
            return {
                "arm": tag,
                "cases": int(len(rs)),
                "schema_ok_rate": float(np.mean([v["schema_ok"] for v in vs])),
                "accept_rate": float(np.mean([v["accepted"] for v in vs])),
                "mean_grounding": float(np.mean([v["grounding"] for v in vs])),
                "mean_tool_calls": float(np.mean([r.steps for r, _ in rs])),
                "mean_tokens_in": float(np.mean([r.tokens_in for r, _ in rs])),
                "mean_tokens_out": float(np.mean([r.tokens_out for r, _ in rs])),
                "tokens_in_total": tin,
                "tokens_out_total": tout,
                "tokens_per_case": float((tin + tout) / max(len(rs), 1)),
                "tool_usage": pd.Series([e["tool"] for r, _ in rs
                                         for e in r.tool_log]).value_counts().to_dict(),
            }

        diag_tag = "tools" if "tools" in args.arm_list else args.arm_list[0]
        diag = diagnostics(diag_tag)
        if diag:
            report["agent_diagnostics"] = diag
        report["agent_diagnostics_by_arm"] = {}
        for tag in args.arm_list:
            d = diagnostics(tag)
            if d:
                report["agent_diagnostics_by_arm"][tag] = d

    out_name = "results.json" if full else "results_partial.json"
    with open(os.path.join(args.out, out_name), "w") as fh:
        json.dump(report, fh, indent=2, default=float)

    trace_tag = "tools" if "tools" in args.arm_list else args.arm_list[0]
    trace_name = "traces.jsonl" if full else "traces_partial.jsonl"
    with open(os.path.join(args.out, trace_name), "w") as fh:
        for k in sorted(results):
            if trace_tag not in results[k]:
                continue
            r, v = results[k][trace_tag]
            fh.write(json.dumps({"trans_num": df.iloc[te_idx[k]]["trans_num"],
                                 "key": keys_by_local[int(k)], "p": float(p[k]), "label": int(y[k]),
                                 "verifier": v, "transcript": r.transcript}) + "\n")

    if full and trace_tag in ("tools", "notools", "summary"):
        take = rng.choice(band_local, min(100, len(band_local)), replace=False) if len(band_local) else []
        rows = []
        for k in take:
            if trace_tag not in results[int(k)]:
                continue
            r, v = results[int(k)][trace_tag]
            f = r.final or {}
            rows.append({"row": int(te_idx[k]), "amt": float(amt[k]),
                         "category": df.iloc[te_idx[k]]["category"],
                         "scorer_p": float(p[k]), "agent_decision": f.get("decision"),
                         "agent_rationale": f.get("rationale"),
                         "evidence": json.dumps(f.get("evidence")),
                         "verifier_accepted": v["accepted"],
                         "analyst_decision_correct_Y_N": "", "rationale_useful_1to5": "",
                         "rationale_faithful_1to5": "", "label_hidden_until_rated": int(y[k])})
        pd.DataFrame(rows).to_csv(os.path.join(args.out, "audit_sample.csv"), index=False)
        print(json.dumps({k: {m: round(v[m], 4) for m in ("precision", "recall", "f1", "cost")}
                          for k, v in report["systems"].items()}, indent=1), flush=True)

    backend.close()
    run_lock.__exit__(None, None, None)
    if heartbeat is not None:
        heartbeat.set()

    if stop_reason == "session_limit":
        sys.exit(2)
    if stop_reason == "errors":
        sys.exit(4)


if __name__ == "__main__":
    main()




