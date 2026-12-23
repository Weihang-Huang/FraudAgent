"""Observed replay of the frozen routing bands on the Sparkov main test rows (Table 15).

The exact bands (beta=3%: lo=0.0536; beta=0.25%: lo=0.1275; hi=0.5488 in both cases)
select subsets of the executed band, so their replayed decisions apply the verifier (B5)
in the same way as the heuristic band.  Writes results/routing/replay_observed.json.

Usage: python scripts/routing_replay.py
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fraudagent.datasets import sparkov_random_splits  # noqa: E402

SPARKOV_PARQUET = os.environ.get("SPARKOV_PARQUET", os.path.join(ROOT, "data", "sparkov_enriched.parquet"))
Z = np.load(os.path.join(ROOT, "results", "routing", "scores_val_test.npz"))
P, Y, A = Z["p_test"], Z["y_test"], Z["amt_test"]
C_B, C_C, C_A = 10.0, 2.0, 0.05
T_EXEC = 0.09859154929577464
HI = 0.548833690899954
BANDS = {
    "heuristic_b5": 0.043478260869565216,
    "exact_beta3": 0.05357142857142857,
    "exact_beta025": 0.12745098039215685,
}

df = pd.read_parquet(SPARKOV_PARQUET,
                     columns=["cc_num", "is_fraud", "amt", "part"])
_, _, _, te = sparkov_random_splits(df, 7)
cards = df.loc[te, "cc_num"].to_numpy()
rows = df.index.to_numpy()[te]


def load_runs():
    runs = []
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "agent_full_band", "run*",
                                           "predictions.jsonl"))):
        d = {}
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            t = r.get("tools") or {}
            fin = t.get("final") or {}
            ver = t.get("verifier") or {}
            dec = fin.get("decision") if isinstance(fin, dict) else None
            if dec is None or not ver.get("accepted", False):
                dec = "block" if r["p"] >= T_EXEC else "approve"
            d[r["row"]] = dec
        runs.append(d)
    return runs


def replay(runs, lo):
    costs, decs = [], []
    for d in runs:
        cost = np.zeros(len(P))
        dec = np.empty(len(P), dtype=object)
        for i, row in enumerate(rows):
            p, y, a = P[i], int(Y[i]), A[i]
            if lo <= p < HI:
                dec[i] = d.get(row, "block")
                cost[i] += C_A
            else:
                dec[i] = "block" if p >= HI else "approve"
            if dec[i] == "approve" and y == 1:
                cost[i] += a
            elif y == 0 and dec[i] == "block":
                cost[i] += C_B
            elif y == 0 and dec[i] == "challenge":
                cost[i] += C_C
        costs.append(cost)
        decs.append(dec)
    return np.array(costs), decs


def metrics_dec(dec):
    flag = dec != "approve"
    tp = float((flag & (Y == 1)).sum())
    fp = float((flag & (Y == 0)).sum())
    fn = float(((~flag) & (Y == 1)).sum())
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(missed=float(A[(~flag) & (Y == 1)].sum()), precision=pr, recall=rc,
                f1=2 * pr * rc / max(pr + rc, 1e-12),
                awr=float(A[flag & (Y == 1)].sum() / A[Y == 1].sum()),
                false_blocks=int((flag & (Y == 0) & (dec == "block")).sum()),
                false_challenges=int((flag & (Y == 0) & (dec == "challenge")).sum()))


flag_ac = P * A > C_B * (1 - P)
base_cost = np.zeros(len(P))
base_cost[(~flag_ac) & (Y == 1)] = A[(~flag_ac) & (Y == 1)]
base_cost[flag_ac & (Y == 0)] = C_B


def bootstrap(pc, reps=1000, seed=7):
    uniq, inv = np.unique(cards, return_inverse=True)
    n = len(uniq)
    sp = np.zeros(n)
    np.add.at(sp, inv, pc)
    sb = np.zeros(n)
    np.add.at(sb, inv, base_cost)
    rng = np.random.default_rng(seed)
    diffs = np.array([sp[idx].sum() - sb[idx].sum()
                      for idx in (rng.integers(0, n, n) for _ in range(reps))])
    return dict(mean=float(diffs.mean()), lo=float(np.percentile(diffs, 2.5)),
                hi=float(np.percentile(diffs, 97.5)))


runs = load_runs()
out = {}
for name, lo in BANDS.items():
    costs, decs = replay(runs, lo)
    ms = [metrics_dec(d) for d in decs]
    mm = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
    tot = [float(c.sum()) for c in costs]
    out[name] = dict(
        lo=lo, hi=HI,
        costs_by_repeat=[round(t, 2) for t in tot],
        cost_mean=float(np.mean(tot)),
        cost_sd=float(np.std(tot, ddof=1)),
        referral_share=float(((P >= lo) & (P < HI)).mean()),
        metrics_mean=mm,
        bootstrap_vs_ac=bootstrap(costs.mean(axis=0)),
    )
    e = out[name]
    print(f"{name}: cost {e['cost_mean']:.0f} (repeats {e['costs_by_repeat']}, sd {e['cost_sd']:.0f})")
    print(f"   referral {e['referral_share']*100:.2f}%  fb {mm['false_blocks']:.1f} / fc {mm['false_challenges']:.1f}"
          f"  missed {mm['missed']:.0f}  f1 {mm['f1']:.3f}  awr {mm['awr']:.3f}"
          f"  diff vs AC {e['bootstrap_vs_ac']['mean']:.0f} [{e['bootstrap_vs_ac']['lo']:.0f}, {e['bootstrap_vs_ac']['hi']:.0f}]")

d = out["exact_beta3"]["costs_by_repeat"]
h = out["heuristic_b5"]["costs_by_repeat"]
print("exact-minus-heuristic per repeat:", [round(a - b, 1) for a, b in zip(d, h)],
      "mean", round(np.mean([a - b for a, b in zip(d, h)]), 1))

with open(os.path.join(ROOT, "results", "routing", "replay_observed.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print("wrote results/routing/replay_observed.json")
