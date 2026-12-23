"""Stage 3: grounding verifier.  Pure code, no LLM.

An agent answer is accepted only if its cited evidence can be found, number for
number, in what the tools actually returned.  Anything else is escalated and the
scorer's own decision is used instead."""
import math

DECISIONS = {"approve", "challenge", "block"}


def _flat_results(tool_log, tool):
    for entry in tool_log:
        if entry["tool"] == tool and isinstance(entry["result"], dict):
            yield entry["result"]


def verify(final, tool_log, cfg):
    out = {"schema_ok": False, "n_evidence": 0, "n_supported": 0, "grounding": 0.0, "accepted": False}
    if not isinstance(final, dict):
        return out
    dec, conf, ev = final.get("decision"), final.get("confidence"), final.get("evidence")
    try:
        conf = float(conf)
    except (TypeError, ValueError):
        return out
    if dec not in DECISIONS or not (0.0 <= conf <= 1.0) or not isinstance(ev, list) \
            or not isinstance(final.get("rationale"), str):
        return out
    out["schema_ok"] = True
    supported = 0
    for item in ev:
        if not isinstance(item, dict):
            continue
        field_, val = item.get("field"), item.get("value")
        try:
            val = float(val)
        except (TypeError, ValueError):
            continue
        for res in _flat_results(tool_log, item.get("tool")):
            got = res.get(field_)
            if isinstance(got, (int, float)) and math.isclose(float(got), val, rel_tol=1e-3, abs_tol=1e-3):
                supported += 1
                break
    out["n_evidence"], out["n_supported"] = len(ev), supported
    out["grounding"] = supported / len(ev) if ev else 0.0
    out["accepted"] = supported >= cfg.min_supported and out["grounding"] >= cfg.min_grounding
    return out
