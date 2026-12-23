"""Stage 2: the investigation agent (a ReAct-style loop with a strict JSON protocol)."""
import json
from dataclasses import dataclass, field

from .llm import parse_json
from .tools import RISK_TOOL_DOC, TOOL_DOC, CaseTools

SYSTEM_TOOLS = """You assist a bank's fraud analysts. You review ONE card transaction that an automated scorer could not decide.

Tools (all read-only, bound to this transaction and this card only):
{tool_lines}

Each turn, reply with exactly one JSON object and nothing else:
  {{"action": {{"tool": "<tool name>", "args": {{}}}}}}          to call a tool, or
  {{"final": {{"decision": "approve" | "challenge" | "block",
              "confidence": <number 0-1>,
              "evidence": [{{"tool": "...", "field": "...", "value": <number>, "claim": "..."}}],
              "rationale": "<two or three plain sentences for the analyst>"}}}}

Rules:
- Use at most {max_steps} tool calls. Call only what you need.
- Every evidence item must copy a numeric field and value exactly as a tool returned it. Do not invent or round values.
- The scorer's risk score is a prior, not a verdict. Decide from the evidence.
- "challenge" means ask the cardholder for step-up authentication; "block" means decline.
- If the evidence is thin, say so in the rationale and lower your confidence."""

SYSTEM_NO_TOOLS = """You assist a bank's fraud analysts. You review ONE card transaction that an automated scorer could not decide.
No tools are available. Reply with exactly one JSON object and nothing else:
  {"final": {"decision": "approve" | "challenge" | "block", "confidence": <number 0-1>, "evidence": [], "rationale": "<two or three plain sentences>"}}"""


SYSTEM_SUMMARY = """You assist a bank's fraud analysts. You review ONE card transaction that an automated scorer could not decide.
No tools are available; all relevant card history is already summarised for you.
Reply with exactly one JSON object and nothing else:
  {"final": {"decision": "approve" | "challenge" | "block", "confidence": <number 0-1>, "evidence": [], "rationale": "<two or three plain sentences>"}}"""


def serialise_case(row, p, show_score=True):
    merchant = str(row["merchant"])
    if merchant.startswith("fraud_"):
        merchant = merchant.removeprefix("fraud_")           # Sparkov prefixes merchants
    ts = str(row["trans_date_trans_time"])
    lines = ["Transaction under review",
             f"- time: {ts}",
             f"- merchant: {merchant} (category: {row['category']})",
             f"- amount: {row['amt']:.2f}",
             f"- merchant is {row['dist_home_km']:.1f} km from the cardholder's home address"]
    if show_score:
        lines.append(f"- automated scorer risk (calibrated probability of fraud): {p:.3f}")
    return "\n".join(lines)


def serialise_case_summary(row, p, show_score=True, merch_prev_n=None, card_merch=None):
    """One-shot digest: same facts as the tool set, pre-computed (cheap arm)."""
    merchant = str(row["merchant"])
    if merchant.startswith("fraud_"):
        merchant = merchant.removeprefix("fraud_")
    ts = str(row["trans_date_trans_time"])
    lines = ["Transaction under review",
             f"- time: {ts}",
             f"- merchant: {merchant} (category: {row['category']})",
             f"- amount: {row['amt']:.2f}",
             f"- merchant is {row['dist_home_km']:.1f} km from the cardholder's home address",
             f"- card activity: {int(row['c1h'])} tx in last 1h, {int(row['c6h'])} in 6h, "
             f"{int(row['c24h'])} in 24h, {int(row['c7d'])} in 7d",
             f"- amount vs this card's history: z-score {row['amt_z']:.2f} over {int(row['n_prev'])} prior tx",
             f"- previous tx: {row['dt_prev_h']:.1f} h earlier, {row['d_prev_km']:.1f} km away "
             f"(implied travel {row['speed_kmh']:.0f} km/h)"]
    if merch_prev_n is not None:
        lines.append(f"- merchant seen {int(merch_prev_n)} times before; "
                     f"this card used it {int(card_merch)} times")
    if show_score:
        lines.append(f"- automated scorer risk (calibrated probability of fraud): {p:.3f}")
    return "\n".join(lines)


@dataclass
class AgentResult:
    final: dict = None
    parse_ok: bool = False
    steps: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    tool_log: list = field(default_factory=list)
    transcript: list = field(default_factory=list)


def run_agent(backend, row, p, tools: CaseTools, cfg, use_tools=True, show_score=True,
              mode="tools"):
    """mode: 'tools' (ReAct loop), 'notools' (score-only) or 'summary' (feature digest)."""
    if mode == "summary":
        system = SYSTEM_SUMMARY
        content = serialise_case_summary(
            row, p, show_score,
            merch_prev_n=tools.s.merch_prev_n[tools.i] if tools is not None else None,
            card_merch=tools.s.card_merch_prev[tools.i] if tools is not None else None)
        limit = 0
    elif use_tools:
        doc = dict(TOOL_DOC)
        if tools is not None and getattr(tools.s, "risk_tools", False):
            doc.update(RISK_TOOL_DOC)
        system = SYSTEM_TOOLS.format(tool_lines="\n".join(f"- {k}: {v}" for k, v in doc.items()),
                                     max_steps=cfg.max_steps)
        content = serialise_case(row, p, show_score)
        limit = cfg.max_steps
    else:
        system = SYSTEM_NO_TOOLS
        content = serialise_case(row, p, show_score)
        limit = 0
    msgs = [{"role": "user", "content": content}]
    res = AgentResult()
    for turn in range(limit + 2):                       # +1 forced final, +1 slack for one repair
        r = backend.chat(system, msgs)
        res.tokens_in += r.tokens_in
        res.tokens_out += r.tokens_out
        msgs.append({"role": "assistant", "content": r.text})
        obj = parse_json(r.text)
        if isinstance(obj, dict) and "final" in obj:
            res.final, res.parse_ok = obj["final"], True
            break
        if isinstance(obj, dict) and "action" in obj and use_tools and mode == "tools" \
                and res.steps < limit:
            a = obj["action"] if isinstance(obj["action"], dict) else {}
            name = str(a.get("tool", ""))
            out = tools.call(name, a.get("args") or {})
            res.steps += 1
            msgs.append({"role": "user", "content": f"OBSERVATION from tool: {name}\n{json.dumps(out)}"})
            continue
        msgs.append({"role": "user", "content": "Give your final answer now as a single JSON object with a \"final\" key."})
    res.tool_log = tools.log if tools is not None else []
    res.transcript = msgs
    return res
