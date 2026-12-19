"""On-call incident-triage agent for system logs.

The agent receives a 15-minute burst of FATAL/ERROR logs from the BGL
supercomputer and must decide, like an on-call engineer, whether it is a real
incident. It investigates with tools instead of reading thousands of lines:

  overview()                 counts by severity and component, nodes, time span
  top_messages(level, n)     most frequent message patterns (numbers masked)
  search(text, n)            example lines containing text
  nodes(text)                which nodes emit lines containing text
  history(text)              incident memory: how often this pattern appeared
                             earlier and what share admins confirmed as real alerts

It ends with a JSON verdict: incident yes/no, the most affected node, the key
message and a one-paragraph summary. Every step is logged for audit.
The model is Qwen2.5-3B-Instruct (4-bit GGUF) running locally via llama.cpp.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent
MASK = re.compile(r"0x[0-9a-fA-F]+|\b\d+\b")
try:  # incident history from earlier, labeled logs (see build_history.py)
    import pandas as _pd
    HISTORY = _pd.read_parquet(ROOT / "data/history.parquet")
except Exception:
    HISTORY = None


class LogWindow:
    def __init__(self, path: Path):
        self.rows = []
        for line in path.read_text(errors="replace").splitlines():
            p = line.split(" ", 8)
            if len(p) == 9:
                self.rows.append(dict(ts=int(p[0]), node=p[2], component=p[6], level=p[7], msg=p[8], raw=line))

    # ---- tools -------------------------------------------------------------
    def overview(self) -> dict:
        return {"lines": len(self.rows),
                "levels": dict(Counter(r["level"] for r in self.rows).most_common()),
                "components": dict(Counter(r["component"] for r in self.rows).most_common(6)),
                "distinct_nodes": len({r["node"] for r in self.rows}),
                "span_seconds": self.rows[-1]["ts"] - self.rows[0]["ts"] if self.rows else 0}

    def top_messages(self, level: str = "FATAL", n: int = 8) -> list:
        msgs = Counter(MASK.sub("#", r["msg"])[:120] for r in self.rows if not level or r["level"] == level)
        return [{"count": c, "pattern": m} for m, c in msgs.most_common(min(int(n), 12))]

    @staticmethod
    def _matcher(text: str):
        """Plain substring, or a pattern from top_messages where '#' stands for any number."""
        t = text.strip().lower()
        if "#" in t:
            rx = re.compile(".*?".join(re.escape(p) for p in t.split("#")))
            return lambda s: bool(rx.search(s.lower()))
        return lambda s: t in s.lower()

    def search(self, text: str, n: int = 5) -> list:
        match = self._matcher(text)
        hits = [r["raw"][:220] for r in self.rows if match(r["raw"])]
        return {"matches": len(hits), "examples": hits[:min(int(n), 8)]}

    def history(self, text: str) -> dict:
        """Past occurrences of matching patterns (before this window) and how admins labeled them."""
        if HISTORY is None:
            return {"error": "history not available"}
        match = self._matcher(text)
        start = self.rows[0]["ts"] if self.rows else 0
        past = HISTORY[HISTORY.ts < start]
        pats = [p for p in past.pattern.unique() if match(p)]
        hit = past[past.pattern.isin(pats)]
        if hit.empty:
            return {"past_occurrences": 0, "note": "no earlier lines match this text"}
        by = hit.groupby("pattern").alert.agg(["size", "mean"]).sort_values("size", ascending=False).head(3)
        return {"past_occurrences": int(len(hit)),
                "share_confirmed_as_real_alerts": round(float(hit.alert.mean()), 3),
                "alert_categories": hit[hit.alert].label.value_counts().head(3).to_dict(),
                "top_matching_patterns": [{"pattern": p, "seen": int(r["size"]), "share_real_alerts": round(float(r["mean"]), 3)}
                                          for p, r in by.iterrows()]}

    def nodes(self, text: str) -> dict:
        match = self._matcher(text)
        c = Counter(r["node"] for r in self.rows if match(r["msg"]) or match(r["raw"]))
        return {"nodes_matching": len(c), "top": [{"node": k, "lines": v} for k, v in c.most_common(5)]}


SYSTEM = """You are an on-call site reliability engineer triaging an alert burst from a
supercomputer's system logs (15 minutes of logs). Many FATAL messages are routine
noise; decide whether there is a REAL hardware or software incident that needs action.

Runbook: hardware or system faults (machine checks, memory, cache or TLB errors, storage or
network link failures, kernel panics, node or service crashes) are incidents. A failure
that only affects one user's job (for example a missing or invalid program image) is usually
not a system incident. Repeated identical messages are often one event, not many.

Investigate with tools, ONE tool call per turn. Each turn reply with exactly one JSON
object and nothing else. Available tools:
  overview      -> {"tool": "overview"}
  top_messages  -> {"tool": "top_messages", "level": "FATAL", "n": 8}
  search        -> {"tool": "search", "text": "<words copied from a log pattern>", "n": 5}
  nodes         -> {"tool": "nodes", "text": "<words copied from a log pattern>"}
  history       -> {"tool": "history", "text": "<a log pattern>"}  how often this pattern
                   appeared before and what share the admins confirmed as real alerts
Start with overview. Only use node ids and text that you have seen in tool results.
When ready (after at least 2 tool calls, at most 6), reply:
  {"final": {"incident": true or false, "node": "most affected node id or empty",
   "key_message": "the log pattern that drives your decision",
   "summary": "2-3 sentences for the incident ticket"}}"""


def parse_json(text: str) -> dict | None:
    """Return the FIRST JSON object in the reply (small models often emit several)."""
    start = text.find("{")
    while start != -1:
        try:
            obj, _ = json.JSONDecoder().raw_decode(text[start:])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            start = text.find("{", start + 1)
    return None



def run_agent(llm, log: LogWindow, max_steps: int = 9, use_history: bool = True) -> tuple[dict, list]:
    system = SYSTEM if use_history else "\n".join(l for l in SYSTEM.splitlines()
                                                   if "history" not in l and "appeared before" not in l)
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": "A new alert burst arrived. Investigate it."}]
    trace, tool_calls = [], 0
    for step in range(max_steps):
        out = llm.create_chat_completion(messages, max_tokens=220, temperature=0)
        reply = out["choices"][0]["message"]["content"].strip()
        action = parse_json(reply) or {}
        messages.append({"role": "assistant", "content": reply})
        if "final" in action and isinstance(action["final"], dict):
            final = action["final"]
            # Guardrails: verdicts need evidence, and the node must exist in the logs.
            if tool_calls < 2:
                problem = "You have not investigated yet. Call a tool first."
            elif final.get("node") and not any(r["node"] == str(final["node"]).strip() for r in log.rows):
                problem = f"Node {final['node']!r} does not appear in these logs. Use a node id from a tool result, or leave it empty."
            else:
                trace.append({"step": step, "final": final})
                return final, trace
            trace.append({"step": step, "rejected_final": final, "reason": problem})
            messages.append({"role": "user", "content": problem})
            continue
        tool_calls += 1
        tool = action.get("tool")
        try:
            if tool == "overview":
                result = log.overview()
            elif tool == "top_messages":
                result = log.top_messages(action.get("level", "FATAL"), action.get("n", 8))
            elif tool == "search":
                result = log.search(action.get("text", ""), action.get("n", 5))
            elif tool == "nodes":
                result = log.nodes(action.get("text", ""))
            elif tool == "history" and use_history:
                result = log.history(action.get("text", ""))
            else:
                result = {"error": "Reply with one JSON object: a tool call or a final verdict."}
        except Exception as e:  # tool errors go back to the model, as in production agents
            result = {"error": str(e)}
        trace.append({"step": step, "action": action or reply[:200], "result": result})
        note = " You must give your final verdict next." if tool_calls >= 6 or step >= max_steps - 2 else ""
        messages.append({"role": "user", "content": "TOOL RESULT: " + json.dumps(result)[:1800] + note})
    return {"incident": None, "node": "", "key_message": "", "summary": "agent did not finish"}, trace


WORKFLOW_SYSTEM = """You are an on-call site reliability engineer. You receive pre-collected evidence
about a 15-minute alert burst from a supercomputer's logs, including how often each error
pattern was confirmed as a REAL alert by administrators in the past. Decide whether this burst
is a real incident. Reply with one JSON object only:
{"incident": true or false, "node": "most affected node id from the evidence, or empty",
 "key_message": "the pattern that drives your decision",
 "summary": "2-3 sentences for the incident ticket"}"""


def run_workflow(llm, log: LogWindow) -> tuple[dict, dict]:
    """Structured workflow: the same tools, but called in a fixed order by code.

    1. overview  2. top error patterns  3. incident history for each pattern
    4. affected nodes for the pattern most often confirmed as a real alert
    5. the LLM reads this evidence and writes the verdict and ticket.
    """
    loud = [r for r in log.rows if r["level"] in ("FATAL", "ERROR", "FAILURE", "SEVERE")]
    patterns = Counter(MASK.sub("#", r["msg"])[:120] for r in loud).most_common(6)
    evidence = {"overview": log.overview(), "patterns": []}
    for pat, count in patterns:
        h = log.history(pat)
        evidence["patterns"].append({"pattern": pat, "count_in_window": count,
                                     "past_occurrences": h.get("past_occurrences", 0),
                                     "share_confirmed_as_real_alerts": h.get("share_confirmed_as_real_alerts")})
    known = [p for p in evidence["patterns"] if p["share_confirmed_as_real_alerts"] is not None]
    if known:
        top = max(known, key=lambda p: (p["share_confirmed_as_real_alerts"], p["count_in_window"]))
        evidence["nodes_for_" + top["pattern"][:60]] = log.nodes(top["pattern"])
    out = llm.create_chat_completion([{"role": "system", "content": WORKFLOW_SYSTEM},
                                      {"role": "user", "content": json.dumps(evidence)[:6000]}],
                                     max_tokens=220, temperature=0)
    verdict = parse_json(out["choices"][0]["message"]["content"]) or {"incident": None}
    return verdict, evidence
