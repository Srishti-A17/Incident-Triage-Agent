"""Score the triage agent against the administrators' labels on 40 BGL cases.

Compared:
  rule            page if the window has any FATAL line (a naive alert rule)
  history_rule    page if, on average, the window's FATAL/ERROR patterns were
                  confirmed as real alerts in the past more than half the time
  one_shot        the model given the overview and top FATAL patterns in one
                  prompt, no tools, no follow-up questions
  agent           the tool-using agent without incident history
  agent_history   the same agent with the `history` tool (incident memory)
  workflow        the same tools called in a fixed order by code (overview, top
                  error patterns, history for each, nodes); the LLM reads the
                  evidence, decides and writes the incident ticket

Metrics: accuracy, precision, recall and F1 for "is this a real incident", and,
for real incidents, whether the agent named the node with the most alert lines.
"""
import json
import sys

import pandas as pd

from agent import HISTORY, MASK, ROOT, SYSTEM, LogWindow, parse_json, run_agent

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
CASES = pd.read_csv(ROOT / "data/cases.csv")


def llm():
    from llama_cpp import Llama
    return Llama(str(ROOT / "models/qwen2.5-3b-instruct-q4_k_m.gguf"), n_ctx=8192,
                 n_threads=2, verbose=False, seed=0)


def run_history():
    """Second run: the same agent with the incident-history tool."""
    model = llm()
    path = OUT / "runs_history.jsonl"
    done = {json.loads(l)["case_id"] for l in path.open()} if path.exists() else set()
    with path.open("a") as f:
        for c in CASES.itertuples():
            if c.case_id in done:
                continue
            verdict, trace = run_agent(model, LogWindow(ROOT / "data/cases" / f"{c.case_id}.log"), use_history=True)
            f.write(json.dumps(dict(case_id=c.case_id, agent=verdict, trace=trace)) + "\n")
            f.flush()


def run_workflow_cases():
    """Third run: fixed workflow (code calls the tools, the LLM decides and writes the ticket)."""
    from agent import run_workflow
    model = llm()
    path = OUT / "runs_workflow.jsonl"
    done = {json.loads(l)["case_id"] for l in path.open()} if path.exists() else set()
    with path.open("a") as f:
        for c in CASES.itertuples():
            if c.case_id in done:
                continue
            verdict, evidence = run_workflow(model, LogWindow(ROOT / "data/cases" / f"{c.case_id}.log"))
            f.write(json.dumps(dict(case_id=c.case_id, workflow=verdict, evidence=evidence)) + "\n")
            f.flush()


def history_rule(case_id: str) -> bool:
    log = LogWindow(ROOT / "data/cases" / f"{case_id}.log")
    loud = [r for r in log.rows if r["level"] in ("FATAL", "ERROR", "FAILURE", "SEVERE")]
    shares = []
    for msg in {MASK.sub("#", r["msg"])[:120] for r in loud}:
        h = HISTORY[(HISTORY.ts < log.rows[0]["ts"]) & (HISTORY.pattern == msg)]
        if len(h):
            shares.append(h.alert.mean())
    return bool(shares) and max(shares) > 0.5


def run():
    model = llm()
    path = OUT / "runs_no_history.jsonl"
    done = {json.loads(l)["case_id"] for l in path.open()} if path.exists() else set()
    with path.open("a") as f:
        for c in CASES.itertuples():
            if c.case_id in done:
                continue
            log = LogWindow(ROOT / "data/cases" / f"{c.case_id}.log")
            verdict, trace = run_agent(model, log)
            one = model.create_chat_completion([
                {"role": "system", "content": SYSTEM.split("Investigate with tools.")[0] +
                 'Reply with one JSON object: {"incident": true or false, "node": "...", "key_message": "..."}'},
                {"role": "user", "content": "OVERVIEW: " + json.dumps(log.overview()) +
                 "\nTOP FATAL PATTERNS: " + json.dumps(log.top_messages("FATAL", 8))}],
                max_tokens=150, temperature=0)["choices"][0]["message"]["content"]
            f.write(json.dumps(dict(case_id=c.case_id, agent=verdict, trace=trace,
                                    one_shot=parse_json(one) or {"raw": one},
                                    rule=any(r["level"] == "FATAL" for r in log.rows))) + "\n")
            f.flush()


def metrics(truth, pred):
    t, p = pd.Series(truth, dtype=bool), pd.Series(pred).fillna(False).astype(bool)
    tp, fp, fn = int((t & p).sum()), int((~t & p).sum()), int((t & ~p).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return dict(accuracy=round(float((t == p).mean()), 3), precision=round(prec, 3), recall=round(rec, 3),
                f1=round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0)


def as_bool(v):
    if isinstance(v, str):
        return v.strip().lower() in ("true", "yes")
    return bool(v) if v is not None else False


def report():
    runs = pd.DataFrame(map(json.loads, (OUT / "runs_no_history.jsonl").open())).merge(CASES, on="case_id")
    hist = pd.DataFrame(map(json.loads, (OUT / "runs_history.jsonl").open())).rename(
        columns={"agent": "agent_h", "trace": "trace_h"})
    runs = runs.merge(hist, on="case_id")
    wf = pd.DataFrame(map(json.loads, (OUT / "runs_workflow.jsonl").open()))[["case_id", "workflow"]]
    runs = runs.merge(wf, on="case_id")
    runs["workflow_incident"] = runs.workflow.map(lambda v: as_bool(v.get("incident")))
    runs["workflow_node_ok"] = [str(a.get("node", "")).strip() == n for a, n in zip(runs.workflow, runs.top_alert_node)]
    runs["agent_incident"] = runs.agent.map(lambda v: as_bool(v.get("incident")))
    runs["agent_h_incident"] = runs.agent_h.map(lambda v: as_bool(v.get("incident")))
    runs["agent_h_node_ok"] = [str(a.get("node", "")).strip() == n for a, n in zip(runs.agent_h, runs.top_alert_node)]
    runs["history_rule"] = runs.case_id.map(history_rule)
    runs["tool_calls_h"] = runs.trace_h.map(lambda t: sum("action" in s for s in t))
    runs["one_shot_incident"] = runs.one_shot.map(lambda v: as_bool(v.get("incident")))
    runs["agent_node_ok"] = [str(a.get("node", "")).strip() == n for a, n in zip(runs.agent, runs.top_alert_node)]
    runs["tool_calls"] = runs.trace.map(lambda t: sum("action" in s for s in t))
    inc = runs[runs.incident]
    summary = {
        "cases": len(runs),
        "rule_any_fatal": metrics(runs.incident, runs.rule),
        "one_shot_llm": metrics(runs.incident, runs.one_shot_incident),
        "history_rule": metrics(runs.incident, runs.history_rule),
        "agent_without_history": metrics(runs.incident, runs.agent_incident),
        "agent_with_history": metrics(runs.incident, runs.agent_h_incident),
        "workflow_with_history": metrics(runs.incident, runs.workflow_incident),
        "named_top_alert_node": {"agent_without_history": round(float(inc.agent_node_ok.mean()), 3),
                                 "agent_with_history": round(float(inc.agent_h_node_ok.mean()), 3),
                                 "workflow": round(float(inc.workflow_node_ok.mean()), 3)},
        "median_tool_calls": {"without_history": float(runs.tool_calls.median()),
                              "with_history": float(runs.tool_calls_h.median())},
        "history_tool_used_in_share_of_cases": round(float(runs.trace_h.map(
            lambda t: any(isinstance(s.get("action"), dict) and s["action"].get("tool") == "history" for s in t)).mean()), 3),
    }
    runs[["case_id", "incident", "alert_type", "top_alert_node", "rule", "history_rule", "one_shot_incident",
          "agent_incident", "agent_h_incident", "workflow_incident", "agent_node_ok", "agent_h_node_ok",
          "workflow_node_ok", "tool_calls", "tool_calls_h"]].to_csv(
        OUT / "case_results.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    {"run": run, "run_history": run_history, "run_workflow": run_workflow_cases, "report": report}[sys.argv[1]]()
