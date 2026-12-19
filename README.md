# Incident-triage agent for system logs: who should decide whether to page?

An on-call engineer gets paged by a burst of FATAL errors. Is it a real incident, or noise? I built an LLM agent that investigates log bursts with tools, then measured it honestly against simple baselines on real, labeled production logs. The main finding is a design decision: **let code ground the paging decision in incident history, and use the LLM to investigate and write the ticket.**

![Results](figures/results.png)

## Data

[Loghub](https://github.com/logpai/loghub) **BGL**: 4.7 million log lines from the Blue Gene/L supercomputer at Lawrence Livermore National Laboratory. System administrators labeled every line as normal or as an alert in a specific category (for example `KERNDTLB` or `KERNMC`). Severity alone is misleading: 462,827 FATAL lines are labeled normal, against 332,188 FATAL lines that are real alerts.

**Test cases (`prepare.py`):** 40 fifteen-minute windows with at least 20 FATAL, ERROR, FAILURE or SEVERE lines, the kind of burst that pages someone. 20 contain real alerts and 20 are hard negatives (loud but alert-free), sampled with a fixed seed. The agent never sees the labels.

## Systems compared

| System | How it decides |
|---|---|
| Naive rule | Page if the window has any FATAL line |
| One-shot LLM | Qwen2.5-3B reads a summary and the top FATAL patterns in one prompt |
| LLM agent | Calls tools (`overview`, `top_messages`, `search`, `nodes`) for up to 6 steps, then returns a JSON verdict. Guardrails reject verdicts given before any investigation, and node ids that don't appear in the logs |
| LLM agent + history | The same agent plus a `history` tool: how often this pattern appeared before, and what share the admins confirmed as real alerts |
| Fixed workflow | Code calls the same tools in a fixed order and the LLM reads the evidence and decides |
| History lookup | Code only: page if a pattern in the window was confirmed as a real alert more than half the time in the past |

The incident history (`build_history.py`) holds 876,390 earlier FATAL, ERROR, FAILURE and SEVERE lines. It excludes every line from the 40 test windows, and each lookup counts only occurrences before the window being triaged, so nothing leaks from the future.

## Results (40 cases: 20 real incidents, 20 noise)

| System | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Naive rule (any FATAL) | 72.5% | 0.65 | 1.00 | 0.78 |
| One-shot LLM | 35.0% | 0.00 | 0.00 | 0.00 |
| LLM agent with log tools | 40.0% | 0.43 | 0.60 | 0.50 |
| LLM agent + history tool | 57.5% | 0.54 | 1.00 | 0.70 |
| Fixed workflow, LLM decides | 50.0% | 0.50 | 1.00 | 0.67 |
| **History lookup (code)** | **100%** | **1.00** | **1.00** | **1.00** |

Naming the node with the most alert lines (20 real incidents): agent 25%, agent + history 45%, fixed workflow 70%.

## What I learned

1. **A small LLM shouldn't make the paging decision.** Every LLM variant paged on almost everything loud, so its precision stayed at 0.43–0.54 even with tools. It was worse than a one-line rule.
2. **Tools only help if the agent uses them.** Given the history tool, the agent called it in only 2 of 40 cases. Even so, accuracy rose from 40.0% to 57.5% and node accuracy from 25% to 45%.
3. **The grounding data is the real asset.** A code-only lookup against the administrators' past labels classified all 40 cases correctly. In BGL, the alert labels follow message patterns closely, which makes history especially strong here. That's a caveat on the 100%, and also the point: in production, the incident record is the most reliable signal.
4. **Recommended design:** code makes the paging decision from incident history; the LLM gathers context, names affected components and writes the ticket for the human on call. Every tool call is logged in `results/runs_*.jsonl` for audit.

## Limitations

- 40 cases from one system; history is this strong only because similar alerts recur.
- Only 3B and smaller models were tested on CPU. A larger model may follow the evidence better, and this harness is built to test that.
- The runbook paragraph in the prompt was written after viewing two cases during development.

## Run it

```bash
pip install -r requirements.txt
python download.py            # BGL log (Loghub 2.0 mirror) and the model
python prepare.py             # build the 40 cases
python build_history.py       # incident history, test windows excluded
python evaluate.py run        # agent without history, plus baselines
python evaluate.py run_history
python evaluate.py run_workflow
python evaluate.py report
python make_figure.py
```

Files: `agent.py` (tools, agent loop, guardrails, fixed workflow), `evaluate.py`, `prepare.py`, `build_history.py`, and `results/` (every trace, `case_results.csv`, `summary.json`).
