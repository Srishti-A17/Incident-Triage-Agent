"""Draw the triage comparison figure from results/summary.json."""
import json

import matplotlib.pyplot as plt

s = json.load(open("results/summary.json"))
rows = [("Naive rule: page on any FATAL", "rule_any_fatal", "#B0B0B0"),
        ("LLM, one prompt, no tools", "one_shot_llm", "#C8553D"),
        ("LLM agent with log tools", "agent_without_history", "#E0A458"),
        ("LLM agent + incident-history tool", "agent_with_history", "#E0A458"),
        ("Fixed workflow, LLM decides", "workflow_with_history", "#E0A458"),
        ("Incident-history lookup (code)", "history_rule", "#1B8A5A")]
fig, ax = plt.subplots(figsize=(8.4, 3.4))
for i, (label, key, col) in enumerate(rows[::-1]):
    acc, f1 = s[key]["accuracy"] * 100, s[key]["f1"] * 100
    ax.barh(i, acc, color=col, height=.62)
    ax.text(acc + 1, i, f"{acc:.0f}% accurate · F1 {f1/100:.2f}", va="center", fontsize=8)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=8.5)
ax.axvline(50, color="#9A9A9A", lw=.8, ls=":"); ax.text(50.5, len(rows) - .45, "half are real incidents", fontsize=7, color="#6B6B6B")
ax.set_xlim(0, 125); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlabel("Cases triaged correctly (%), 40 alert bursts")
ax.set_title("Who should decide whether to page? Small LLMs over-alert; incident history decides reliably", loc="left", fontsize=9.5)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("figures/results.png", dpi=200)
