"""Build the incident-history knowledge base used by the agent's `history` tool.

For every BGL message pattern (numbers and hex masked), store the time and the
administrators' label of each past occurrence. The tool only counts occurrences
that happened BEFORE the window being triaged, and never lines from any of the
40 evaluation windows, so the agent cannot see the answer.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
MASK = re.compile(r"0x[0-9a-fA-F]+|\b\d+\b")
cases = pd.read_csv(ROOT / "data/cases.csv")
test_windows = {int(c.split("_")[1]) for c in cases.case_id}

ts, pat, alert, label = [], [], [], []
with (ROOT / "data/bgl.txt").open(errors="replace") as f:
    for line in f:
        p = line.rstrip("\n").split(" ", 9)
        if len(p) < 10 or not p[1].isdigit():
            continue
        level_msg = p[9].split(" ", 1)  # p[8] is level, p[9] the message
        t = int(p[1])
        if t // 900 in test_windows or p[8] not in ("FATAL", "ERROR", "FAILURE", "SEVERE"):
            continue
        ts.append(t); pat.append(MASK.sub("#", p[9])[:120]); alert.append(p[0] != "-"); label.append(p[0])
df = pd.DataFrame({"ts": ts, "pattern": pat, "alert": alert, "label": label})
df.to_parquet(ROOT / "data/history.parquet")
print(len(df), "past FATAL/ERROR lines;", df.pattern.nunique(), "patterns")
