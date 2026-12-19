"""Build incident-triage cases from the BGL supercomputer log (Loghub).

BGL is 4.7M lines from the Blue Gene/L system at Lawrence Livermore National
Laboratory. System administrators labeled every line: "-" for normal, or an
alert category (e.g. KERNDTLB) for a real alert. Severity alone is misleading:
many FATAL lines are labeled normal.

A case is a 15-minute window that contains at least 20 FATAL or ERROR lines,
the kind of burst that would page an on-call engineer. Positive cases contain
labeled alert lines; hard negatives contain FATAL/ERROR lines but no alerts.
"""
import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
SRC = ROOT / "data/bgl.txt"
WINDOW = 15 * 60
N_EACH = 20
random.seed(7)

rows = []
with SRC.open(errors="replace") as f:
    for line in f:
        p = line.rstrip("\n").split(" ", 9)
        if len(p) < 10 or not p[1].isdigit():
            continue
        # label, unix ts, date, node, time, node_repeat, type, component, level, message
        rest = p[9].split(" ", 1)
        rows.append((p[0], int(p[1]), p[3], p[7], p[8], rest[0] if len(rest) == 2 else "", line.rstrip("\n")[len(p[0]) + 1:]))
df = pd.DataFrame(rows, columns=["label", "ts", "node", "component", "level", "x", "raw"])
df["window"] = df.ts // WINDOW
df["alert"] = df.label != "-"
df["loud"] = df.level.isin(["FATAL", "ERROR", "FAILURE", "SEVERE"])

g = df.groupby("window").agg(loud=("loud", "sum"), alerts=("alert", "sum"), lines=("ts", "size"))
pos = g[(g.loud >= 20) & (g.alerts > 0)].index.tolist()
neg = g[(g.loud >= 20) & (g.alerts == 0)].index.tolist()
print(f"{len(g)} windows; {len(pos)} with alerts, {len(neg)} loud but alert-free")

cases = []
for kind, pool in (("incident", pos), ("no_incident", neg)):
    for w in sorted(random.sample(pool, N_EACH)):
        win = df[df.window == w]
        alert_lines = win[win.alert]
        cases.append(dict(
            case_id=f"bgl_{w}", incident=kind == "incident", lines=len(win),
            alert_lines=len(alert_lines),
            alert_type=alert_lines.label.mode().iat[0] if len(alert_lines) else "",
            top_alert_node=alert_lines.node.mode().iat[0] if len(alert_lines) else "",
        ))
        out = ROOT / "data/cases" / f"bgl_{w}.log"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(win.raw) + "\n")  # labels stripped: the agent never sees them

pd.DataFrame(cases).to_csv(ROOT / "data/cases.csv", index=False)
print(pd.DataFrame(cases).groupby("incident")[["lines", "alert_lines"]].median())
