"""Turns results/runs.jsonl into a table and two charts, and grades the checks on demonstrations that no other step has used."""
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import faults, quality
from .learn import interval
from .teach import demonstrate
from .world import World

OUT = Path(__file__).parent.parent / "results"


def grade(n=300):
    w, r, demos = World(), np.random.default_rng(77), []
    for i in range(n):
        d = demonstrate(w, 900_000 + i); k = faults.KINDS[i % 10] if i % 10 < 5 else None
        demos.append(faults.spoil(d, k, r, w) if k else d | {"planted": None})
    found, t = quality.inspect(demos), defaultdict(Counter)
    for d, p in zip(demos, found):
        t[d["planted"] or "good"]["flagged" if p else "passed"] += 1
        t[d["planted"] or "good"]["right name"] += (d["planted"] in p) if d["planted"] else not p
    return {k: dict(v) for k, v in t.items()}


def main():
    groups = defaultdict(list)
    for l in (OUT / "runs.jsonl").read_text().splitlines():
        r = json.loads(l); groups[r["kind"], r["demos"], r["data"]].append(r)
    table = {}
    for (kind, n, data), rs in sorted(groups.items()):
        ok = sum(x == 4 for r in rs for x in r["stages"]); all_ = sum(len(r["stages"]) for r in rs)
        table[f"{kind}, {n} demos, {data}"] = {"success": round(ok / all_, 3), "each_seed": [r["success"] for r in sorted(rs, key=lambda r: r["seed"])], "interval": interval(ok, all_), "demos_used": [r["used"] for r in rs], "reached_stage": [round(sum(x >= s for r in rs for x in r["stages"]) / all_, 2) for s in (1, 2, 3, 4)]}
    checks = grade()
    (OUT / "summary.json").write_text(json.dumps({"runs": table, "checks": checks}, indent=2) + "\n")
    print(json.dumps({"runs": table, "checks": checks}, indent=1))
    colors = {"act": "#1f5fa8", "diffusion": "#c45a11", "step": "#5b6470"}
    f, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    for kind, label in (("act", "ACT"), ("diffusion", "Diffusion policy"), ("step", "One step at a time")):
        x = [10, 30, 100]; t = [table[f"{kind}, {n} demos, clean"] for n in x]; y = [v["success"] for v in t]
        a.errorbar(x, y, [[v - i["interval"][0] for v, i in zip(y, t)], [i["interval"][1] - v for v, i in zip(y, t)]], marker="o", capsize=3, color=colors[kind]); a.annotate(label, (100, y[-1]), xytext=(8, -3), textcoords="offset points", color=colors[kind])
    a.set_xscale("log"); a.set_xticks([10, 30, 100], ["10", "30", "100"]); a.minorticks_off(); a.set_xlim(8, 230); a.set(xlabel="demonstrations", title="Success of three methods on new cube positions")
    names = {"raw": "Half faulty,\nused as is", "dropped": "Faulty ones\nleft out", "repaired": "Repaired\nor left out", "clean": "All good\n(reference)"}
    t = [table[f"act, 60 demos, {k}"] for k in names]; y = [v["success"] for v in t]
    b.bar(list(names.values()), y, color=["#b0b7bf", "#8fb3d9", "#1f5fa8", "#5b6470"], yerr=[[v - i["interval"][0] for v, i in zip(y, t)], [i["interval"][1] - v for v, i in zip(y, t)]], capsize=3); b.set_title("ACT trained on 60 recordings")
    for i, v in enumerate(y):
        b.text(i, .03, f"{v:.0%}", ha="center", color="white" if i in (2, 3) else "black")
    for ax in (a, b):
        ax.set_ylim(0, 1.03); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1)); ax.spines[["top", "right"]].set_visible(False)
    f.tight_layout(); f.savefig(OUT / "results.png", dpi=150)


if __name__ == "__main__":
    main()
