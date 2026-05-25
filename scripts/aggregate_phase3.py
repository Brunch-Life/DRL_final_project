#!/usr/bin/env python3
"""Phase 3 aggregator: DP-pseudo-demo + residual RL on unseen test songs.

Compares:
  (a) generalist DP rollout F1 (Phase 1.3, no RL)
  (b) DP pseudo-demo + residual RL F1 (Phase 3, this experiment)
"""
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path("/mnt/public/chenyinuo/DRL/final_project")
LOGS = PROJECT / "logs"
OUT = PROJECT / "results" / "phase3"
OUT.mkdir(parents=True, exist_ok=True)

SONGS = ["NoTimeToDie_1", "EyesClosed_1"]
DP_BASELINE = {"NoTimeToDie_1": 0.7911, "EyesClosed_1": 0.5192}

RE_STEPS = re.compile(r"total_timesteps\s*\|\s*(\d+)")
RE_F1 = re.compile(r"best_f1:[-\d.einf]+->([\d.]+)")


def parse(p):
    steps, f1s = [], []; cur=0; best=-1
    for line in p.open():
        m = RE_STEPS.search(line);
        if m: cur = int(m.group(1))
        m = RE_F1.search(line)
        if m:
            v = float(m.group(1))
            if v > best:
                best = v
                steps.append(cur); f1s.append(best)
    return steps, f1s

data = {}
for s in SONGS:
    p = LOGS / f"phase1_phase3_pseudo_{s}_seed42.log"
    if not p.exists():
        print(f"missing: {p}"); continue
    steps, f1s = parse(p)
    data[s] = {"steps": steps, "f1s": f1s, "start": f1s[0], "final": f1s[-1]}

# ---- summary table ----
rows = []
print()
print("="*100)
print(f"{'Song':>17s} | {'DP baseline':>11s}  {'RL start':>9s}  {'RL final':>9s} | {'Δ vs DP':>9s}  {'Δ% vs DP':>9s} | {'RL gain':>8s}")
print("-"*100)
for s in SONGS:
    d = data[s]
    dp = DP_BASELINE[s]
    d_abs = d["final"] - dp
    d_pct = d_abs / dp * 100
    rl_gain = d["final"] - d["start"]
    rows.append(dict(song=s, dp_baseline=dp, rl_start=d["start"], rl_final=d["final"],
                     delta_vs_dp=d_abs, delta_pct=d_pct, rl_gain=rl_gain))
    print(f"{s:>17s} | {dp:>11.4f}  {d['start']:>9.4f}  {d['final']:>9.4f} | {d_abs:>+9.4f}  {d_pct:>+8.2f}% | {rl_gain:>+8.4f}")

with (OUT / "summary.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader(); [w.writerow(r) for r in rows]
print(f"\nwrote {OUT/'summary.csv'}")

# ---- learning curves ----
fig, axes = plt.subplots(1, len(SONGS), figsize=(5*len(SONGS), 4))
if len(SONGS) == 1: axes = [axes]
for ax, s in zip(axes, SONGS):
    d = data[s]
    ax.plot(d["steps"], d["f1s"], color="C2", linewidth=2, label="DP pseudo-demo + RL")
    ax.axhline(DP_BASELINE[s], color="C7", linestyle="--", label=f"generalist DP rollout = {DP_BASELINE[s]:.3f}")
    ax.set_title(f"{s}\n(DP→RL final {d['final']:.3f}, +{d['final']-DP_BASELINE[s]:+.3f} vs DP)")
    ax.set_xlabel("env steps"); ax.set_ylabel("best F1")
    ax.grid(True, alpha=0.3); ax.legend(loc="lower right")
fig.suptitle("Phase 3 — DP pseudo-demo + residual RL on unseen test songs")
fig.tight_layout()
fig.savefig(OUT / "curves.png", dpi=120)
print(f"wrote {OUT/'curves.png'}")

# ---- bar chart ----
fig2, ax = plt.subplots(figsize=(8, 4.5))
x = np.arange(len(SONGS))
dps = [DP_BASELINE[s] for s in SONGS]
finals = [data[s]["final"] for s in SONGS]
ax.bar(x-0.18, dps, 0.36, color="C7", label="generalist DP (no RL)")
ax.bar(x+0.18, finals, 0.36, color="C2", label="DP pseudo-demo + residual RL")
ax.set_xticks(x); ax.set_xticklabels(SONGS)
ax.set_ylabel("F1 (best)")
ax.set_title("Phase 3: DP pseudo-demo + residual RL beats generalist DP rollout on unseen songs")
ax.set_ylim([0, 1.0])
ax.legend(loc="upper left"); ax.grid(axis="y", alpha=0.3)
for i, (dp, fn) in enumerate(zip(dps, finals)):
    ax.text(i-0.18, dp+0.01, f"{dp:.3f}", ha="center", fontsize=9)
    ax.text(i+0.18, fn+0.01, f"{fn:.3f}", ha="center", fontsize=9, fontweight="bold")
fig2.tight_layout()
fig2.savefig(OUT / "bar.png", dpi=120)
print(f"wrote {OUT/'bar.png'}")
