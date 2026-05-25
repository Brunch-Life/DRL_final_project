#!/usr/bin/env python3
"""Phase 2D OOD aggregator.

Compares scratch (100 iter) vs warm-start (iter100 ckpt + 50 iter) on 3 OOD songs
whose stems are NOT in the pretrain pool: Arcade_1, Hymn_1, GlimpseOfUs_1.

Outputs:
  results/phase2d/summary.csv      one row per (kind, song)
  results/phase2d/curves.png       scratch (blue) vs warm (red), 3 songs side-by-side
  results/phase2d/total_cost.png   pretrain + Σ ft vs Σ scratch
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
OUT = PROJECT / "results" / "phase2d"
OUT.mkdir(parents=True, exist_ok=True)

SONGS = ["Arcade_1", "Hymn_1", "GlimpseOfUs_1"]
PRETRAIN = 819200  # iter100 ckpt was at this many env steps

RE_STEPS = re.compile(r"total_timesteps\s*\|\s*(\d+)")
RE_F1 = re.compile(r"best_f1:[-\d.einf]+->([\d.]+)")


def parse(path):
    steps, f1s = [], []
    cur_steps = 0; best = -1.0
    for line in path.open():
        m = RE_STEPS.search(line)
        if m: cur_steps = int(m.group(1))
        m = RE_F1.search(line)
        if m:
            v = float(m.group(1))
            if v > best:
                best = v
                steps.append(cur_steps); f1s.append(best)
    return steps, f1s


def steps_to(steps, f1s, thr):
    for s, v in zip(steps, f1s):
        if v >= thr:
            return s
    return None


data = {"scratch": {}, "warm": {}}
for s in SONGS:
    for kind, name in [("scratch", "phase1_ood_scratch"), ("warm", "phase2_ood_warm")]:
        p = LOGS / f"{name}_{s}_seed42.log"
        if not p.exists():
            print(f"missing: {p}")
            continue
        steps_raw, f1s = parse(p)
        # rebase: scratch starts at 0 ft; warm steps include pretrain counter
        offset = PRETRAIN if kind == "warm" else 0
        ft_steps = [x - offset for x in steps_raw]
        data[kind][s] = {"ft_steps": ft_steps, "f1s": f1s,
                          "start_f1": f1s[0], "final_f1": f1s[-1],
                          "total_ft_steps": ft_steps[-1]}

# --- summary.csv ---
rows = []
for s in SONGS:
    for kind in ("scratch", "warm"):
        d = data[kind].get(s)
        if not d: continue
        rows.append(dict(
            kind=kind, song=s,
            start_f1=d["start_f1"], final_f1=d["final_f1"],
            ft_steps_to_F1_0p70=steps_to(d["ft_steps"], d["f1s"], 0.70),
            ft_steps_to_F1_0p80=steps_to(d["ft_steps"], d["f1s"], 0.80),
            ft_steps_to_F1_0p85=steps_to(d["ft_steps"], d["f1s"], 0.85),
            total_ft_steps=d["ft_steps"][-1],
        ))
with (OUT / "summary.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader(); [w.writerow(r) for r in rows]
print(f"wrote {OUT/'summary.csv'} ({len(rows)} rows)")

# --- curves ---
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, s in zip(axes, SONGS):
    for kind, color in [("scratch", "C0"), ("warm", "C3")]:
        d = data[kind].get(s)
        if not d: continue
        ax.plot(d["ft_steps"], d["f1s"], color=color, alpha=0.85,
                label=kind, linewidth=2)
    ax.set_title(s); ax.set_xlabel("fine-tune env steps")
    ax.set_ylabel("best F1"); ax.grid(True, alpha=0.3); ax.legend(loc="lower right")
fig.suptitle("Phase 2D — OOD warm-start: scratch (blue) vs warm-start (red)\nStem NOT in 6-song pretrain pool")
fig.tight_layout()
fig.savefig(OUT / "curves.png", dpi=120)
print(f"wrote {OUT/'curves.png'}")

# --- total cost ---
scratch_total = sum(data["scratch"][s]["total_ft_steps"] for s in SONGS)
warm_ft_total = sum(data["warm"][s]["total_ft_steps"] for s in SONGS)
warm_total = PRETRAIN + warm_ft_total

# F1 comparison
print()
print("="*100)
print(f"{'song':>15s} | {'scratch_start':>13s} {'scratch_final':>13s} | {'warm_start':>10s} {'warm_final':>10s} | {'Δ_start':>8s} {'Δ_final':>8s}")
print("-"*100)
for s in SONGS:
    sc = data["scratch"][s]; wm = data["warm"][s]
    d_start = wm["start_f1"] - sc["start_f1"]
    d_final = wm["final_f1"] - sc["final_f1"]
    print(f"{s:>15s} | {sc['start_f1']:>13.4f} {sc['final_f1']:>13.4f} | {wm['start_f1']:>10.4f} {wm['final_f1']:>10.4f} | {d_start:>+8.4f} {d_final:>+8.4f}")

print()
print("="*60)
print(f"{'metric':>30s}  {'value':>20s}")
print("-"*60)
print(f"{'scratch: Σ ft steps (3 songs)':>30s}  {scratch_total:>20,d}")
print(f"{'warm: pretrain':>30s}  {PRETRAIN:>20,d}")
print(f"{'warm: Σ ft steps (3 songs)':>30s}  {warm_ft_total:>20,d}")
print(f"{'warm: TOTAL':>30s}  {warm_total:>20,d}")
print(f"{'ratio (warm/scratch)':>30s}  {warm_total/scratch_total:>20.2f}×")

# --- bar chart of cost ---
fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.bar(["scratch", "warm"], [scratch_total, warm_total], color=["C0", "C3"])
ax1.bar(["scratch", "warm"], [0, PRETRAIN], color="#7f7f7f", label="pretrain (shared)")
ax1.set_ylabel("Total env steps (3 OOD songs)")
ax1.set_title(f"Total cost: warm = {warm_total/scratch_total:.2f}× scratch")
ax1.legend(); ax1.grid(axis="y", alpha=0.3)
for i, v in enumerate([scratch_total, warm_total]):
    ax1.text(i, v*1.01, f"{v/1e6:.2f}M", ha="center", fontsize=10)

x = np.arange(len(SONGS))
sc_finals = [data["scratch"][s]["final_f1"] for s in SONGS]
wm_finals = [data["warm"][s]["final_f1"] for s in SONGS]
ax2.bar(x-0.18, sc_finals, 0.36, color="C0", label="scratch")
ax2.bar(x+0.18, wm_finals, 0.36, color="C3", label="warm")
ax2.set_xticks(x); ax2.set_xticklabels(SONGS, rotation=15)
ax2.set_ylabel("final best F1"); ax2.set_title("OOD final F1 comparison")
ax2.set_ylim([0.5, 1.0]); ax2.legend(); ax2.grid(axis="y", alpha=0.3)
fig2.tight_layout()
fig2.savefig(OUT / "total_cost.png", dpi=120)
print(f"\nwrote {OUT/'total_cost.png'}")
