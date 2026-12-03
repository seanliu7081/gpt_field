#!/usr/bin/env python3
"""Figures for the v3_arch_plan report, drawn only from this agent's result JSONs.
fig 1: router refusals on the 188 recorded transit stages at 20/5/1 mm (offline replay) and
       measured per-transit-step tracking time in the live runs by grid.
fig 2: what triggered each of the 259 model requests.
Palette: validated default slots 1-2 (#2a78d6, #eb6834), light surface."""
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SCR = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003"
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#b9b8b2"
INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e6e5e0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "savefig.facecolor": SURFACE})


def gap(p, boxes, clearance):
    best = None
    for b in boxes:
        lo = [b["lower_xyz_m"][i] - clearance for i in range(3)]
        hi = [b["upper_xyz_m"][i] + clearance for i in range(3)]
        inside = min(min(p[i] - lo[i], hi[i] - p[i]) for i in range(3))
        d = -inside if inside > 0 else math.sqrt(sum(max(lo[i] - p[i], 0.0, p[i] - hi[i]) ** 2 for i in range(3)))
        best = d if best is None else min(best, d)
    return best


# ---------- figure 1 ----------
rep = json.load(open(f"{SCR}/results/v3_arch_plan_route_replay.json"))
tim = json.load(open(f"{SCR}/results/v3_arch_plan_timing.json"))
grids = ["0.02", "0.005", "0.001"]
inside = {g: 0 for g in grids}
cell = {g: 0 for g in grids}
n_stages = 0
for name, run in rep["runs"].items():
    for s in run["stages"]:
        n_stages += 1
        for g in grids:
            r = s["replay"][g]
            if r["status"] != "unavailable":
                continue
            if r["where"] == "stage_entry":
                # exact distance of the refused point (the goal for route_goal_blocked, else the measured start)
                inflated_gap = s["goal_gap_inflated_m"] if r["reason"] == "route_goal_blocked" else s["start_gap_inflated_m"]
                (inside if inflated_gap is not None and inflated_gap < 0 else cell)[g] += 1
            else:
                inflated_gap = r["fail_gap_inflated_m"]      # exact distance of the measured position that was refused
                (inside if inflated_gap is not None and inflated_gap < 0 else cell)[g] += 1
labels = ["20 mm\n(H1, r1, r2)", "5 mm\n(r3)", "1 mm\n(r4)"]
fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), gridspec_kw={"width_ratios": [1, 1.25]})
ax = axes[0]
x = range(3)
b1 = [inside[g] for g in grids]
b2 = [cell[g] for g in grids]
ax.bar(x, b1, width=0.46, color=BLUE, edgecolor=SURFACE, linewidth=2, label="start inside the clearance-inflated box")
ax.bar(x, b2, width=0.46, bottom=b1, color=ORANGE, edgecolor=SURFACE, linewidth=2,
       label="interpolation-cell rule only (point is outside the box)")
for i in x:
    ax.text(i, b1[i] / 2, str(b1[i]), ha="center", va="center", color="white", fontsize=10, fontweight="bold")
    if b2[i]:
        ax.text(i, b1[i] + b2[i] / 2, str(b2[i]), ha="center", va="center", color="white", fontsize=10, fontweight="bold")
    ax.text(i, b1[i] + b2[i] + 0.35, f"{b1[i] + b2[i]} of {n_stages}", ha="center", va="bottom", color=INK, fontsize=10)
ax.set_xticks(list(x))
ax.set_xticklabels(labels)
ax.set_ylim(0, 17)
ax.set_ylabel("router refusals (stages)")
ax.set_title("Same 188 recorded transit stages, replayed offline\nat three router grid spacings", loc="left", fontsize=10.5)
ax.yaxis.grid(True, color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.tick_params(length=0)
ax.legend(frameon=False, fontsize=8.6, loc="upper right", bbox_to_anchor=(1.02, 1.0))

ax = axes[1]
groups = {"20 mm\n(r2, 3 runs)": ["t04_can_obstacle_002", "t04_can_obstacle_009", "t08_bottle_obstacle_005"],
          "5 mm\n(r3, 5 runs)": ["t04_can_obstacle_003", "t04_can_obstacle_005", "t04_can_obstacle_007",
                                "t08_bottle_obstacle_002", "t08_bottle_obstacle_003"],
          "1 mm\n(r4, 1 run)": ["t04_can_obstacle_004"]}
for gi, (lab, names) in enumerate(groups.items()):
    n = len(names)
    for k, name in enumerate(names):
        t = tim[name]["by_kind"]["transit"]
        xx = gi + (k - (n - 1) / 2) * 0.09
        ax.plot([xx, xx], [1000 * t["feedback_median_s"], 1000 * t["feedback_p95_s"]], color=GRAY, linewidth=1, zorder=1)
        ax.scatter([xx], [1000 * t["feedback_p95_s"]], s=46, color=BLUE, edgecolor=SURFACE, linewidth=1.5, zorder=3,
                   label="95th percentile" if gi == 0 and k == 0 else None)
        ax.scatter([xx], [1000 * t["feedback_median_s"]], s=46, facecolor=SURFACE, edgecolor=BLUE, linewidth=1.6, zorder=3,
                   label="median" if gi == 0 and k == 0 else None)
ax.axhline(50, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
ax.text(-0.42, 51.5, "control period 50 ms", color=INK2, fontsize=8.8, va="bottom", ha="left")
r4 = tim["t04_can_obstacle_004"]["by_kind"]["transit"]
ax.annotate(f"p95 {1000 * r4['feedback_p95_s']:.0f} ms\n(max {1000 * r4['feedback_max_s']:.0f} ms)",
            xy=(2, 1000 * r4["feedback_p95_s"]), xytext=(1.36, 78), fontsize=8.8, color=INK, va="center")
ax.set_xticks(range(3))
ax.set_xticklabels(list(groups.keys()))
ax.set_xlim(-0.5, 2.5)
ax.set_ylim(0, 95)
ax.set_ylabel("route-tracking time per transit step (ms)")
ax.set_title("Measured in the live runs: time the tracker spends per transit step\n(one point pair per run; runs with a non-empty map)",
             loc="left", fontsize=10.5)
ax.yaxis.grid(True, color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.tick_params(length=0)
ax.legend(frameon=False, fontsize=8.8, loc="upper left", bbox_to_anchor=(0.0, 0.93))
fig.tight_layout(w_pad=3)
fig.savefig(f"{SCR}/figures/v3_arch_plan_router_grid.png", dpi=170)
plt.close(fig)

# ---------- figure 2 ----------
ct = json.load(open(f"{SCR}/results/v3_arch_plan_call_triggers.json"))
names = {"visual_checkpoint": "visual checkpoint the model asked for", "measurement_result": "follow-up after a measure request",
         "segment_stall": "stall handoff (executor)", "segment_budget_exhausted": "step-budget handoff (30 of 32: gripper open, budget 16)",
         "route_unavailable": "router refusal (executor)", "initial": "first request of the episode"}
artefact = {"segment_stall", "segment_budget_exhausted", "route_unavailable"}
rows = sorted(ct["by_trigger"].items(), key=lambda kv: kv[1]["n"])
total = sum(v["n"] for _, v in rows)
fig, ax = plt.subplots(figsize=(11.0, 3.9))
for i, (k, v) in enumerate(rows):
    ax.barh(i, v["n"], height=0.5, color=BLUE if k in artefact else GRAY)
    ax.text(v["n"] + 1.5, i, f"{v['n']}  ({100 * v['n'] / total:.0f} %, {v['sum_s']:.0f} s of model time)", va="center",
            fontsize=9.2, color=INK)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([names[k] for k, _ in rows], color=INK)
ax.set_xlim(0, 190)
ax.set_xticks([0, 20, 40, 60, 80, 100])
ax.set_xlabel("model requests (15 runs, 259 requests in total)", loc="left")
fig.suptitle("What triggered each model request. Blue: handoffs produced by the executor itself (98 of 259)",
             x=0.012, ha="left", fontsize=10.5)
ax.xaxis.grid(True, color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.tick_params(length=0)
fig.tight_layout()
fig.savefig(f"{SCR}/figures/v3_arch_plan_call_triggers.png", dpi=170)
plt.close(fig)
print("inside", inside, "cell", cell, "stages", n_stages)
print("triggers", {k: v["n"] for k, v in ct["by_trigger"].items()})
