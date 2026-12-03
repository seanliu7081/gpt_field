#!/usr/bin/env python
"""timeline_speed figures: Gantt of the 208 s, per-step motion/age, perception job latency, step period."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003"
S = json.load(open(OUT + "/tables/timeline_speed_summary.json"))
T = json.load(open(OUT + "/tables/timeline_speed_steps.json"))

# ---------------------------------------------------------------- Figure 1: Gantt
fig, ax = plt.subplots(figsize=(16, 5.2))
lanes = {"model request": 4, "perception wait (main thread blocked)": 3, "command filter / control": 2,
         "simulator step": 1, "perception worker job": 0}
colors = {"model request": "#4C72B0", "perception wait (main thread blocked)": "#DD8452",
          "command filter / control": "#55A868", "simulator step": "#8172B3", "perception worker job": "#937860"}
# model requests
for r in S["requests"]:
    ax.barh(lanes["model request"], r["latency_s"], left=r["start_online"], color=colors["model request"], edgecolor="k", lw=.3)
    ax.text(r["start_online"] + r["latency_s"] / 2, lanes["model request"], "#%d %.1fs%s" % (r["ordinal"], r["latency_s"], "" if r["error"] is None else "\nrepair"),
            ha="center", va="center", fontsize=7, color="w")
# per row: waits and filter/sim inside each row's interval (approximate placement: wait first, then filter, then sim)
for t in T:
    s = t["online_start"]
    if t["row"] == 62:
        pass
    w = t["wait_plus_overhead_s"] if t["wait_plus_overhead_s"] > 0.2 else 0.0
    if w:
        ax.barh(lanes["perception wait (main thread blocked)"], w, left=s + t["model_s"], color=colors["perception wait (main thread blocked)"], edgecolor="k", lw=.3)
    if t["filter_s"] > 0:
        ax.barh(lanes["command filter / control"], t["filter_s"], left=s + t["model_s"] + w, color=colors["command filter / control"], edgecolor="none")
    if t["sim_s"] > 0:
        ax.barh(lanes["simulator step"], t["sim_s"], left=t["online_end"] - t["sim_s"] - t["feedback_s"] - t["recording_s"] / 2, color=colors["simulator step"], edgecolor="none")
for j in S["jobs"]:
    start = j["generated_online"] - j["processing_s_est"]
    ax.barh(lanes["perception worker job"], j["processing_s_est"] + 0.43, left=start, color=colors["perception worker job"], edgecolor="k", lw=.3,
            alpha=.5 if (j["depth_hit"] and j["seg_hit"]) else 1.0)
    ax.text(start + (j["processing_s_est"] + .43) / 2, lanes["perception worker job"], "f%d" % j["frame"], ha="center", va="center", fontsize=6, color="k")
    ax.plot([j["captured_online"]], [lanes["perception worker job"] - .45], marker="^", color="k", ms=4)
ax.set_yticks(list(lanes.values())); ax.set_yticklabels(list(lanes.keys()), fontsize=8)
ax.set_xlabel("online wall time (s); triangles = frame capture time of each perception job; hatched/light = cache-hit re-job of an identical frame")
ax.set_xlim(0, 210); ax.set_title("V2 run 003: where 208.4 s went (model 106.7 s, perception waits 57.1 s, filter 29.2 s, sim 9.6 s, other 5.9 s)", fontsize=10)
for x, lab in ((26.55, "plan#1"), (45.5, "repair"), (54.4, "plan#3"), (82.4, "plan#4"), (122.4, "seg_01 done"), (151.9, "plan#5"), (177.55, "scene_expired handoff"), (203.3, "plan#6"), (208.39, "BLOCKED")):
    ax.axvline(x, color="k", lw=.4, ls=":"); ax.text(x, 4.6, lab, rotation=90, fontsize=6, va="bottom", ha="right")
ax.set_ylim(-0.6, 5.6); ax.grid(axis="x", lw=.3, alpha=.5)
fig.tight_layout(); fig.savefig(OUT + "/figures/timeline_speed_gantt.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- Figure 2: per-step motion, candidate vs accepted vs actual, scene age
frag = [t for t in T if t["primitive"] == "fragment"]
rows = [t["row"] for t in frag]
fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
axes[0].bar(rows, [t["cand_xyz_mm"] for t in frag], color="#cccccc", label="candidate (fragment tracker request), mm")
axes[0].bar(rows, [t["acc_xyz_mm"] for t in frag], color="#4C72B0", label="accepted by filter (commanded), mm")
axes[0].bar(rows, [t["actual_mm"] for t in frag], color="#C44E52", label="actual EE translation, mm")
axes[0].set_yscale("log"); axes[0].set_ylim(0.01, 200); axes[0].legend(fontsize=7, loc="upper right"); axes[0].set_ylabel("mm per step (log)")
axes[0].set_title("fragment steps: requested vs commanded vs actual translation; scene age at the filter call; filter wall per step", fontsize=10)
axes[1].bar(rows, [t["scene_age_s"] for t in frag], color=["#DD8452" if t["scene_age_s"] > 5 else "#55A868" for t in frag])
axes[1].axhline(5, color="k", ls="--", lw=.8); axes[1].text(7, 5.3, "stale_slow_s = 5 s (cap 5 mm)", fontsize=7)
axes[1].axhline(20, color="r", ls="--", lw=.8); axes[1].text(7, 20.3, "unavailable_scene_s = 20 s (reobserve)", fontsize=7, color="r")
axes[1].set_ylabel("scene age (s)")
var_col = {"scaled": "#4C72B0", "nominal": "#55A868", "rotation_first": "#C44E52", "local_tangent": "#8172B3"}
axes[2].bar(rows, [t["filter_s"] for t in frag], color=[var_col.get(t["variant"], "k") for t in frag])
axes[2].set_ylabel("filter wall (s)"); axes[2].set_xlabel("trace row (action step)")
from matplotlib.patches import Patch
axes[2].legend(handles=[Patch(color=c, label=k) for k, c in var_col.items()], fontsize=7, title="accepted variant", loc="upper left")
fig.tight_layout(); fig.savefig(OUT + "/figures/timeline_speed_motion.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- Figure 3: perception jobs
fig, ax = plt.subplots(figsize=(12, 4.5))
J = S["jobs"]
x = np.arange(len(J))
ax.bar(x, [j["segmentation_s"] for j in J], color="#4C72B0", label="SAM segmentation (timed)")
ax.bar(x, [j["depth_s"] for j in J], bottom=[j["segmentation_s"] for j in J], color="#55A868", label="DA3 depth (timed)")
b2 = [j["segmentation_s"] + j["depth_s"] for j in J]
ax.bar(x, [j["geometry_s"] for j in J], bottom=b2, color="#8172B3", label="geometry (timed)")
b3 = [b + j["geometry_s"] for b, j in zip(b2, J)]
ax.bar(x, [max(0, j["processing_s_est"] - j["subtimers_s"]) for j in J], bottom=b3, color="#cccccc", label="untimed assembly/_prepare (est.)")
b4 = [b + max(0, j["processing_s_est"] - j["subtimers_s"]) for b, j in zip(b3, J)]
ax.bar(x, [0.43] * len(J), bottom=b4, color="#937860", label="_save npz (~0.43 s, from event gap)")
ax.plot(x, [j["latency_from_capture_s"] for j in J], "k^", label="generated - captured (frame age at publish)")
ax.set_xticks(x); ax.set_xticklabels(["j%d\nf%d%s" % (j["job"], j["frame"], "\ncache" if (j["depth_hit"] and j["seg_hit"]) else "") for j in J], fontsize=7)
ax.set_ylabel("seconds"); ax.set_ylim(0, 32); ax.legend(fontsize=7, ncol=2)
ax.set_title("18 perception jobs: timed model inference is 1.5-3.3 s; a cached same-frame re-job still costs ~3.2 s + 0.43 s save", fontsize=10)
fig.tight_layout(); fig.savefig(OUT + "/figures/timeline_speed_perception_jobs.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- Figure 4: step period for pure control rows
pure = [t for t in frag if t["wait_plus_overhead_s"] < 0.2 and t["model_s"] == 0]
fig, ax = plt.subplots(figsize=(12, 3.5))
pr = [t["row"] for t in pure]
ax.bar(pr, [t["filter_s"] for t in pure], color="#55A868", label="filter")
ax.bar(pr, [t["sim_s"] for t in pure], bottom=[t["filter_s"] for t in pure], color="#8172B3", label="simulator step")
bb = [t["filter_s"] + t["sim_s"] for t in pure]
ax.bar(pr, [t["duration_s"] - t["filter_s"] - t["sim_s"] for t in pure], bottom=bb, color="#cccccc", label="feedback+recording+status+trace+other")
ax.axhline(0.28, color="k", ls="--", lw=.7); ax.axhline(0.40, color="k", ls="--", lw=.7); ax.text(8, 0.41, "H1 per-step overhead 0.28-0.40 s", fontsize=7)
ax.axhline(0.05, color="r", ls="--", lw=.7); ax.text(8, 0.06, "uc7.2 target 0.05 s", fontsize=7, color="r")
ax.set_ylabel("s per step"); ax.set_xlabel("trace row"); ax.legend(fontsize=7, loc="upper left")
ax.set_title("48 pure control steps (no model, no perception wait): mean period 0.77 s (p50 0.69), of which filter 0.51, sim 0.16", fontsize=10)
fig.tight_layout(); fig.savefig(OUT + "/figures/timeline_speed_step_period.png", dpi=150); plt.close(fig)
print("figures written")
