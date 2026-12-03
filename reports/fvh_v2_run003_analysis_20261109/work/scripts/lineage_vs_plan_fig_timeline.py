"""Figure: run-003 online timeline (scene age at each accepted OSC step, commanded vs accepted translation,
and where the wall time went). Data from trace.jsonl, events.jsonl and snapshots.jsonl only.
Run with: /workspace/gpt_field/.venv-foundation-vision/bin/python -I <this file>
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = "/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003/trial"
OUT = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/figures/lineage_vs_plan_run003_timeline.png"
rows = [json.loads(l) for l in open(RUN + "/trace.jsonl")]
ev = [json.loads(l) for l in open(RUN + "/foundation_vision_harness_V2/events.jsonl")]
snaps = [json.loads(l) for l in open(RUN + "/foundation_vision_harness_V2/vision/snapshots.jsonl")]
term = [e for e in ev if e["event"] == "terminal"][0]
start = term["at_s"] - term["wall_s"]

SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"   # validated reference palette slots 1-3 (light)

frag = [r for r in rows if r["event"] == "action" and r["decision"]["primitive"] == "measured_v2_fragment"]
t = np.array([r["online_wall_s"] for r in frag])
age = np.array([r["decision"]["motion_evidence"]["scene_age_s"] for r in frag])
cand = np.array([np.linalg.norm(np.asarray(r["decision"]["motion_evidence"]["candidate_action"][:3]) * 0.1) * 1000 for r in frag])
acc = np.array([np.linalg.norm(np.asarray(r["decision"]["motion_evidence"]["accepted_action"][:3]) * 0.1) * 1000 for r in frag])
moved = np.array([r["progress"]["translation_m"] * 1000 for r in frag])

fig, axes = plt.subplots(3, 1, figsize=(11, 8.2), sharex=True, facecolor=SURF,
                         gridspec_kw={"height_ratios": [2.2, 2.0, 1.3], "hspace": 0.32})
for ax in axes:
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

# Panel 1: scene age at each accepted OSC step
ax = axes[0]
ax.axhline(5, color=MUTED, lw=1, ls=(0, (4, 3)))
ax.axhline(20, color=MUTED, lw=1, ls=(0, (4, 3)))
ax.text(1, 5.6, "stale_slow_s = 5 s: command capped to 5 mm", color=INK2, fontsize=8.5)
ax.text(1, 20.6, "unavailable_scene_s = 20 s: scene_expired", color=INK2, fontsize=8.5)
for s in snaps:
    ax.plot([s["captured_at_s"] - start, s["generated_at_s"] - start], [-1.2, -1.2], color=S3, lw=2, solid_capstyle="butt")
ax.scatter(t, age, s=16, color=S1, zorder=3, linewidths=0)
ax.text(t[0] + 1, age[0] - 3.2, "accepted OSC steps (scene age at filter time)", color=INK2, fontsize=8.5)
ax.text(2, -3.6, "perception jobs: capture -> publish", color=S3, fontsize=8.5)
ax.set_ylim(-5, 33); ax.set_ylabel("scene age (s)", color=INK2, fontsize=9)
ax.set_title("V2 run 003: scene age at every accepted OSC command (all 51 were older than 5 s)",
             color=INK, fontsize=10, loc="left", pad=14)
ax.scatter([term["wall_s"]], [term["evidence"]["evidence"]["scene_age_s"]], s=42, facecolor=SURF, edgecolor=S2, linewidths=1.6, zorder=4)
ax.text(term["wall_s"] - 2.5, 27.5, "policy step 61: blocked\n(scene_expired, age 30.6 s)", color=S2, fontsize=8.5, ha="right", va="center")

# Panel 2: commanded vs accepted translation per step
ax = axes[1]
ax.scatter(t, cand, s=16, color=S1, zorder=3, linewidths=0, label="fragment tracker command (mm)")
ax.scatter(t, acc, s=16, color=S2, zorder=3, linewidths=0, label="accepted after filter (mm)")
ax.plot(t, moved, color=S3, lw=1.5, label="actual translation per step (mm)")
ax.set_ylabel("per-step translation (mm)", color=INK2, fontsize=9)
ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=INK2)
ax.set_ylim(0, 90)
ax.text(t[0] + 1, 60, "nominal -Y 50 mm segment:\n39 steps, 29.2 s, 46.7 mm net; tracker asked 50 mm falling to 0 mm,\nfilter allowed 5 mm (scene older than 5 s), robot moved 1.26 mm/step", color=INK2, fontsize=8.5)

# Panel 3: where the wall time went (spans)
ax = axes[2]
y_model, y_wait, y_filter = 2.0, 1.0, 0.0
for e in ev:
    if e["event"] == "model_request":
        t1 = e["at_s"] - start; ax.plot([t1 - e["latency_s"], t1], [y_model, y_model], color=S1, lw=7, solid_capstyle="butt")
starts = {e["step"]: e["at_s"] for e in ev if e["event"] == "segment_started"}
for e in ev:
    if e["event"] == "source_binding" and e["step"] in starts:
        ax.plot([starts[e["step"]] - start, e["at_s"] - start], [y_wait, y_wait], color=S2, lw=7, solid_capstyle="butt")
# reobserve waits: approximate as consecutive local_reobserve events within a step, drawn from the previous event
prev = None
for e in ev:
    if e["event"] == "local_reobserve" and prev is not None:
        ax.plot([prev - start, e["at_s"] - start], [y_wait, y_wait], color=S2, lw=7, solid_capstyle="butt", alpha=0.55)
    prev = e["at_s"]
for r in frag:
    ax.plot([r["online_wall_s"] - r["control_timing"]["filter_wall_s"] - r["simulator_step_wall_s"], r["online_wall_s"]], [y_filter, y_filter], color=S3, lw=7, solid_capstyle="butt")
ax.set_yticks([y_filter, y_wait, y_model]); ax.set_yticklabels(["control steps\n(filter+sim)", "perception waits\n(binding / reobserve)", "Astra requests"], fontsize=8.5, color=INK2)
ax.set_ylim(-0.7, 2.7); ax.set_xlabel("online wall time (s)", color=INK2, fontsize=9)
ax.set_xlim(0, 212)
fig.text(0.01, 0.005, "Source: trace.jsonl, events.jsonl, vision/snapshots.jsonl of foundation_vision_harness_V2_t04_can_obstacle_003. Lighter orange = reobserve waits drawn from the preceding event (approximate).",
         color=MUTED, fontsize=7.5)
fig.savefig(OUT, dpi=150, bbox_inches="tight", facecolor=SURF)
print(OUT)
