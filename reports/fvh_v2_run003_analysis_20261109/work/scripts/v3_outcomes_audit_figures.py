"""Two static figures for the V3 outcome audit (palette validated with the dataviz validator: #2a78d6 / #eb6834 on #fcfcfb)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
BASE = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003"
D = json.load(open(BASE + "/results/v3_outcomes_audit_runs.json"))
PD = json.load(open(BASE + "/results/v3_outcomes_audit_placement_decomp.json"))
ME = json.load(open(BASE + "/results/v3_outcomes_audit_measure.json"))
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
S1, S2 = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})

# ---------------- Figure 1: online time per run, model vs everything else, outcome written beside each bar
ORDER = [("T04 can obstacle", [("r1", "t04_can_obstacle_001"), ("r1", "t04_can_obstacle_006"), ("r1", "t04_can_obstacle_008"), ("r2", "t04_can_obstacle_002"), ("r2", "t04_can_obstacle_009"),
                               ("r3", "t04_can_obstacle_003"), ("r3", "t04_can_obstacle_005"), ("r3", "t04_can_obstacle_007"), ("r4", "t04_can_obstacle_004")]),
         ("T08 bottle obstacle", [("r1", "t08_bottle_obstacle_001"), ("r1", "t08_bottle_obstacle_004"), ("r2", "t08_bottle_obstacle_005"), ("r3", "t08_bottle_obstacle_002"), ("r3", "t08_bottle_obstacle_003")]),
         ("T07 original", [("r1", "t07_original_001")])]
rows = []
for task, lst in ORDER:
    for rev, n in lst:
        r = D[n]; f = r["flags_recomputed"]
        if r["status"] == "user_stop":
            oc = "user stop, no success"
        elif f["combined"]:
            oc = "combined success"
        elif f["raw_at_terminal"]:
            oc = "raw only (not at rest at finish)"
        elif f["strict_at_terminal"]:
            oc = "fail: on support, >30 mm off-centre"
        else:
            oc = "fail: raw and strict"
        rows.append((task, rev, n, r["model_s_sum_events"], r["online_wall_s_result"] - r["model_s_sum_events"], oc))
    rows.append(None)
rows = rows[:-1]
fig, ax = plt.subplots(figsize=(10.5, 6.6), dpi=140)
y = 0; yt = []; yl = []; ys = []
for row in rows:
    if row is None:
        y += 0.8; continue
    task, rev, n, m, o, oc = row
    ax.barh(y, m, height=0.52, color=S1, edgecolor=SURF, linewidth=1.5, zorder=3)
    ax.barh(y, o, left=m, height=0.52, color=S2, edgecolor=SURF, linewidth=1.5, zorder=3)
    ax.text(m + o + 10, y, "%.0f s  ·  %s" % (m + o, oc), va="center", ha="left", fontsize=8.2, color=INK)
    yt.append(y); yl.append("%s  %s  #%s" % (task.split()[0], rev, n[-3:])); y += 1
ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=8.5)
ax.invert_yaxis()
ax.set_xlim(0, 1500); ax.set_xlabel("online wall seconds (reset to finish claim or operator stop)")
ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0); ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=S1), plt.Rectangle((0, 0), 1, 1, color=S2)], labels=["waiting for the model", "everything else (simulator, guard, vision tools, logging)"],
          loc="lower right", frameon=False, fontsize=8.5)
ax.set_title("Fifteen V3 runs: online time and outcome under the runner's own rule", loc="left", fontsize=11, color=INK, pad=10)
fig.tight_layout()
fig.savefig(BASE + "/figures/v3_outcomes_audit_time_outcome.png")
plt.close(fig)

# ---------------- Figure 2: T04 placement offsets and DA3 plate-point errors relative to the frozen plate centre
fig, ax = plt.subplots(figsize=(7.4, 6.4), dpi=140)
F = np.array([w["final_err_mm"] for w in PD])
P = np.array([r["err_xy_mm"] for r in ME["t04_plate_point_error"]["rows"]])
ax.add_patch(Circle((0, 0), 30, fill=False, edgecolor=INK2, linewidth=1.0, zorder=2))
ax.text(21.5, 22.5, "30 mm raw limit", fontsize=8, color=INK2, ha="left", va="bottom")
ax.axhline(0, color=GRID, linewidth=0.8, zorder=1); ax.axvline(0, color=GRID, linewidth=0.8, zorder=1)
ax.scatter(P[:, 1], P[:, 0], s=58, marker="s", color=S2, edgecolor=SURF, linewidth=1.6, zorder=3, label="DA3 point at the model's plate pixel (16 measurements)")
ax.scatter(F[:, 1], F[:, 0], s=64, marker="o", color=S1, edgecolor=SURF, linewidth=1.6, zorder=4, label="final mug origin (18 placements, 9 runs)")
for w in PD:
    d = w["final_dist_mm_from_init_centre"]
    if d > 36 or (w["run"].endswith("008") and w["mug"].startswith("porc")):
        ax.annotate("%s %s" % (w["run"].replace("_can_obstacle", "").replace("t04_", "#"), "white" if w["mug"].startswith("porc") else "yellow"),
                    (w["final_err_mm"][1], w["final_err_mm"][0]), textcoords="offset points", xytext=(8, -3), fontsize=7.8, color=INK)
ax.set_aspect("equal"); ax.set_xlim(-45, 45); ax.set_ylim(-70, 30)
ax.set_xlabel("offset along world y, mm (left / right in the external view)"); ax.set_ylabel("offset along world x, mm (negative = towards the robot)")
ax.grid(True, color=GRID, linewidth=0.6, zorder=0)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.27), frameon=False, fontsize=8.5, ncol=1)
ax.set_title("T04: where the mugs ended and where the plate was measured,\nrelative to the true plate centre (frozen initial state)", loc="left", fontsize=10.5, color=INK, pad=8)
fig.tight_layout()
fig.savefig(BASE + "/figures/v3_outcomes_audit_t04_placement.png")
plt.close(fig)
print("saved figures")
