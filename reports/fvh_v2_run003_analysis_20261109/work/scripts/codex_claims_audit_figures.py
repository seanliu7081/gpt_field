#!/usr/bin/env python
"""codex_claims_audit: figures + a few extra per-step statistics (unresolved-nearby slowdown exposure).

Fig 1: scene age of the scene used by each dispatched fragment step vs online time, with the 5 s
       slow threshold and 20 s expiry, model-request windows and perception publish times.
Fig 2: the step-4 'link5 blocker' source pixel [290,6] on the external upright raster (frame 4) with
       the 5x5 depth patch, and the frame-0 handle pixel [174,263] / its wrist reprojection [377,339].
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = Path("/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003")
VIS = RUN / "trial/foundation_vision_harness_V2/vision"
OUT = Path("/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003")
FIG = OUT / "figures"; FIG.mkdir(exist_ok=True, parents=True)

events = [json.loads(l) for l in (RUN / "trial/foundation_vision_harness_V2/events.jsonl").open()]
trace = [json.loads(l) for l in (RUN / "trial/trace.jsonl").open()]
snaps = [json.loads(l) for l in (VIS / "snapshots.jsonl").open()]
actions = [t for t in trace if t["event"] == "action"]
term_ev = next(e for e in events if e["event"] == "terminal")
pt = next(t for t in trace if t["event"] == "policy_terminal")
CS = term_ev["at_s"] - pt["online_wall_s"]

frag = [t for t in actions if t["decision"]["primitive"] == "measured_v2_fragment"]
S = {}
S["steps_with_unknown_nearby_gt0"] = sum(1 for t in frag if (t["decision"]["motion_evidence"].get("unknown_nearby_points") or 0) > 0)
S["unknown_nearby_points_per_step"] = [(t["step"], t["decision"]["motion_evidence"].get("unknown_nearby_points")) for t in frag]
S["steps_with_rejected_options_logged"] = sum(1 for t in frag if t["decision"]["motion_evidence"].get("rejected_options"))
S["rejected_option_reasons_in_accepted_steps"] = {}
for t in frag:
    for r in t["decision"]["motion_evidence"].get("rejected_options") or []:
        k = r["option"] + ":" + r["reason"]
        S["rejected_option_reasons_in_accepted_steps"][k] = S["rejected_option_reasons_in_accepted_steps"].get(k, 0) + 1
S["response_model_slowdown_steps"] = sum(1 for t in frag if t["decision"]["motion_evidence"].get("response_model_slowdown"))
S["existing_external_conflicts_gt0_steps"] = sum(1 for t in frag if (t["decision"]["motion_evidence"].get("existing_external_conflicts") or 0) > 0)

# ---------------- Fig 1
fig, ax = plt.subplots(figsize=(11, 4.2))
xs = [t["online_wall_s"] for t in frag]; ys = [t["decision"]["motion_evidence"]["scene_age_s"] for t in frag]
ax.plot(xs, ys, "o-", ms=3, lw=1, color="#1f77b4", label="scene age used by dispatched fragment step")
ax.axhline(5, color="#ff7f0e", ls="--", lw=1, label="stale_slow_s = 5 s (cap 5 mm, motion.py L308-310)")
ax.axhline(20, color="#d62728", ls="--", lw=1, label="unavailable_scene_s = 20 s (scene_expired, L303-304)")
for e in events:
    if e["event"] == "model_request":
        t1 = e["at_s"] - CS; t0 = t1 - e["latency_s"]
        ax.axvspan(t0, t1, color="#999999", alpha=.25, lw=0)
for s in snaps:
    ax.axvline(s["generated_at_s"] - CS, color="#2ca02c", alpha=.35, lw=.8)
for st, lab in ((59, "step 59 expired (20.05 s)"), (61, "step 61 expired (30.61 s)")):
    e = [x for x in events if x["event"] == "candidate_unavailable" and x["step"] == st][0]
    ax.plot([e["at_s"] - CS], [e["evidence"]["scene_age_s"]], "x", color="#d62728", ms=9, mew=2)
    ax.annotate(lab, (e["at_s"] - CS, e["evidence"]["scene_age_s"]), textcoords="offset points", xytext=(-90, 8), fontsize=8)
ax.set_xlabel("online wall time [s] (trace online_wall_s; events mapped with control_started = terminal.at_s - 208.387)")
ax.set_ylabel("scene age [s]")
ax.set_title("V2 run 003: every dispatched fragment step used a scene older than 5 s (grey = model requests, green = perception publishes)")
ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(FIG / "codex_claims_audit_scene_age_timeline.png", dpi=130); plt.close(fig)

# ---------------- Fig 2
z4 = np.load(VIS / "scene_000004_frame_000004.npz", allow_pickle=False)
z0 = np.load(VIS / "scene_000002_frame_000000.npz", allow_pickle=False)
fig, axs = plt.subplots(1, 3, figsize=(14, 4.8))
ax = axs[0]; ax.imshow(z4["camera_0_rgb"]); ax.plot([290], [6], "r+", ms=14, mew=2)
ax.add_patch(plt.Rectangle((151, 0), 345 - 151, 175, fill=False, ec="y", lw=1, ls="--"))
ax.set_title("frame 4 external (NPZ upright): step-4 link5 blocker pixel [290,6]\nyellow = model robot box (plan 3, frame 5)", fontsize=9); ax.axis("off")
ax = axs[1]; d = z4["camera_0_depth_m"][0:30, 270:310]
im = ax.imshow(d, cmap="viridis", extent=(270, 310, 30, 0)); ax.plot([290], [6], "r+", ms=14, mew=2)
ax.add_patch(plt.Rectangle((288 - .5, 4 - .5), 5, 5, fill=False, ec="r", lw=1))
ax.set_title("DA3 depth crop (rows 0-30, cols 270-310); 5x5 span 26.3 mm < tol 34.8 mm", fontsize=9); plt.colorbar(im, ax=ax, fraction=.046, label="depth [m]")
ax = axs[2]; ax.imshow(z0["camera_1_rgb"]); ax.plot([377.3], [338.9], "r+", ms=14, mew=2)
ax.add_patch(plt.Rectangle((343, 318), 60, 49, fill=False, ec="y", lw=1, ls="--"))
ax.set_title("frame 0 wrist: reprojection of external handle pixel [174,263] -> [377.3,338.9]\n(cam-z 0.263 m vs DA3 0.307 m; yellow = model wrist handle box)", fontsize=9); ax.axis("off")
fig.tight_layout(); fig.savefig(FIG / "codex_claims_audit_pixels.png", dpi=130); plt.close(fig)

(OUT / "codex_claims_audit_figures_stats.json").write_text(json.dumps(S, indent=1))
print(json.dumps(S, indent=1))
print("figures:", sorted(str(p) for p in FIG.glob("codex_claims_audit_*.png")))
