"""Details for the lineage_vs_plan report: plan targets, blocker evidence at steps 4/46, robot state 59 vs 61,
per-step period, snapshot-use ages, and a cross-check of the frame-0 handle grounding conflict from the saved npz.
Run with: /workspace/gpt_field/.venv-foundation-vision/bin/python -I <this file>
"""
import json, sys
import numpy as np
RUN = "/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003"
TR = RUN + "/trial"
rows = [json.loads(l) for l in open(TR + "/trace.jsonl")]
events = [json.loads(l) for l in open(TR + "/foundation_vision_harness_V2/events.jsonl")]
snaps = [json.loads(l) for l in open(TR + "/foundation_vision_harness_V2/vision/snapshots.jsonl")]
out = {}
# 1. targets named by the model per plan
for e in events:
    if e["event"] == "semantic_plan":
        out.setdefault("plan_targets", []).append({"step": e["step"], "targets": [(t["id"], t["query"], t["role"], t.get("parent_id")) for t in e["answer"]["targets"]],
                                                   "completion_conditions": e["answer"]["completion_conditions"]})
# 2. blocker evidence for candidate_unavailable at steps 4 and 46 and the local_reobserve detail
def blockers(ev):
    found = []
    def visit(v):
        if isinstance(v, dict):
            if v.get("part") is not None:
                found.append({k: v.get(k) for k in ("part", "reason", "owner", "point_object_id", "point_world_m", "overlap_m", "surface_residual_before_m", "surface_residual_after_m")})
            for x in v.values(): visit(x)
        elif isinstance(v, list):
            for x in v: visit(x)
    visit(ev); return found
for e in events:
    if e["event"] in ("candidate_unavailable", "local_reobserve", "recovery_handoff") and e["step"] in (4, 46, 49):
        ev = e.get("evidence", {})
        b = blockers(ev)
        opts = []
        def collect(v):
            if isinstance(v, dict):
                if "option" in v and "reason" in v: opts.append((v["option"], v["reason"]))
                for x in v.values(): collect(x)
            elif isinstance(v, list):
                for x in v: collect(x)
        collect(ev)
        out.setdefault("blockers", []).append({"step": e["step"], "event": e["event"], "reason": e.get("reason"), "rejected_options": opts[:12], "blocker_parts": b[:6]})
# 3. robot state at step 59 (before) vs step 61 terminal (after step 60 hold)
a = {r["step"]: r for r in rows if r["event"] == "action"}
s59b = np.asarray(a[59]["before_state"]); s59a = np.asarray(a[59]["after_state"]); s60a = np.asarray(a[60]["after_state"])
out["state_59_before_vs_60_after_norm_m"] = float(np.linalg.norm(s59b[:3] - s60a[:3]))
out["step60_primitive"] = a[60]["decision"]["primitive"]
out["step60_translation_m"] = a[60]["progress"]["translation_m"]
# 4. per-step period during the completed segment and overall
frag = [r for r in rows if r["event"] == "action" and r["decision"]["primitive"] == "measured_v2_fragment"]
seg = [r for r in frag if 7 <= r["step"] <= 45]
t = np.array([r["online_wall_s"] for r in seg])
out["segment_period_s"] = {"median": float(np.median(np.diff(t))), "mean": float(np.mean(np.diff(t))), "n": len(seg), "span_s": float(t[-1] - t[0])}
out["segment_components_mean_s"] = {"decision": float(np.mean([r["decision_latency_s"] for r in seg])),
                                    "simulator_step": float(np.mean([r["simulator_step_wall_s"] for r in seg])),
                                    "feedback": float(np.mean([r["feedback_wall_s"] for r in seg])),
                                    "recording": float(np.mean([r["recording_submit_wall_s"] for r in seg])),
                                    "filter": float(np.mean([r["control_timing"]["filter_wall_s"] for r in seg]))}
# 5. which snapshot revision each fragment step used, with its publication latency
rev = {s["evidence"]["revision"]: s for s in snaps}
use = []
for r in frag:
    me = r["decision"]["motion_evidence"]
    s = rev[me["scene_revision"]]
    use.append((r["step"], me["scene_revision"], s["frame_id"], round(s["generated_at_s"] - s["captured_at_s"], 2), round(me["scene_age_s"], 2)))
out["snapshot_use"] = use
lat_at_pub = [round(s["generated_at_s"] - s["captured_at_s"], 2) for s in snaps if not s["evidence"]["inference_cache"]["depth_hit"]]
out["fresh_jobs_latency_over_5s"] = int(sum(1 for x in lat_at_pub if x > 5)), len(lat_at_pub)
# 6. grounding cross-check: frame-0 external pixel [174,263] on white_handle -> wrist depth comparison
z = np.load(TR + "/foundation_vision_harness_V2/vision/scene_000001_frame_000000.npz")
K0, W0, D0 = z["camera_0_intrinsics"], z["camera_0_world_to_camera"], z["camera_0_depth_m"]
K1, W1, D1 = z["camera_1_intrinsics"], z["camera_1_world_to_camera"], z["camera_1_depth_m"]
u, v = 174, 263
d = float(D0[v, u])
ray = np.linalg.solve(K0, np.array([u, v, 1.0]))
pw = (ray * d - W0[:3, 3]) @ W0[:3, :3]
pc1 = W1[:3, :3] @ pw + W1[:3, 3]
uv1 = K1 @ pc1; uv1 = uv1[:2] / uv1[2]
c1 = int(np.floor(uv1[0] + .5)); r1 = int(np.floor(uv1[1] + .5))
d1 = float(D1[r1, c1])
out["handle_grounding_crosscheck"] = {"ext_pixel": [u, v], "ext_depth_m": d, "world_m": pw.tolist(), "wrist_proj_px": uv1.tolist(),
                                      "predicted_wrist_z_m": float(pc1[2]), "wrist_da3_z_m": d1, "diff_mm": (d1 - pc1[2]) * 1000.,
                                      "depth_shape": list(D0.shape), "rgb_shape": list(z["camera_0_rgb"].shape),
                                      "npz_keys_sample": [k for k in z.files if "camera" in k][:12]}
json.dump(out, sys.stdout, indent=1, default=str)
