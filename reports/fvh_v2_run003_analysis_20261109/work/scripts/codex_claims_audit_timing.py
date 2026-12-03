#!/usr/bin/env python
"""codex_claims_audit: recompute every timing/count/motion claim in Codex's write-ups
from events.jsonl, trace.jsonl, snapshots.jsonl, result.json and the request result files.

Read-only on the run folder. Writes a JSON of recomputed values next to this script's
output directory.
"""
import json
import statistics
import sys
from pathlib import Path

import numpy as np

RUN = Path("/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003")
OUT = Path("/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003")
OUT.mkdir(parents=True, exist_ok=True)

events = [json.loads(l) for l in (RUN / "trial/foundation_vision_harness_V2/events.jsonl").open()]
trace = [json.loads(l) for l in (RUN / "trial/trace.jsonl").open()]
snaps = [json.loads(l) for l in (RUN / "trial/foundation_vision_harness_V2/vision/snapshots.jsonl").open()]
result = json.load((RUN / "result.json").open())
summary = json.load((RUN / "trial/summary.json").open())
truth = json.load((RUN / "trial/truth_terminal.json").open())
evalst = json.load((RUN / "trial/terminal_evaluator_status.json").open())

R = {}

# ---------------------------------------------------------------- basic counts
R["events_total"] = len(events)
from collections import Counter
R["event_counts"] = dict(Counter(e["event"] for e in events))
actions = [t for t in trace if t["event"] == "action"]
R["trace_lines"] = len(trace)
R["trace_action_lines"] = len(actions)
R["trace_events"] = dict(Counter(t["event"] for t in trace))
prims = Counter(t["decision"]["primitive"] for t in actions)
R["primitive_counts"] = dict(prims)
R["gripper_close_commands"] = int(sum(1 for t in actions if t["action"][6] > 0))
R["all_actions_gripper_minus1"] = bool(all(t["action"][6] == -1.0 for t in actions))
R["result_status"] = result["status"]
R["online_wall_s"] = result["online_wall_s"]
R["launch_total_wall_s"] = result["launch_total_wall_s"]
R["terminal"] = {k: result["terminal_claim"][k] for k in ("kind", "reason", "step", "wall_s")}
R["terminal_feedback_reason"] = result["terminal_claim"]["evidence"]["reason"]
R["terminal_scene_age_s"] = result["terminal_claim"]["evidence"]["evidence"]["scene_age_s"]
R["grasp_attempts"] = result["agent_stats"]["grasp_attempts"]
R["raw_success"] = result["raw_success_at_terminal"]
R["strict_success"] = result["strict_success"]
R["forbidden_contact_points"] = evalst["collision"]["counts"]["forbidden_contact_points"]
R["collision_detected"] = evalst["collision"]["detected"]
R["source_unchanged"] = result["source_unchanged"]
R["cleanup_errors"] = result["cleanup_errors"]
R["automatic_retry"] = result["automatic_retry"]
R["operator_stop_file_exists"] = (RUN / "trial/operator_stop.request.json").exists()
R["video"] = result["video"]

# ---------------------------------------------------------------- model requests
reqs = [e for e in events if e["event"] == "model_request"]
lat = [e["latency_s"] for e in reqs]
R["model_requests"] = {"n": len(reqs), "ok": sum(1 for e in reqs if e["ok"]),
                       "errors": [e["error_type"] for e in reqs if not e["ok"]],
                       "latencies_s": lat, "sum_s": sum(lat), "mean_s": statistics.mean(lat),
                       "median_s": statistics.median(lat), "max_s": max(lat)}
R["agent_timing"] = result["agent_stats"]["timing"]
online = result["online_wall_s"]
model_s = result["agent_stats"]["timing"]["model_s"]
wait_s = result["agent_stats"]["timing"]["perception_wait_s"]
filt_s = result["agent_stats"]["timing"]["command_filter_s"]
sim_s = result["performance"]["timings"]["simulator_step"]["total_s"]
other = online - model_s - wait_s - filt_s - sim_s
R["timing_partition"] = {"model_s": model_s, "perception_wait_s": wait_s, "filter_s": filt_s,
                         "simulator_s": sim_s, "other_s": other,
                         "pct": {"model": 100 * model_s / online, "perception_wait": 100 * wait_s / online,
                                 "filter": 100 * filt_s / online, "simulator": 100 * sim_s / online,
                                 "other": 100 * other / online}}
R["model_s_equals_sum_latencies"] = abs(model_s - sum(lat)) < 1e-6
# request .result.json elapsed deltas (client-side budget clock)
res_files = sorted((RUN / "trial/requests").glob("*.result.json"))
elapsed = [json.load(f.open())["budget"]["elapsed_s"] for f in res_files]
R["request_result_elapsed_s"] = elapsed
R["request_result_elapsed_deltas_s"] = [elapsed[0]] + [b - a for a, b in zip(elapsed, elapsed[1:])]

# ---------------------------------------------------------------- monotonic -> online mapping
term_ev = next(e for e in events if e["event"] == "terminal")
pt = next(t for t in trace if t["event"] == "policy_terminal")
cs_terminal = term_ev["at_s"] - pt["online_wall_s"]  # lower bound of control_started (trace append happens later)
first_req = next(e for e in events if e["event"] == "model_request")
cs_req = first_req["at_s"] - first_req["latency_s"]  # decision start of step 0 ~ control_started + eps
R["control_started_estimates"] = {"from_terminal": cs_terminal, "from_first_request": cs_req,
                                  "frame0_captured_at_s": snaps[0]["captured_at_s"],
                                  "frame0_online_s_using_terminal_anchor": snaps[0]["captured_at_s"] - cs_terminal}
CS = cs_terminal
def online_of(at): return at - CS

# ---------------------------------------------------------------- expiry timeline
def ev(step, kind, idx=0):
    return [e for e in events if e["event"] == kind and e["step"] == step][idx]
lr49 = ev(49, "local_reobserve", 0)
hand59 = ev(59, "recovery_handoff")
hand61 = ev(61, "recovery_handoff")
cu59 = ev(59, "candidate_unavailable")
cu61 = ev(61, "candidate_unavailable")
R["fingerprint_chain"] = {"step49_local_reobserve": lr49["blocker_fingerprints"],
                          "step59_handoff": hand59["blocker_fingerprints"],
                          "step61_handoff": hand61["blocker_fingerprints"],
                          "all_equal": lr49["blocker_fingerprints"] == hand59["blocker_fingerprints"] == hand61["blocker_fingerprints"],
                          "step49_reason": lr49["reason"], "step59_reason": hand59["reason"], "step61_reason": hand61["reason"]}
R["step59_scene_age_s"] = cu59["evidence"]["scene_age_s"]
R["step61_scene_age_s"] = cu61["evidence"]["scene_age_s"]
f49 = [s for s in snaps if s["frame_id"] == 49][0]
f59 = [s for s in snaps if s["frame_id"] == 59][0]
f60 = [s for s in snaps if s["frame_id"] == 60][0]
R["frame49_age_at_step59_filter_s"] = (cu59["at_s"] - cu59["evidence"]["filter_wall_s"]) - f49["captured_at_s"]
R["frame60_age_at_step61_filter_s"] = (cu61["at_s"] - cu61["evidence"]["filter_wall_s"]) - f60["captured_at_s"]
R["frame60_age_at_generation_s"] = f60["generated_at_s"] - f60["captured_at_s"]
R["step59_handoff_online_s"] = online_of(hand59["at_s"])
R["frame59_generated_online_s"] = online_of(f59["generated_at_s"])
R["frame59_generated_minus_handoff_s"] = f59["generated_at_s"] - hand59["at_s"]
R["frame59_captured_vs_handoff_s"] = f59["captured_at_s"] - hand59["at_s"]
R["frame59_job_running_at_handoff"] = bool(f59["captured_at_s"] < hand59["at_s"] < f59["generated_at_s"])
# robot displacement between step-49 and step-59 feedback states
fb = {e["step"]: np.array(e["state"]) for e in events if e["event"] == "feedback"}
R["robot_disp_step49_to_step59_mm"] = float(np.linalg.norm(fb[59][:3] - fb[49][:3]) * 1000)
R["robot_disp_step59_to_step61_mm"] = float(np.linalg.norm(fb[61][:3] - fb[59][:3]) * 1000)
# step 6 earlier expiry
lr6 = ev(6, "local_reobserve")
R["step6_local_reobserve_reason"] = lr6["reason"]
R["step6_fingerprint"] = lr6["blocker_fingerprints"]

# ---------------------------------------------------------------- source bindings
binds = [e for e in events if e["event"] == "source_binding"]
starts = {e["step"]: e for e in events if e["event"] == "segment_started"}
R["source_bindings"] = []
for b in binds:
    st = starts.get(b["step"])
    R["source_bindings"].append({"step": b["step"], "frame": b["source_frame_id"], "waited": b["waited"],
                                 "activation_to_binding_s": None if st is None or st["at_s"] > b["at_s"] else b["at_s"] - st["at_s"],
                                 "segment_started_after_binding": None if st is None else st["at_s"] > b["at_s"]})
R["all_bindings_waited"] = all(b["waited"] for b in binds)
R["binding_sum_steps_6_48_61_s"] = sum(x["activation_to_binding_s"] for x in R["source_bindings"] if x["step"] in (6, 48, 61))
# step-1 binding wait is inside _refresh before segment_started: measure from the step-1 feedback
fb1 = ev(1, "feedback")
R["step1_feedback_to_binding_s"] = binds[0]["at_s"] - fb1["at_s"]

# ---------------------------------------------------------------- reconstruct perception waits
# each local_reobserve = _refresh(force, wait) -> _wait; the wait starts right after the filter rejection
waits = []
prev = None
for i, e in enumerate(events):
    if e["event"] == "local_reobserve":
        before = events[i - 1]
        waits.append({"step": e["step"], "reason": e["reason"], "approx_wait_s": e["at_s"] - before["at_s"],
                      "prev_event": before["event"]})
R["local_reobserve_waits"] = waits
R["sum_local_reobserve_waits_s"] = sum(w["approx_wait_s"] for w in waits)
R["sum_binding_waits_s"] = R["step1_feedback_to_binding_s"] + sum(
    x["activation_to_binding_s"] for x in R["source_bindings"] if x["activation_to_binding_s"] is not None)
R["reconstructed_perception_wait_s"] = R["sum_local_reobserve_waits_s"] + R["sum_binding_waits_s"]
R["recorded_perception_wait_s"] = wait_s

# ---------------------------------------------------------------- executed motion (51 fragment steps)
frag = [t for t in actions if t["decision"]["primitive"] == "measured_v2_fragment"]
me = [t["decision"]["motion_evidence"] for t in frag]
R["fragment_steps"] = len(frag)
R["fragment_step_ids"] = [t["step"] for t in frag]
R["variant_counts"] = dict(Counter(m["variant"] for m in me))
R["filter_status_counts"] = dict(Counter(m["filter_status"] for m in me))
ages = [m["scene_age_s"] for m in me]
R["scene_age"] = {"min": min(ages), "max": max(ages), "median": statistics.median(ages),
                  "n_above_5s": sum(a > 5 for a in ages), "n_above_20s": sum(a > 20 for a in ages)}
trans = [t["progress"]["translation_m"] for t in frag]
R["translation_mm"] = {"median": statistics.median(trans) * 1000, "mean": statistics.mean(trans) * 1000,
                       "sum": sum(trans) * 1000, "max": max(trans) * 1000, "min": min(trans) * 1000}
filt = [m["filter_wall_s"] for m in me]
R["accepted_filter"] = {"n": len(filt), "total_s": sum(filt), "median_s": statistics.median(filt),
                        "mean_s": statistics.mean(filt), "max_s": max(filt)}
R["agent_motion_stats"] = {k: result["agent_stats"]["motion"][k] for k in
                           ("filter_calls", "filter_s", "dispatched_commands", "execute", "scaled", "reobserve", "candidate_unavailable", "scene_preparations")}
R["agent_filter_latency"] = result["agent_stats"]["motion"]["timing"]["latency"]
nominal = [t for t in frag if t["decision"]["motion_evidence"]["variant"] == "nominal"]
R["nominal_steps"] = [{"step": t["step"], "goal_distance_before_mm": t["progress"]["goal_distance_before_m"] * 1000,
                       "goal_distance_after_mm": t["progress"]["goal_distance_after_m"] * 1000,
                       "scene_age_s": t["decision"]["motion_evidence"]["scene_age_s"]} for t in nominal]
R["scale_values_min_max"] = [min(m["scale"] for m in me), max(m["scale"] for m in me)]
# 5 mm cap check: |accepted translation| * TRANSLATION_SCALE_M. The run used 0.1 m per unit
# (configuration.json osc_translation_scale_m=0.1; action.py L23 TRANSLATION_SCALE_M=max(0.05, env)); the
# filter arithmetic confirms it: accepted scale == 0.005/(|candidate|*0.1) on scaled steps.
SCALE = 0.1
acc_len = [float(np.linalg.norm(m["accepted_action"][:3]) * SCALE) * 1000 for m in me]
cand_len = [float(np.linalg.norm(m["candidate_action"][:3]) * SCALE) * 1000 for m in me]
limits = [min(1., 0.005 / max(np.linalg.norm(m["candidate_action"][:3]) * SCALE, 1e-12), 0.03 / max(np.linalg.norm(m["candidate_action"][3:6]) * 0.5, 1e-12)) for m in me]
R["scale_equals_age_limit_steps"] = int(sum(abs(m["scale"] - l) < 1e-9 for m, l in zip(me, limits)))
R["scale_below_age_limit_steps"] = int(sum(m["scale"] < l - 1e-9 for m, l in zip(me, limits)))
R["scale_check_assuming_0p05"] = int(sum(abs(m["scale"] - min(1., 0.005 / max(np.linalg.norm(m["candidate_action"][:3]) * 0.05, 1e-12))) < 1e-9 for m in me))
R["accepted_command_len_mm"] = {"max": max(acc_len), "median": statistics.median(acc_len),
                                "n_le_5mm": sum(a <= 5.0 + 1e-6 for a in acc_len)}
R["candidate_command_len_mm"] = {"max": max(cand_len), "median": statistics.median(cand_len)}
s31 = next(t for t in actions if t["step"] == 31)
R["step31_example"] = {"candidate_dy": s31["decision"]["motion_evidence"]["candidate_action"][1],
                       "accepted_dy": s31["decision"]["motion_evidence"]["accepted_action"][1],
                       "scale": s31["decision"]["motion_evidence"]["scale"],
                       "scene_age_s": s31["decision"]["motion_evidence"]["scene_age_s"],
                       "translation_mm": s31["progress"]["translation_m"] * 1000}
# per-step period among consecutive fragment steps
per = [b["online_wall_s"] - a["online_wall_s"] for a, b in zip(frag, frag[1:]) if b["step"] == a["step"] + 1]
R["fragment_step_period_s"] = {"median": statistics.median(per), "mean": statistics.mean(per), "n": len(per)}

# ---------------------------------------------------------------- the completed sideways segment (steps 7..45)
seg = [t for t in actions if 7 <= t["step"] <= 45]
R["segment_steps"] = len(seg)
R["segment_all_fragment"] = all(t["decision"]["primitive"] == "measured_v2_fragment" for t in seg)
R["segment_phase_set"] = sorted(set(t["decision"]["phase"] for t in seg))
sr = next(e for e in events if e["event"] == "segment_result")
R["segment_result"] = {"step": sr["step"], "status": sr["outcome"]["status"], "reason": sr["outcome"]["reason"],
                       "executed_steps": sr["outcome"]["evidence"]["executed_steps"]}
target = np.array(seg[0]["decision"]["goal_xyz_m"])
entry = np.array(seg[0]["before_state"][:3])
final = np.array(seg[-1]["after_state"][:3])
R["segment_target_xyz"] = target.tolist()
R["segment_entry_xyz"] = entry.tolist()
R["segment_final_xyz"] = final.tolist()
R["segment_position_error_mm"] = float(np.linalg.norm(final - target) * 1000)
R["segment_net_displacement_mm"] = float(np.linalg.norm(final - entry) * 1000)
R["segment_net_dy_mm"] = float((final - entry)[1] * 1000)
R["segment_path_length_mm"] = sum(t["progress"]["translation_m"] for t in seg) * 1000
R["segment_decision_total_s"] = sum(t["decision_latency_s"] for t in seg)
R["segment_filter_total_s"] = sum(t["control_timing"]["filter_wall_s"] for t in seg)
R["segment_sim_total_s"] = sum(t["simulator_step_wall_s"] for t in seg)
fb6 = ev(6, "feedback"); fb7 = ev(7, "feedback"); fb45 = ev(45, "feedback")
R["segment_prev_feedback_to_result_s"] = sr["at_s"] - fb6["at_s"]
R["segment_first_to_last_action_feedback_s"] = fb45["at_s"] - fb7["at_s"]
R["segment_online_step7_minus_step6_s"] = seg[0]["online_wall_s"] - next(t for t in actions if t["step"] == 6)["online_wall_s"]
R["segment_mean_speed_mm_s_first_to_last_feedback"] = R["segment_net_displacement_mm"] / R["segment_first_to_last_action_feedback_s"]

# ---------------------------------------------------------------- whole-run motion / speed
tot_trans = result["performance"]["progress"]["by_primitive"]["measured_v2_fragment"]["translation_m"] + \
    result["performance"]["progress"]["by_primitive"]["observation_hold"]["translation_m"]
R["total_translation_mm"] = tot_trans * 1000
R["mean_speed_mm_per_s_online"] = tot_trans * 1000 / online
s0 = np.array(actions[0]["before_state"][:3]); s61 = np.array(actions[-1]["after_state"][:3])
R["grip_pos_step0"] = s0.tolist(); R["grip_pos_step61"] = s61.tolist()
R["grip_net_displacement_step0_to_61_mm"] = float(np.linalg.norm(s61 - s0) * 1000)
mugs = {a["atom"][1]: a["numbers"] for a in truth["atoms"]}
handle_pt = np.array([-0.07806204476532524, -0.10718084161470617, 0.5218578666084636])  # Codex-lifted step-1 handle point (frame 0)
R["distances_mm"] = {}
for name, nums in mugs.items():
    o = np.array(nums["origin"]); c = np.array(nums["com"])
    R["distances_mm"][name] = {"origin": o.tolist(), "step0_to_origin": float(np.linalg.norm(s0 - o) * 1000),
                               "step61_to_origin": float(np.linalg.norm(s61 - o) * 1000),
                               "step0_to_origin_xy": float(np.linalg.norm((s0 - o)[:2]) * 1000),
                               "step61_to_origin_xy": float(np.linalg.norm((s61 - o)[:2]) * 1000),
                               "step0_to_com": float(np.linalg.norm(s0 - c) * 1000),
                               "step61_to_com": float(np.linalg.norm(s61 - c) * 1000),
                               "window_disp_mm": nums["window_disp_mm"], "robot_contacts": nums["robot_contacts"]}
R["distances_mm"]["lifted_handle_point_frame0"] = {"point": handle_pt.tolist(),
                                                     "step0": float(np.linalg.norm(s0 - handle_pt) * 1000),
                                                     "step61": float(np.linalg.norm(s61 - handle_pt) * 1000)}
R["final_fingers"] = actions[-1]["after_state"][6:8]
R["gripper_command_final"] = result["agent_stats"]["feedback"]["segment"]["candidates"][0]["gripper"]

# ---------------------------------------------------------------- perception jobs
R["perception_stats"] = result["agent_stats"]["perception"]
frames = [s["frame_id"] for s in snaps]
R["perception_jobs"] = len(snaps)
R["perception_distinct_frames"] = len(set(frames))
R["perception_frames"] = frames
hits = [s["evidence"]["inference_cache"] for s in snaps]
R["cache_hits_both"] = sum(1 for h in hits if h["depth_hit"] and h["segmentation_hit"])
R["cache_hits_depth_only"] = sum(1 for h in hits if h["depth_hit"] and not h["segmentation_hit"])
tm = [s["evidence"]["timings_s"] for s in snaps]
seg_s = sum(t["segmentation_s"] for t in tm); dep_s = sum(t["depth_s"] for t in tm); geo_s = sum(t["geometry_s"] for t in tm)
R["subtimers_s"] = {"segmentation": seg_s, "depth": dep_s, "geometry": geo_s,
                    "worker_minus_subtimers": result["agent_stats"]["perception"]["worker_s"] - seg_s - dep_s - geo_s}
R["gen_minus_captured_s"] = [{"job": i + 1, "frame": s["frame_id"], "gen_minus_cap": s["generated_at_s"] - s["captured_at_s"]} for i, s in enumerate(snaps)]
same = []
for a, b in zip(snaps, snaps[1:]):
    if a["frame_id"] == b["frame_id"]:
        same.append({"frame": b["frame_id"], "publish_interval_s": b["generated_at_s"] - a["generated_at_s"],
                     "both_hits": b["evidence"]["inference_cache"]["depth_hit"] and b["evidence"]["inference_cache"]["segmentation_hit"]})
R["same_frame_publish_intervals"] = same
R["same_frame_publish_interval_mean_s"] = statistics.mean(x["publish_interval_s"] for x in same)
R["identity_counts_by_job"] = [{"job": i + 1, "frame": s["frame_id"], **s["evidence"]["identity_counts"]} for i, s in enumerate(snaps)]
R["self_filter_by_job"] = [{"job": i + 1, "frame": s["frame_id"], "removed": s["evidence"]["self_filter"]["removed"],
                            "robot_query_points": s["evidence"]["self_filter"]["robot_query_points"],
                            "ray_intersections": s["evidence"]["self_filter"]["ray_intersections"]} for i, s in enumerate(snaps)]

# ---------------------------------------------------------------- plan / protocol facts
plans = [e for e in events if e["event"] == "semantic_plan"]
R["plan_segment_counts"] = [len(p["answer"]["segments"]) for p in plans]
first = plans[0]["answer"]["segments"]
R["first_plan_segments"] = [{"id": s["id"], "skill": s["candidates"][0]["skill"], "gripper": s["candidates"][0]["gripper"],
                             "standoff": (s.get("grounding") or {}).get("standoff_m"), "contact_mode": s["contact_mode"],
                             "checkpoint": s["checkpoint"]} for s in first]
pr = next(e for e in events if e["event"] == "protocol_repair")
R["protocol_repair_error"] = pr["error"]
R["protocol_repair_draft_checkpoint"] = json.loads(pr["repair"]["draft_json"])["segments"][0]["checkpoint"]
R["segments_with_anchor_and_no_grounding"] = [{"step": e["step"], "id": e["segment"]["id"], "anchor": e["segment"]["anchor"],
                                               "grounding": e["segment"]["grounding"] is not None,
                                               "skills": [c["skill"] for c in e["segment"]["candidates"]]}
                                              for e in events if e["event"] == "segment_started"]
R["candidate_failure_reasons"] = dict(Counter(e["reason"] for e in events if e["event"] == "candidate_unavailable"))
R["recovery_handoff_reasons"] = [(e["step"], e["reason"]) for e in events if e["event"] == "recovery_handoff"]
R["local_reobserve_reasons"] = [(e["step"], e["reason"]) for e in events if e["event"] == "local_reobserve"]
R["contact_grounding"] = [(e["step"], e["status"], e["reason"], e["evidence"].get("view")) for e in events if e["event"] == "contact_grounding"]
# step-60 request context: what scene age / feedback the model saw
req6 = json.load(sorted((RUN / "trial/requests").glob("000006-*.request.json"))[0].open())
c0 = req6["payload"]["input"][0]["content"][0]
txt = c0["text"] if isinstance(c0, dict) else c0
try:
    j = json.loads(txt)
    ctx = j.get("context", j)
    R["request6_context"] = {"step": j.get("step"), "frame_id": j.get("frame_id"),
                             "scene": {k: ctx.get("scene", {}).get(k) for k in ("frame_id", "revision", "age_s", "external_points", "unresolved_points", "disputed_points", "self_points")},
                             "feedback_reason": (ctx.get("feedback") or {}).get("reason"),
                             "timing": ctx.get("timing")}
except Exception as exc:  # noqa
    R["request6_context"] = {"error": str(exc), "head": txt[:300]}

# ---------------------------------------------------------------- per-step table for the report
R["per_step"] = [{"step": t["step"], "online_s": round(t["online_wall_s"], 3), "prim": t["decision"]["primitive"][:4],
                  "phase": t["decision"]["phase"], "variant": t["decision"]["motion_evidence"].get("variant"),
                  "scale": None if t["decision"]["motion_evidence"].get("scale") is None else round(t["decision"]["motion_evidence"]["scale"], 4),
                  "age_s": None if t["decision"]["motion_evidence"].get("scene_age_s") is None else round(t["decision"]["motion_evidence"]["scene_age_s"], 3),
                  "rev": t["decision"]["motion_evidence"].get("scene_revision"),
                  "trans_mm": round(t["progress"]["translation_m"] * 1000, 3),
                  "filter_s": None if t["decision"]["motion_evidence"].get("filter_wall_s") is None else round(t["decision"]["motion_evidence"]["filter_wall_s"], 3),
                  "decision_s": round(t["decision_latency_s"], 3), "api_s": round(t["decision"]["api_latency_s"], 3)} for t in actions]

(OUT / "codex_claims_audit_timing.json").write_text(json.dumps(R, indent=1, default=float))
print(json.dumps({k: v for k, v in R.items() if k not in ("per_step", "identity_counts_by_job", "self_filter_by_job", "gen_minus_captured_s", "agent_filter_latency")}, indent=1, default=float))
