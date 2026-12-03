#!/usr/bin/env python3
"""Recompute every timing / count / motion claim in Codex's write-ups of V2 run 003.

Inputs (read-only): events.jsonl, trace.jsonl, snapshots.jsonl, result.json, summary.json,
truth_terminal.json. Output: JSON printed to stdout and saved next to the script output dir.
Run with: python -I codex_claims_audit_timeline.py
"""
import json, math, statistics, sys
from pathlib import Path

RUN = Path("/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003")
OUT = Path("/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/w1")
OUT.mkdir(parents=True, exist_ok=True)

events = [json.loads(l) for l in (RUN / "trial/foundation_vision_harness_V2/events.jsonl").open()]
trace = [json.loads(l) for l in (RUN / "trial/trace.jsonl").open()]
snaps = [json.loads(l) for l in (RUN / "trial/foundation_vision_harness_V2/vision/snapshots.jsonl").open()]
result = json.load((RUN / "result.json").open())
summary = json.load((RUN / "trial/summary.json").open())
truth = json.load((RUN / "trial/truth_terminal.json").open())
R = {}

def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

# ---------------------------------------------------------------- basic counts
actions = [t for t in trace if t.get("event") == "action"]
R["trace_lines"] = len(trace)
R["action_lines"] = len(actions)
prims = {}
for t in actions:
    prims[t["decision"]["primitive"]] = prims.get(t["decision"]["primitive"], 0) + 1
R["primitive_counts"] = prims
R["event_counts"] = {}
for e in events:
    R["event_counts"][e["event"]] = R["event_counts"].get(e["event"], 0) + 1

# model requests
mr = [e for e in events if e["event"] == "model_request"]
lat = [e["latency_s"] for e in mr]
R["model_requests"] = {"count": len(mr), "accepted": sum(1 for e in mr if e["ok"]),
                       "errors": [e["error_type"] for e in mr if not e["ok"]],
                       "latencies_s": lat, "sum_s": sum(lat), "mean_s": statistics.mean(lat),
                       "median_s": statistics.median(lat)}
R["result_timing"] = {k: result[k] for k in ("online_wall_s", "launch_total_wall_s", "episode_total_wall_s",
                                               "startup_wall_s", "pre_episode_startup_wall_s",
                                               "episode_startup_wall_s", "postprocessing_wall_s", "steps", "status")}
R["agent_timing"] = result["agent_stats"]["timing"]
R["agent_motion_stats"] = {k: v for k, v in result["agent_stats"]["motion"].items() if k != "timing"}
R["agent_filter_latency"] = result["agent_stats"]["motion"]["timing"]["latency"]
R["perception_stats"] = result["agent_stats"]["perception"]
sim_total = result["performance"]["timings"]["simulator_step"]["total_s"]
online = result["online_wall_s"]
model_s = result["agent_stats"]["timing"]["model_s"]
wait_s = result["agent_stats"]["timing"]["perception_wait_s"]
filt_s = result["agent_stats"]["timing"]["command_filter_s"]
other = online - model_s - wait_s - filt_s - sim_total
R["timing_partition_recomputed"] = {
    "model": (model_s, 100 * model_s / online), "perception_wait": (wait_s, 100 * wait_s / online),
    "command_filter": (filt_s, 100 * filt_s / online), "simulator_step": (sim_total, 100 * sim_total / online),
    "other": (other, 100 * other / online)}
R["model_s_equals_sum_of_request_latencies"] = abs(model_s - sum(lat)) < 1e-6
R["grasp_attempts"] = result["agent_stats"]["grasp_attempts"]
R["close_actions"] = sum(1 for t in actions if t["action"][6] > 0)
evalstat = json.load((RUN / "trial/terminal_evaluator_status.json").open())
R["collision"] = {"detected": evalstat["collision"]["detected"],
                  "forbidden_contact_points": evalstat["collision"]["counts"]["forbidden_contact_points"],
                  "checks": evalstat["collision"]["counts"]["checks"],
                  "points_passive_scene": evalstat["collision"]["counts"]["points_passive_scene"],
                  "points_robot_object": evalstat["collision"]["counts"]["points_robot_object"],
                  "points_robot_scene": evalstat["collision"]["counts"]["points_robot_scene"]}
R["terminal"] = {k: result["terminal_claim"][k] for k in ("kind", "reason", "step", "wall_s")}
R["terminal_feedback_reason"] = result["terminal_claim"]["evidence"]["reason"]
R["terminal_scene_age_s"] = result["terminal_claim"]["evidence"]["evidence"]["scene_age_s"]
R["terminal_identity_counts"] = result["terminal_claim"]["evidence"]["evidence"]["scene_identity_counts"]

# ---------------------------------------------------------------- monotonic -> online offset
term = next(e for e in events if e["event"] == "terminal")
started_at = term["at_s"] - term["wall_s"]          # executor started_at (monotonic)
R["policy_started_at_monotonic"] = started_at
R["frame0_captured_at_minus_started"] = snaps[0]["captured_at_s"] - started_at
def online_of(at_s):
    return at_s - started_at

# ---------------------------------------------------------------- fragment steps
frag = [t for t in actions if t["decision"]["primitive"] == "measured_v2_fragment"]
ages = [t["decision"]["motion_evidence"]["scene_age_s"] for t in frag]
variants = {}
for t in frag:
    v = t["decision"]["motion_evidence"]["variant"]
    variants[v] = variants.get(v, 0) + 1
trans_mm = [1000 * dist(t["before_state"][:3], t["after_state"][:3]) for t in frag]
filt_acc = [t["decision"]["motion_evidence"]["filter_wall_s"] for t in frag]
R["fragment_steps"] = {
    "count": len(frag), "policy_steps": [t["decision"]["step"] for t in frag],
    "scene_age_min_s": min(ages), "scene_age_max_s": max(ages), "scene_age_median_s": statistics.median(ages),
    "all_above_5s": all(a > 5 for a in ages), "n_above_5s": sum(1 for a in ages if a > 5),
    "variant_counts": variants,
    "status_scaled": sum(1 for t in frag if t["decision"]["motion_evidence"]["filter_status"] == "scaled"),
    "status_execute": sum(1 for t in frag if t["decision"]["motion_evidence"]["filter_status"] == "execute"),
    "translation_median_mm": statistics.median(trans_mm), "translation_max_mm": max(trans_mm),
    "translation_sum_mm": sum(trans_mm),
    "accepted_filter_total_s_from_trace": sum(filt_acc), "accepted_filter_median_s_from_trace": statistics.median(filt_acc),
    "commanded_len_mm_median": statistics.median(
        [1000 * 0.05 * math.sqrt(sum(x * x for x in t["action"][:3])) for t in frag]),
    "commanded_len_mm_max": max(1000 * 0.05 * math.sqrt(sum(x * x for x in t["action"][:3])) for t in frag),
}
# per-step trace table
R["per_step"] = [{"trace_step": t["step"], "policy_step": t["decision"]["step"], "prim": t["decision"]["primitive"],
                  "variant": t["decision"]["motion_evidence"].get("variant"),
                  "scale": t["decision"]["motion_evidence"].get("scale"),
                  "scene_age_s": t["decision"]["motion_evidence"].get("scene_age_s"),
                  "filter_wall_s": t["decision"]["motion_evidence"].get("filter_wall_s"),
                  "trans_mm": 1000 * dist(t["before_state"][:3], t["after_state"][:3]),
                  "online_s": t["online_wall_s"], "decision_latency_s": t["decision_latency_s"]} for t in actions]

# step 31 example (trace step 31 == policy step 30)
t31 = next(t for t in actions if t["step"] == 31)
me = t31["decision"]["motion_evidence"]
R["trace_step31"] = {"policy_step": t31["decision"]["step"], "candidate_dy": me["candidate_action"][1],
                     "accepted_dy": me["accepted_action"][1], "scale": me["scale"], "scene_age_s": me["scene_age_s"],
                     "trans_mm": 1000 * dist(t31["before_state"][:3], t31["after_state"][:3])}

# ---------------------------------------------------------------- completed sideways segment
seg_res = next(e for e in events if e["event"] == "segment_result")
ev = seg_res["outcome"]["evidence"]
seg_steps = [t for t in actions if 6 <= t["decision"]["step"] <= 44]
first_fb = next(e for e in events if e["event"] == "feedback" and e["step"] == 6)   # feedback after step 5 (hold)
fb7 = next(e for e in events if e["event"] == "feedback" and e["step"] == 7)        # after first action
fb45 = next(e for e in events if e["event"] == "feedback" and e["step"] == 45)      # after last action
start = seg_steps[0]["before_state"][:3]
end = seg_steps[-1]["after_state"][:3]
path = sum(dist(t["before_state"][:3], t["after_state"][:3]) for t in seg_steps)
R["sideways_segment"] = {
    "segment_result_step": seg_res["step"], "executed_steps": ev["executed_steps"],
    "action_policy_steps": [seg_steps[0]["decision"]["step"], seg_steps[-1]["decision"]["step"]],
    "n_actions": len(seg_steps), "position_error_m": ev["position_error_m"],
    "nominal_delta": [-0.0, -0.05, 0.0], "net_displacement_m": [e - s for s, e in zip(start, end)],
    "net_lateral_dy_mm": 1000 * (end[1] - start[1]), "net_norm_mm": 1000 * dist(start, end),
    "path_length_mm": 1000 * path,
    "elapsed_prev_feedback_to_completion_s": fb45["at_s"] - first_fb["at_s"],
    "elapsed_first_action_fb_to_last_action_fb_s": fb45["at_s"] - fb7["at_s"],
    "elapsed_first_action_fb_to_last_action_fb_online": seg_steps[-1]["online_wall_s"] - seg_steps[0]["online_wall_s"],
    "filter_total_s": sum(t["decision"]["motion_evidence"]["filter_wall_s"] for t in seg_steps),
    "decision_total_s": sum(t["decision_latency_s"] for t in seg_steps),
    "simulator_total_s": sum(t["simulator_step_wall_s"] for t in seg_steps),
    "mean_speed_mm_per_s_first_to_last_fb": 1000 * path / (fb45["at_s"] - fb7["at_s"]),
    "mean_speed_mm_per_s_prev_fb_to_completion": 1000 * path / (fb45["at_s"] - first_fb["at_s"]),
}

# ---------------------------------------------------------------- expiry recovery timeline
def ev_at(name, step, idx=0):
    xs = [e for e in events if e["event"] == name and e["step"] == step]
    return xs[idx] if xs else None
lr49 = ev_at("local_reobserve", 49, 0)
cu59 = ev_at("candidate_unavailable", 59)
rh59 = ev_at("recovery_handoff", 59)
mr6 = ev_at("model_request", 60)
sb61 = ev_at("source_binding", 61)
cu61 = ev_at("candidate_unavailable", 61)
rh61 = ev_at("recovery_handoff", 61)
frame59 = next(s for s in snaps if s["frame_id"] == 59)
frame60 = next(s for s in snaps if s["frame_id"] == 60)
frame49 = next(s for s in snaps if s["frame_id"] == 49)
R["expiry_chain"] = {
    "step49_local_reobserve_reason": lr49["reason"], "step49_fingerprints": lr49["blocker_fingerprints"],
    "step59_reason": cu59["reason"], "step59_scene_age_s": cu59["evidence"]["scene_age_s"],
    "step59_fingerprints": rh59["blocker_fingerprints"],
    "age_check_frame49_at_step59": rh59["at_s"] - frame49["captured_at_s"],
    "frame59_captured_at_online": online_of(frame59["captured_at_s"]),
    "frame59_published_online": online_of(frame59["generated_at_s"]),
    "handoff59_online": online_of(rh59["at_s"]),
    "frame59_publish_minus_handoff_s": frame59["generated_at_s"] - rh59["at_s"],
    "frame59_submitted_before_handoff": frame59["captured_at_s"] < rh59["at_s"],
    "request6_latency_s": mr6["latency_s"],
    "frame60_captured_online": online_of(frame60["captured_at_s"]),
    "frame60_published_online": online_of(frame60["generated_at_s"]),
    "frame60_age_at_publish_s": frame60["generated_at_s"] - frame60["captured_at_s"],
    "frame60_age_at_binding_s": sb61["at_s"] - frame60["captured_at_s"],
    "frame60_age_at_filter_s": cu61["evidence"]["scene_age_s"],
    "step61_fingerprints": rh61["blocker_fingerprints"],
    "same_fingerprint_49_59_61": lr49["blocker_fingerprints"] == rh59["blocker_fingerprints"] == rh61["blocker_fingerprints"],
    "step61_filter_wall_s": cu61["evidence"]["filter_wall_s"],
}
# robot motion between step 49 and 59 and 61 (view.state used by _failure_keys)
def state_at_policy_step(k):
    t = next(t for t in actions if t["decision"]["step"] == k)
    return t["before_state"]
s49, s59, s61 = state_at_policy_step(49), state_at_policy_step(59), state_at_policy_step(60)
fb61 = next(e for e in events if e["event"] == "feedback" and e["step"] == 61)
R["robot_change_49_to_59"] = {"position_mm": 1000 * dist(s49[:3], s59[:3]),
                              "rotvec_rad": dist(s49[3:6], s59[3:6]), "fingers_mm": 1000 * max(abs(a - b) for a, b in zip(s49[6:8], s59[6:8]))}
R["robot_change_49_to_61"] = {"position_mm": 1000 * dist(s49[:3], fb61["state"][:3]),
                              "rotvec_rad": dist(s49[3:6], fb61["state"][3:6])}
R["robot_change_59_to_61"] = {"position_mm": 1000 * dist(s59[:3], fb61["state"][:3])}

# ---------------------------------------------------------------- source bindings
sbs = [e for e in events if e["event"] == "source_binding"]
R["source_bindings"] = [{"step": e["step"], "frame": e["source_frame_id"], "waited": e["waited"]} for e in sbs]
R["all_bindings_waited"] = all(e["waited"] for e in sbs)
binding_waits = {}
for e in sbs:
    ss = ev_at("segment_started", e["step"])
    binding_waits[e["step"]] = None if ss is None else e["at_s"] - ss["at_s"]
R["activation_to_binding_s"] = binding_waits
R["activation_to_binding_sum_6_48_61"] = sum(binding_waits[k] for k in (6, 48, 61))
# which candidates were active at those bindings
for e in sbs:
    ss = ev_at("segment_started", e["step"])
    if ss:
        seg = ss["segment"]
        R.setdefault("binding_segments", {})[e["step"]] = {
            "anchor": seg["anchor"], "grounding": seg["grounding"] is not None,
            "candidate0_skill": seg["candidates"][0]["skill"], "contact_mode": seg["contact_mode"]}
# step 45 segment_02 resolution used anchor correction?
cs45 = ev_at("candidate_selected", 45)
ss45 = ev_at("segment_started", 45)
R["step45_segment02"] = {"nominal_xyz": ss45["segment"]["candidates"][0]["xyz_m"], "resolved_xyz": cs45["resolved"]["xyz_m"],
                         "anchor_correction_m": [r - n for r, n in zip(cs45["resolved"]["xyz_m"], ss45["segment"]["candidates"][0]["xyz_m"])]}

# ---------------------------------------------------------------- perception jobs
R["perception_jobs"] = {"jobs": len(snaps), "distinct_frames": len({s["frame_id"] for s in snaps}),
                        "frames": [s["frame_id"] for s in snaps]}
hits_both = [s for s in snaps if s["evidence"]["inference_cache"]["depth_hit"] and s["evidence"]["inference_cache"]["segmentation_hit"]]
R["perception_jobs"]["cache_hits_both"] = len(hits_both)
R["perception_jobs"]["cache_hits_depth_only"] = sum(1 for s in snaps if s["evidence"]["inference_cache"]["depth_hit"] and not s["evidence"]["inference_cache"]["segmentation_hit"])
sub = {"segmentation_s": 0, "depth_s": 0, "geometry_s": 0}
for s in snaps:
    for k in sub:
        sub[k] += s["evidence"]["timings_s"][k]
R["perception_jobs"]["subtimers_s"] = sub
R["perception_jobs"]["worker_s"] = result["agent_stats"]["perception"]["worker_s"]
R["perception_jobs"]["worker_minus_subtimers_s"] = result["agent_stats"]["perception"]["worker_s"] - sum(sub.values())
R["perception_jobs"]["publish_latency_s"] = [{"frame": s["frame_id"], "generated_minus_captured_s": s["generated_at_s"] - s["captured_at_s"]} for s in snaps]
# same-frame republish intervals
by_frame = {}
for s in snaps:
    by_frame.setdefault(s["frame_id"], []).append(s["generated_at_s"])
R["perception_jobs"]["same_frame_publish_intervals_s"] = {f: [b - a for a, b in zip(v, v[1:])] for f, v in by_frame.items() if len(v) > 1}
# for cache-hit jobs, how long did the worker spend (generated - previous publish) -> equals interval

# ---------------------------------------------------------------- protocol repair
pr = next(e for e in events if e["event"] == "protocol_repair")
R["protocol_repair"] = {"step": pr["step"], "error": pr["error"], "request_latency_s": mr[1]["latency_s"], "ordinal": mr[1]["ordinal"]}

# ---------------------------------------------------------------- grounding
cg = next(e for e in events if e["event"] == "contact_grounding")
R["contact_grounding"] = {"step": cg["step"], "status": cg["status"], "reason": cg["reason"], "evidence": cg["evidence"]}

# ---------------------------------------------------------------- distances to mugs (omissions)
mugs = {a["atom"][1]: a["numbers"] for a in truth["atoms"]}
s0 = actions[0]["before_state"]
sT = actions[-1]["after_state"]
R["grip_distances"] = {}
for name, n in mugs.items():
    R["grip_distances"][name] = {"origin": n["origin"], "com": n["com"],
        "step0_to_origin_m": dist(s0[:3], n["origin"]), "end_to_origin_m": dist(sT[:3], n["origin"]),
        "step0_to_com_m": dist(s0[:3], n["com"]), "end_to_com_m": dist(sT[:3], n["com"]),
        "step0_xy_to_origin_m": dist(s0[:2], n["origin"][:2]), "end_xy_to_origin_m": dist(sT[:2], n["origin"][:2]),
        "window_disp_mm": n["window_disp_mm"], "robot_contacts": n["robot_contacts"]}
R["grip_start"] = s0[:3]
R["grip_end"] = sT[:3]
R["grip_total_displacement_mm"] = 1000 * dist(s0[:3], sT[:3])
# the lifted handle point from Codex analysis_detail (frame 0 pixel [174,263]) is recomputed in the geometry script
# min distance over the whole run to porcelain mug origin
pm = mugs["porcelain_mug_1"]["origin"]
dmin = min(dist(t["after_state"][:3], pm) for t in actions)
R["min_grip_to_porcelain_origin_m_over_run"] = dmin
R["porcelain_handle_lifted_point_codex"] = [-0.07806204476532524, -0.10718084161470617, 0.5218578666084636]
R["step0_to_lifted_handle_m"] = dist(s0[:3], R["porcelain_handle_lifted_point_codex"])
R["end_to_lifted_handle_m"] = dist(sT[:3], R["porcelain_handle_lifted_point_codex"])

# ---------------------------------------------------------------- speeds
R["speed"] = {"online_s": online, "arm_path_mm_all_actions": 1000 * sum(dist(t["before_state"][:3], t["after_state"][:3]) for t in actions),
              "mean_mm_per_s_over_online": 1000 * sum(dist(t["before_state"][:3], t["after_state"][:3]) for t in actions) / online,
              "max_step_translation_mm": max(trans_mm)}

# ---------------------------------------------------------------- veto reasons seen in run
reasons = {}
for e in events:
    if e["event"] == "candidate_unavailable":
        reasons[e["reason"]] = reasons.get(e["reason"], 0) + 1
        for opt in (e.get("evidence") or {}).get("rejected_options", []):
            key = "option:" + opt["option"] + "->" + opt["reason"]
            reasons[key] = reasons.get(key, 0) + 1
R["rejection_reasons_in_events"] = reasons
R["candidate_failure_reasons_recomputed"] = {k: v for k, v in reasons.items() if not k.startswith("option:")}

# per-step decision latency for the holds (model waits)
R["hold_steps"] = [{"policy_step": t["decision"]["step"], "decision_latency_s": t["decision_latency_s"],
                    "api_latency_s": t["decision"]["api_latency_s"]} for t in actions if t["decision"]["primitive"] == "observation_hold"]

R["hold_decision_latency_sum_s"] = sum(h["decision_latency_s"] for h in R["hold_steps"])
R["hold_decision_latency_share_of_online"] = R["hold_decision_latency_sum_s"] / online
R["fragment_decision_latency_sum_s"] = sum(t["decision_latency_s"] for t in frag)
# steady-state response: V1 MotionConfig translation_a=.711, translation_b=.0732 -> per-step fraction b/(1-a)
R["response_model_steady_state_fraction"] = 0.0732 / (1 - 0.711)
R["response_model_predicted_step_mm_for_5mm_command"] = 5.0 * 0.0732 / (1 - 0.711)
R["observed_steady_step_mm"] = statistics.median(trans_mm[5:38])
R["simulator_user_check_osc_translation_scale_m"] = json.load((RUN / "trial/simulator.json").open())["metadata"]["user_check_osc_translation_scale_m"]
R["first_robot_role_target_step"] = next(e["step"] for e in events if e["event"] == "semantic_plan"
                                         and any(t.get("role") == "robot" for t in e["answer"]["targets"]))
R["step46_block"] = {"filter_calls": next(t for t in actions if t["decision"]["step"] == 46)["decision"]["control_timing"],
                     "segment02_target": cs45["resolved"]["xyz_m"]}
json.dump(R, (OUT / "codex_claims_audit_timeline.json").open("w"), indent=1, default=float)
print(json.dumps({k: v for k, v in R.items() if k != "per_step"}, indent=1, default=float))
