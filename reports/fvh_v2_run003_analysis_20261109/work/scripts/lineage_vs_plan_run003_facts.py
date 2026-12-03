"""Metre conversion: normalised action x TRANSLATION_SCALE_M = 0.1 m (configuration.json osc_translation_scale_m=0.1;
action.py:20-23 TRANSLATION_SCALE_M=max(0.05, USER_CHECK_TRANSIT_ACTION_M)). Check: a 0.05-unit accepted command realised 1.26 mm/step
= 5.0 mm x rho 0.254 (EXC-0 plant), which only holds at 0.1 m/unit.

Re-derive run-003 facts used in the lineage_vs_plan report from saved logs only.

Reads: trace.jsonl, foundation_vision_harness_V2/events.jsonl, vision/snapshots.jsonl,
summary.json, terminal_evaluator_status.json. Writes a JSON of the numbers to stdout.
Run with: /workspace/gpt_field/.venv-foundation-vision/bin/python -I <this file>
"""
import json, sys
from collections import Counter
import numpy as np

RUN = "/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003"
TR = RUN + "/trial"
rows = [json.loads(l) for l in open(TR + "/trace.jsonl")]
events = [json.loads(l) for l in open(TR + "/foundation_vision_harness_V2/events.jsonl")]
snaps = [json.loads(l) for l in open(TR + "/foundation_vision_harness_V2/vision/snapshots.jsonl")]
summary = json.load(open(TR + "/summary.json"))
evaluator = json.load(open(TR + "/terminal_evaluator_status.json"))

out = {}
actions = [r for r in rows if r["event"] == "action"]
out["trace_actions"] = len(actions)
prims = Counter(r["decision"]["primitive"] for r in actions)
out["primitives"] = dict(prims)
frag = [r for r in actions if r["decision"]["primitive"] == "measured_v2_fragment"]
out["fragment_steps"] = [r["step"] for r in frag]

# scene age / variant / scale / translation per fragment step
ages = np.array([r["decision"]["motion_evidence"]["scene_age_s"] for r in frag])
variants = Counter(r["decision"]["motion_evidence"]["variant"] for r in frag)
scales = np.array([r["decision"]["motion_evidence"]["scale"] for r in frag])
status = Counter(r["decision"]["motion_evidence"]["filter_status"] for r in frag)
trans = np.array([r["progress"]["translation_m"] for r in frag])
filt = np.array([r["decision"]["motion_evidence"]["filter_wall_s"] for r in frag])
cand = np.array([np.linalg.norm(np.asarray(r["decision"]["motion_evidence"]["candidate_action"][:3]) * 0.1) for r in frag])
acc = np.array([np.linalg.norm(np.asarray(r["decision"]["motion_evidence"]["accepted_action"][:3]) * 0.1) for r in frag])
out["scene_age_s"] = {"min": float(ages.min()), "max": float(ages.max()), "median": float(np.median(ages)),
                      "n_over_5s": int((ages > 5).sum()), "n": int(len(ages))}
out["variants"] = dict(variants)
out["filter_status"] = dict(status)
out["scale_counts"] = dict(Counter(np.round(scales, 3).tolist()))
out["translation_per_step_m"] = {"median": float(np.median(trans)), "mean": float(trans.mean()),
                                 "max": float(trans.max()), "sum": float(trans.sum())}
out["candidate_translation_m"] = {"median": float(np.median(cand)), "max": float(cand.max())}
out["accepted_translation_m"] = {"median": float(np.median(acc)), "max": float(acc.max())}
out["filter_wall_s_accepted"] = {"median": float(np.median(filt)), "mean": float(filt.mean()),
                                 "sum": float(filt.sum()), "max": float(filt.max())}
# per-act filter accounting (includes rejected calls in that act)
ct_sum = sum(r["control_timing"]["filter_wall_s"] for r in actions)
ct_calls = sum(r["control_timing"]["filter_calls"] for r in actions)
out["control_timing_filter"] = {"sum_s": ct_sum, "calls": ct_calls}

# unresolved nearby / unknown points context on accepted steps
near = [r["decision"]["motion_evidence"].get("unknown_nearby_points") for r in frag]
out["unknown_nearby_points"] = {"n_nonzero": int(sum(1 for n in near if n)), "max": max(n for n in near if n is not None)}
ext = [r["decision"]["motion_evidence"].get("external_surface_points") for r in frag]
unres = [r["decision"]["motion_evidence"].get("unresolved_points") for r in frag]
out["external_points_range"] = [min(ext), max(ext)]
out["unresolved_points_range"] = [min(unres), max(unres)]

# completed segment: steps 7..45 (fragment steps of segment_01 of plan 3)
seg = [r for r in frag if 6 <= r["step"] <= 44]  # trace step index = before-step; events report step 45 at completion
b = np.asarray(seg[0]["before_state"][:3]); a = np.asarray(seg[-1]["after_state"][:3])
out["completed_segment"] = {"trace_steps": [seg[0]["step"], seg[-1]["step"]], "n_steps": len(seg),
                            "net_displacement_m": (a - b).tolist(), "net_norm_m": float(np.linalg.norm(a - b)),
                            "path_length_m": float(sum(r["progress"]["translation_m"] for r in seg)),
                            "online_first_s": seg[0]["online_wall_s"], "online_last_s": seg[-1]["online_wall_s"]}

# online timing partition recomputed from runner timings
tim = summary["performance"]["timings"]
out["runner_timings_total_s"] = {k: v["total_s"] for k, v in tim.items()}
out["online_wall_s"] = summary["online_wall_s"]
ag = summary["agent_stats"]["timing"]
out["agent_timing"] = ag
other = summary["online_wall_s"] - ag["model_s"] - ag["perception_wait_s"] - ag["command_filter_s"] - tim["simulator_step"]["total_s"]
out["other_s"] = other
out["model_requests"] = [(m["ordinal"], round(m["latency_s"], 2), m["ok"], m["error_type"]) for m in summary["agent_stats"]["model_requests"]]
out["model_total_s"] = sum(m["latency_s"] for m in summary["agent_stats"]["model_requests"])

# events: source bindings and waits (segment_started -> source_binding at the same step)
t0 = events[0]["at_s"]
sb = [e for e in events if e["event"] == "source_binding"]
starts = {e["step"]: e["at_s"] for e in events if e["event"] == "segment_started"}
out["source_bindings"] = [{"step": e["step"], "source_frame": e["source_frame_id"], "waited": e["waited"],
                           "wait_from_segment_start_s": None if e["step"] not in starts else round(e["at_s"] - starts[e["step"]], 3)} for e in sb]
reasons = Counter(e["reason"] for e in events if e["event"] == "candidate_unavailable")
out["candidate_unavailable_reasons"] = dict(reasons)
out["event_counts"] = dict(Counter(e["event"] for e in events))
handoffs = [(e["step"], e["reason"], e["blocker_fingerprints"]) for e in events if e["event"] == "recovery_handoff"]
reobs = [(e["step"], e["reason"], e["blocker_fingerprints"]) for e in events if e["event"] == "local_reobserve"]
out["recovery_handoffs"] = handoffs
out["local_reobserves"] = reobs
term = [e for e in events if e["event"] == "terminal"][0]
out["terminal"] = {"kind": term["kind"], "reason": term["reason"], "step": term["step"], "wall_s": term["wall_s"],
                   "feedback_reason": term["evidence"]["reason"], "scene_age_s": term["evidence"]["evidence"]["scene_age_s"],
                   "fingerprints": term["evidence"]["blocker_fingerprints"]}
# fingerprint 42435e appears first in a local_reobserve (step 49) then in handoffs at 59 and 61
fp = term["evidence"]["blocker_fingerprints"][0]
out["fingerprint_history"] = [(e["step"], e["event"], e["reason"]) for e in events
                              if fp in (e.get("blocker_fingerprints") or [])]
# Model answers: targets / segments / grounding per plan
plans = [e for e in events if e["event"] == "semantic_plan"]
out["plans"] = [{"step": e["step"], "status": e["answer"]["status"], "n_segments": len(e["answer"]["segments"]),
                 "n_targets": len(e["answer"]["targets"]),
                 "segments": [{"id": s["id"], "object": s["object"], "anchor": s["anchor"], "mode": s["contact_mode"],
                               "grounded": s["grounding"] is not None, "chk": s["checkpoint"],
                               "skill": s["candidates"][0]["skill"], "n_cand": len(s["candidates"]),
                               "xyz": s["candidates"][0]["xyz_m"]} for s in e["answer"]["segments"]]} for e in plans]
# Which segments had anchor but no grounding (binding wait without data dependency)
out["anchor_without_grounding_segments"] = [(p["step"], s["id"], s["skill"]) for p in out["plans"] for s in p["segments"]
                                           if s["anchor"] and not s["grounded"] and s["mode"] == "free"]
# perception snapshots
lat = [(s["frame_id"], round(s["generated_at_s"] - s["captured_at_s"], 3), s["evidence"]["inference_cache"]["depth_hit"],
        s["evidence"]["timings_s"]) for s in snaps]
out["snapshots"] = lat
w = summary["agent_stats"]["perception"]
out["perception_stats"] = w
sub = {"segmentation_s": sum(s["evidence"]["timings_s"]["segmentation_s"] for s in snaps),
       "depth_s": sum(s["evidence"]["timings_s"]["depth_s"] for s in snaps),
       "geometry_s": sum(s["evidence"]["timings_s"]["geometry_s"] for s in snaps)}
sub["unattributed_worker_s"] = w["worker_s"] - sum(sub.values())
out["perception_subtimings_s"] = sub
fresh = [x for x in lat if not x[2]]
out["fresh_snapshot_latency_s"] = {"n": len(fresh), "median": float(np.median([x[1] for x in fresh])),
                                   "min": min(x[1] for x in fresh), "max": max(x[1] for x in fresh)}
out["identity_counts_final"] = snaps[-1]["evidence"]["identity_counts"]
out["self_filter_last"] = {k: snaps[-1]["evidence"]["self_filter"].get(k) for k in ("removed", "robot_query_points", "status")}
# evaluator
c = evaluator["collision"]["counts"]
out["evaluator"] = {"forbidden_contact_points": c["forbidden_contact_points"], "detected": evaluator["collision"]["detected"],
                    "points_robot_object": c["points_robot_object"], "points_finger_object": c["points_finger_object"],
                    "checks": c["checks"]}
out["grasp_attempts"] = summary["agent_stats"]["grasp_attempts"]
out["gripper_close_actions"] = int(sum(1 for r in actions if r["action"][6] > 0))
out["status"] = summary["status"]
out["raw_success_at_terminal"] = summary["raw_success_at_terminal"]
out["strict_success"] = summary["strict_success"]
# request payload input item counts (bounded context check)
import glob, os
reqs = sorted(glob.glob(TR + "/requests/*.request.json"))
ctx = []
for p in reqs:
    d = json.load(open(p))
    payload = d["payload"]
    inp = payload["input"]
    hist = [i for i in inp if i.get("role") == "assistant"]
    rp = p.replace(".request.json", ".response.json")
    usage = json.load(open(rp)).get("usage") if os.path.exists(rp) else None
    if usage is None:
        try:
            usage = json.load(open(rp))["response"]["usage"]
        except Exception:
            usage = None
    ctx.append({"file": os.path.basename(p), "input_items": len(inp), "assistant_history_items": len(hist),
                "instructions_chars": len(payload.get("instructions", "")), "usage": usage,
                "request_bytes": os.path.getsize(p)})
out["requests"] = ctx
json.dump(out, sys.stdout, indent=1, default=str)

# per-variant breakdown (accepted command length vs realised translation), scale 0.1 m/unit
byv = {}
for r in frag:
    me = r["decision"]["motion_evidence"]
    v = me["variant"]
    byv.setdefault(v, {"n": 0, "accepted_mm": [], "realised_mm": [], "steps": []})
    byv[v]["n"] += 1
    byv[v]["accepted_mm"].append(float(np.linalg.norm(np.asarray(me["accepted_action"][:3]) * 0.1) * 1000))
    byv[v]["realised_mm"].append(float(r["progress"]["translation_m"] * 1000))
    byv[v]["steps"].append(r["step"])
for v, d in byv.items():
    d["accepted_mm_median"] = float(np.median(d["accepted_mm"])); d["realised_mm_median"] = float(np.median(d["realised_mm"]))
    d["realised_mm_sum"] = float(sum(d["realised_mm"])); d.pop("accepted_mm"); d.pop("realised_mm")
    d["steps"] = [d["steps"][0], d["steps"][-1]]
json.dump({"per_variant": byv}, sys.stdout, indent=1)
