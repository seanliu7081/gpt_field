"""Collect the per-run empirical record of the H2 lineage on T04 can-obstacle vs H1 (and V3) from saved artifacts only.
Run with: python3 -I <this file>
"""
import json, os, sys
R = "/workspace/gpt_field/runs/"
def load(p):
    try:
        return json.load(open(p))
    except Exception as e:
        return {"__error__": str(e)}
rows = []
# foundation_harness v1 run 001
a = load(R + "foundation_harness_t04_can_obstacle_001/analysis.json"); s = load(R + "foundation_harness_t04_can_obstacle_001/user_stop_request.json")
cfg = load(R + "foundation_harness_t04_can_obstacle_001/configuration.json")
rows.append({"run": "foundation_harness_t04_can_obstacle_001", "harness": "H2 foundation_harness v1", "revision": cfg.get("revision"),
             "ended_utc": s.get("at_utc"), "duration_s": a["timing"]["control_elapsed_s"], "calls": a["model_requests"],
             "actions": a["executed_actions"], "grasps": a["grasp_attempts"], "outcome": a["status"],
             "cause": "geometry veto (link0 start collision; placement gate) -> user stop", "source": "analysis.json"})
# foundation_harness keypose-2 run 002
a = load(R + "foundation_harness_t04_can_obstacle_002/analysis.json")
cfg = load(R + "foundation_harness_t04_can_obstacle_002/configuration.json")
rows.append({"run": "foundation_harness_t04_can_obstacle_002", "harness": "H2 foundation_harness keypose-2", "revision": cfg.get("revision"),
             "ended_utc": a["stop"]["requested_at_utc"], "duration_s": a["timing"]["control_s"], "calls": a["outcome"]["model_requests"],
             "actions": a["outcome"]["steps"], "grasps": a["outcome"]["actual_close_actions"], "outcome": a["status"],
             "cause": "geometry veto (self-surface/start-collision deadlock) + perception on every step -> user stop", "source": "analysis.json"})
# V1 001
a = load(R + "foundation_vision_harness_V1_t04_can_obstacle_001/analysis.json"); res = load(R + "foundation_vision_harness_V1_t04_can_obstacle_001/result.json")
cfg = load(R + "foundation_vision_harness_V1_t04_can_obstacle_001/configuration.json")
rows.append({"run": "foundation_vision_harness_V1_t04_can_obstacle_001", "harness": "H2 foundation_vision_harness_V1", "revision": cfg.get("revision"),
             "ended_utc": None, "duration_s": a["online_wall_s"], "calls": a["model_requests"], "actions": a["completed_actions"],
             "grasps": a["grasp_attempts"], "outcome": a["status"], "cause": "geometry veto (planning_evaluation_budget after 40 configs; robot-owned points)", "source": "analysis.json"})
# V2 001..003
for n, cause, src in (("001", "protocol validator (released checkpoint requires object) -> episode error", "analysis.json"),
                      ("002", "geometry veto + grounding crossview conflicts + recovery loop -> user stop", "analysis.json"),
                      ("003", "data-lifecycle bug (scene_expired fingerprint reused as geometric blocker) -> autonomous blocked", "analysis.json")):
    a = load(R + f"foundation_vision_harness_V2_t04_can_obstacle_{n}/analysis.json"); l = load(R + f"foundation_vision_harness_V2_t04_can_obstacle_{n}.launch.json")
    cfg = load(R + f"foundation_vision_harness_V2_t04_can_obstacle_{n}/configuration.json")
    rows.append({"run": f"foundation_vision_harness_V2_t04_can_obstacle_{n}", "harness": "H2 foundation_vision_harness_V2", "revision": cfg.get("revision"),
                 "started_utc": l.get("started_at_utc"), "duration_s": a.get("online_wall_s"),
                 "calls": a.get("subscription_requests", (a.get("model") or {}).get("requests")), "actions": a.get("actions", a.get("steps")),
                 "grasps": a.get("grasp_attempts"), "outcome": a.get("status"), "cause": cause, "source": src})
# H1 T04 transit100
rs = load(R + "agent_speedup_v2_uc71_can_obstacle_transit100_t04_20261103_001/result_summary.json"); st = load(R + "agent_speedup_v2_uc71_can_obstacle_transit100_t04_20261103_001/run_state.json")
rows.append({"run": "agent_speedup_v2_uc71_can_obstacle_transit100_t04_20261103_001", "harness": "H1 obstacle harness (uc7.1 transit100)", "revision": None,
             "started_utc": st.get("started_at_utc"), "duration_s": rs["timing"]["total_wrapper_wall_s"], "control_plus_plan_s": rs["timing"]["control_without_video_s"] + rs["timing"]["initial_plan_model_s"],
             "calls": rs["model_calls"]["total"], "actions": rs["steps"], "grasps": "2 mugs carried (both placed)", "outcome": rs["status"] + " (raw true; strict at terminal false, hold-only)",
             "cause": "completed; palm-on-mug contacts recorded", "source": "result_summary.json"})
# V3 (after run 003)
for r, tk in (("foundation_vision_harness_V3_t04_can_obstacle_001", "T04 can"), ("foundation_vision_harness_V3_t08_bottle_obstacle_001", "T08 bottle")):
    a = load(R + r + "/analysis.json"); l = load(R + r + ".launch.json"); cfg = load(R + r + "/configuration.json")
    rows.append({"run": r, "harness": "foundation_vision_harness_V3 (post run 003)", "revision": a.get("revision"), "started_utc": l.get("started_at_utc"),
                 "duration_s": a.get("online_wall_s"), "calls": a.get("model_calls"), "actions": a.get("actions") if isinstance(a.get("actions"), int) else (a.get("actions") or {}).get("total"),
                 "grasps": a.get("grasp_attempts_counter", a.get("grasp_attempts")), "outcome": a.get("status"),
                 "first_raw_success": a.get("first_raw_success"), "strict": a.get("strict_success"), "forbidden": a.get("forbidden_contact_points"),
                 "cause": "autonomous finish; raw success; strict terminal failed on at_rest only (passed after 10-step hold)", "source": "analysis.json",
                 "transit_cap": cfg.get("transit_command_cap_m")})
json.dump(rows, sys.stdout, indent=1, default=str)
