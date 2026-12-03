#!/usr/bin/env python3
"""What the fifteen V3 runs exercised, from trial/foundation_vision_harness_V3/events.jsonl
(the harness's own event log; PREDICTED/claimed quantities, not evaluator truth).
Read-only. Writes results/v3_arch_plan_events.json."""
import collections
import json
import os

RUNS = "/workspace/gpt_field/runs"
SCR = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003"
REV = {
    "t04_can_obstacle_001": "r1", "t04_can_obstacle_006": "r1", "t04_can_obstacle_008": "r1",
    "t08_bottle_obstacle_001": "r1", "t08_bottle_obstacle_004": "r1", "t07_original_001": "r1",
    "t04_can_obstacle_002": "r2", "t04_can_obstacle_009": "r2", "t08_bottle_obstacle_005": "r2",
    "t04_can_obstacle_003": "r3", "t04_can_obstacle_005": "r3", "t04_can_obstacle_007": "r3",
    "t08_bottle_obstacle_002": "r3", "t08_bottle_obstacle_003": "r3",
    "t04_can_obstacle_004": "r4",
}
ORDER = ["t04_can_obstacle_001", "t08_bottle_obstacle_001", "t07_original_001", "t04_can_obstacle_006",
         "t04_can_obstacle_008", "t08_bottle_obstacle_004", "t04_can_obstacle_002", "t04_can_obstacle_009",
         "t08_bottle_obstacle_005", "t04_can_obstacle_003", "t04_can_obstacle_005", "t04_can_obstacle_007",
         "t08_bottle_obstacle_002", "t08_bottle_obstacle_003", "t04_can_obstacle_004"]


def C():
    return collections.Counter()


out = {}
for name in ORDER:
    path = f"{RUNS}/foundation_vision_harness_V3_{name}/trial/foundation_vision_harness_V3/events.jsonl"
    r = {
        "revision": REV[name], "events": C(), "plan_status": C(), "request_status": C(),
        "batch_sizes": [], "cand_per_segment": C(), "checkpoints": C(), "skills_first_candidate": C(),
        "profiles": C(), "map_updates": 0, "map_null_in_execute": 0, "map_boxes_hist": C(),
        "map_clearances": [], "first_execute_map": None, "measure_kinds": C(), "measure_with_query": 0,
        "measure_depth_only": 0, "measure_views": C(), "measure_item_status": C(), "measure_item_reason": C(),
        "measure_crossview": C(), "measure_age_s": [], "measure_elapsed_s": [], "measure_report_status": C(),
        "activated": 0, "activated_alt_index": C(), "candidate_failed": 0, "candidate_failed_reason": C(),
        "segment_status": C(), "segment_reason": C(), "inner_reason": C(), "routing_status": C(),
        "routing_reason": C(), "routing_methods": C(), "straight_valid": C(), "grid_spacing": C(),
        "grid_size_max": 0, "planning_s_sum": 0.0, "planning_s_max": 0.0, "planning_s_n": 0,
        "planning_s_nonstraight": [], "transit_with_boxes": 0, "transit_intersecting": 0, "transit_total": 0,
        "contact_total": 0, "actions_by_profile": C(), "max_actions_transit": 0, "max_actions_contact": 0,
        "budget_steps_values": C(), "handoff_reason": C(), "terminal": None, "stall_segments": [],
        "route_unavailable": [], "envelope_rejected": [], "tracking_status_final": C(),
        "request_latency_s": [], "protocol_repairs": [], "shortened_for_validity_final": 0,
        "settled_vertices_max": 0, "planner_calls_max": 0, "path_len_ratio_max": 0.0,
    }
    if not os.path.isfile(path):
        r["missing"] = True
        out[name] = r
        continue
    first_execute_seen = False
    with open(path) as f:
        for line in f:
            e = json.loads(line)
            ev = e["event"]
            r["events"][ev] += 1
            if ev == "model_request":
                r["request_status"][e["status"]] += 1
                r["request_latency_s"].append(e["latency_s"])
            elif ev == "model_plan":
                a = e["answer"]
                r["plan_status"][a["status"]] += 1
                if a["status"] == "execute":
                    r["batch_sizes"].append(len(a["segments"]))
                    om = a.get("obstacle_map")
                    if not first_execute_seen:
                        first_execute_seen = True
                        r["first_execute_map"] = None if om is None else {
                            "boxes": len(om["avoid_boxes"]), "clearance_m": om["clearance_m"]}
                    if om is None:
                        r["map_null_in_execute"] += 1
                    else:
                        r["map_updates"] += 1
                        r["map_boxes_hist"][len(om["avoid_boxes"])] += 1
                        r["map_clearances"].append(om["clearance_m"])
                    for s in a["segments"]:
                        r["cand_per_segment"][len(s["candidates"])] += 1
                        r["checkpoints"][s.get("checkpoint", "none")] += 1
                        c0 = s["candidates"][0]
                        r["skills_first_candidate"][c0["skill"] if c0["skill"] != "set_gripper"
                                                    else "set_gripper:" + c0["gripper"]] += 1
                        r["profiles"][c0["profile"]] += 1
                elif a["status"] == "measure":
                    for m in a["measurements"]:
                        r["measure_kinds"][m["kind"]] += 1
                        r["measure_views"][m["view"]] += 1
                        if m.get("query") is None:
                            r["measure_depth_only"] += 1
                        else:
                            r["measure_with_query"] += 1
            elif ev == "tool_result":
                res = e["result"]
                r["measure_report_status"][res.get("status")] += 1
                if res.get("age_s") is not None:
                    r["measure_age_s"].append(res["age_s"])
                r["measure_elapsed_s"].append(res.get("elapsed_s"))
                for item in res.get("results", []):
                    r["measure_item_status"][item.get("status")] += 1
                    if item.get("status") == "unavailable":
                        r["measure_item_reason"][item.get("reason")] += 1
                    cv = item.get("crossview")
                    if isinstance(cv, dict):
                        r["measure_crossview"][cv.get("status")] += 1
            elif ev == "candidate_activated":
                r["activated"] += 1
                r["activated_alt_index"][e["candidate"]] += 1
            elif ev == "candidate_failed":
                r["candidate_failed"] += 1
                r["candidate_failed_reason"][(e.get("outcome") or {}).get("reason")] += 1
            elif ev == "segment_result":
                o = e["outcome"]
                r["segment_status"][o["status"]] += 1
                r["segment_reason"][o["reason"]] += 1
                evd = o.get("evidence", {})
                r["budget_steps_values"][str(evd.get("budget_steps"))] += 1
                for seg in evd.get("segments", []):
                    r["inner_reason"][seg.get("reason")] += 1
                    prof = (seg.get("request") or {}).get("profile")
                    skill = seg.get("skill")
                    acts = seg.get("actions", 0)
                    if skill in ("move_to_pose", "move_relative", "approach"):
                        r["actions_by_profile"][prof] += acts
                        if prof == "transit":
                            r["transit_total"] += 1
                            r["max_actions_transit"] = max(r["max_actions_transit"], acts)
                        else:
                            r["contact_total"] += 1
                            r["max_actions_contact"] = max(r["max_actions_contact"], acts)
                    rt = seg.get("routing")
                    if rt:
                        r["routing_status"][rt.get("status", "ok")] += 1
                        if rt.get("reason"):
                            r["routing_reason"][rt.get("reason")] += 1
                        for m in (rt.get("planner") or {}).get("methods", []):
                            r["routing_methods"][m] += 1
                        r["straight_valid"][str(rt.get("straight_path_valid"))] += 1
                        grid = rt.get("grid") or {}
                        r["grid_spacing"][str(grid.get("spacing_m"))] += 1
                        r["grid_size_max"] = max(r["grid_size_max"], grid.get("size", 0) or 0)
                        ps = rt.get("planning_s")
                        if ps is not None:
                            r["planning_s_sum"] += ps
                            r["planning_s_max"] = max(r["planning_s_max"], ps)
                            r["planning_s_n"] += 1
                            if rt.get("straight_path_valid") is False:
                                r["planning_s_nonstraight"].append(round(ps, 4))
                        if rt.get("obstacle_count", 0):
                            r["transit_with_boxes"] += 1
                        if rt.get("intersecting_box_count", 0):
                            r["transit_intersecting"] += 1
                        pl = rt.get("planner") or {}
                        r["settled_vertices_max"] = max(r["settled_vertices_max"], pl.get("settled_vertex_count", 0))
                        r["planner_calls_max"] = max(r["planner_calls_max"], pl.get("calls", 0))
                        path = rt.get("path_xyz_m")
                        if path and len(path) >= 2 and rt.get("path_length_m"):
                            import math
                            straight = math.dist(path[0], path[-1])
                            if straight > 1e-6:
                                r["path_len_ratio_max"] = max(r["path_len_ratio_max"], rt["path_length_m"] / straight)
                    tr = seg.get("route_tracking")
                    if tr:
                        r["tracking_status_final"][tr.get("status")] += 1
                        if tr.get("shortened_for_validity"):
                            r["shortened_for_validity_final"] += 1
                    if seg.get("reason") == "segment_stall":
                        se = seg.get("stall_evidence", {})
                        r["stall_segments"].append({"step": e["step"], "profile": prof, "skill": skill,
                                                    "actions": acts,
                                                    "improvement_m": se.get("weighted_error_improvement_m"),
                                                    "pos_err_end_m": se.get("position_error_end_m")})
                    if seg.get("reason") == "route_unavailable":
                        r["route_unavailable"].append({"step": e["step"], "routing_reason": (rt or {}).get("reason"),
                                                       "tracking": (tr or {}).get("reason") or (tr or {}).get("status"),
                                                       "actions": acts,
                                                       "grid": ((rt or {}).get("grid") or {}).get("spacing_m")})
                    if seg.get("reason") == "target_envelope_rejected":
                        r["envelope_rejected"].append({"step": e["step"], "profile": prof,
                                                       "pos_err_m": seg.get("position_error_m"),
                                                       "ori_err_rad": seg.get("orientation_error_rad")})
            elif ev == "handoff":
                r["handoff_reason"][e.get("reason")] += 1
            elif ev == "terminal":
                r["terminal"] = {"kind": e["kind"], "step": e["step"]}
    # serialisable
    for k, v in list(r.items()):
        if isinstance(v, collections.Counter):
            r[k] = {str(a): b for a, b in sorted(v.items(), key=lambda kv: str(kv[0]))}
    r["batch_n"] = len(r["batch_sizes"])
    r["batch_max"] = max(r["batch_sizes"]) if r["batch_sizes"] else 0
    r["batch_mean"] = (sum(r["batch_sizes"]) / len(r["batch_sizes"])) if r["batch_sizes"] else 0
    r["request_latency_sum_s"] = sum(r["request_latency_s"])
    r["request_latency_max_s"] = max(r["request_latency_s"]) if r["request_latency_s"] else None
    out[name] = r

with open(f"{SCR}/results/v3_arch_plan_events.json", "w") as f:
    json.dump(out, f, indent=1, sort_keys=True)

for name in ORDER:
    r = out[name]
    print(f"== {name} [{r['revision']}] terminal={r['terminal']}")
    print("  plans", r["plan_status"], "| req", r["request_status"], "| batches n/max/mean",
          r["batch_n"], r["batch_max"], round(r["batch_mean"], 2), "sizes", r["batch_sizes"])
    print("  cand/segment", r["cand_per_segment"], "| activated", r["activated"], "alt idx", r["activated_alt_index"],
          "| cand_failed", r["candidate_failed"], r["candidate_failed_reason"])
    print("  checkpoints", r["checkpoints"], "| handoffs", r["handoff_reason"])
    print("  first-cand skills", r["skills_first_candidate"])
    print("  map: updates", r["map_updates"], "null-in-execute", r["map_null_in_execute"], "boxes", r["map_boxes_hist"],
          "clearances", r["map_clearances"], "first", r["first_execute_map"])
    print("  measure: kinds", r["measure_kinds"], "query/depth-only", r["measure_with_query"], r["measure_depth_only"],
          "views", r["measure_views"], "item status", r["measure_item_status"], r["measure_item_reason"],
          "crossview", r["measure_crossview"], "age", [round(x, 1) for x in r["measure_age_s"]],
          "elapsed", [round(x, 1) for x in r["measure_elapsed_s"] if x is not None])
    print("  segments", r["segment_status"], r["segment_reason"], "inner", r["inner_reason"])
    print("  routing: status", r["routing_status"], "reason", r["routing_reason"], "methods", r["routing_methods"],
          "straight", r["straight_valid"], "grid", r["grid_spacing"], "size_max", r["grid_size_max"],
          "| transit n", r["transit_total"], "with boxes", r["transit_with_boxes"], "intersecting",
          r["transit_intersecting"])
    print("  planning_s sum/max/n", round(r["planning_s_sum"], 3), round(r["planning_s_max"], 3), r["planning_s_n"],
          "nonstraight", r["planning_s_nonstraight"], "settled_max", r["settled_vertices_max"],
          "calls_max", r["planner_calls_max"], "len_ratio_max", round(r["path_len_ratio_max"], 3))
    print("  actions by profile", r["actions_by_profile"], "max transit/contact", r["max_actions_transit"],
          r["max_actions_contact"], "budget_steps", r["budget_steps_values"])
    print("  stalls", r["stall_segments"])
    print("  route_unavailable", r["route_unavailable"])
    print("  envelope_rejected", r["envelope_rejected"])
    print("  tracking final", r["tracking_status_final"], "shortened", r["shortened_for_validity_final"])
