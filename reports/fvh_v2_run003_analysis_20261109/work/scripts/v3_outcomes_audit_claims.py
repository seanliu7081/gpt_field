"""Re-derive the remaining quantitative statements in Codex's batch reports and comparison documents."""
import json
RUNS = "/workspace/gpt_field/runs/foundation_vision_harness_V3_"
D = json.load(open("/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_runs.json"))
M = json.load(open("/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_measure.json"))
OUT = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_claims.json"
out = {}
def R(n):
    return json.load(open(RUNS + n + "/result.json"))
for n in ("t04_can_obstacle_008", "t08_bottle_obstacle_004", "t04_can_obstacle_009", "t08_bottle_obstacle_005", "t04_can_obstacle_007", "t08_bottle_obstacle_003"):
    r = R(n); t = r["performance"]["timings"]
    rec = {"online_wall_s": r["online_wall_s"], "completion_wall_s": r["completion_wall_s"], "evaluation_hold_wall_s": r["evaluation_hold_wall_s"],
           "online_plus_hold_s": r["online_wall_s"] + r["evaluation_hold_wall_s"],
           "recording_submit_s": t["recording_submit"]["total_s"], "trace_write_s": t["trace_write"]["total_s"], "status_write_s": t["status_write"]["total_s"],
           "online_minus_recording_and_logs_s": r["online_wall_s"] - t["recording_submit"]["total_s"] - t["trace_write"]["total_s"] - t["status_write"]["total_s"],
           "online_minus_recording_s": r["online_wall_s"] - t["recording_submit"]["total_s"],
           "model_share": D[n]["time_budget"]["model_share"], "model_s": D[n]["model_s_sum_events"], "route_planning_s": D[n]["transit"]["planning_s_sum"],
           "vision_tool_s": D[n]["vision_tool_s_agent_stats"], "sim_s": D[n]["time_budget"]["simulator_step_s"], "guard_s": D[n]["time_budget"]["robot_guard_s"],
           "actions": D[n]["actions_trace"], "calls": D[n]["calls_total"], "latency_mean_s": D[n]["latency_mean_s"],
           "tokens": [D[n]["input_tokens_sum"], D[n]["output_tokens_sum"], D[n]["reasoning_tokens_sum"]],
           "actions_by_profile": D[n]["actions_by_profile"], "segments_by_profile": D[n]["segments_by_profile"], "other_hold": D[n]["actions_unattributed"],
           "forbidden": D[n]["terminal_eval"]["forbidden_contact_points"], "transit_boxes_hist": D[n]["transit"]["obstacle_boxes_hist"],
           "transit_segments": D[n]["transit"]["segments"], "planner_calls": D[n]["transit"]["planner_calls_sum"]}
    out[n] = rec
    print(n, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}))
# pairwise deltas quoted in COMPARISON_ANALYSIS
for a, b, lab in (("t04_can_obstacle_008", "t04_can_obstacle_009", "T04 r1->r2"), ("t08_bottle_obstacle_004", "t08_bottle_obstacle_005", "T08 r1->r2")):
    A, B = out[a], out[b]
    d_on = B["online_wall_s"] - A["online_wall_s"]; d_m = B["model_s"] - A["model_s"]
    rec = {"d_online_s": d_on, "d_online_pct": 100 * d_on / A["online_wall_s"], "d_model_s": d_m, "model_share_of_extra": d_m / d_on,
           "d_sim_s": B["sim_s"] - A["sim_s"], "d_guard_s": B["guard_s"] - A["guard_s"], "d_vision_s": B["vision_tool_s"] - A["vision_tool_s"],
           "d_route_s": B["route_planning_s"] - A["route_planning_s"], "d_actions": B["actions"] - A["actions"],
           "sim_s_per_action": [A["sim_s"] / A["actions"], B["sim_s"] / B["actions"]]}
    out[lab] = rec
    print(lab, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}))
# DA3 plate Y estimates 008 vs 009
def plate_points(n):
    return {p["plate"]: p for p in M["runs"][n]["points"] if "plate" in p}
p8, p9 = plate_points("t04_can_obstacle_008"), plate_points("t04_can_obstacle_009")
for pl in ("plate_1", "plate_2"):
    a, b = p8[pl]["point_world_m"], p9[pl]["point_world_m"]
    rec = {"r1_008": a, "r2_009": b, "dy_mm": 1000 * (b[1] - a[1]), "dx_mm": 1000 * (b[0] - a[0]), "r1_err_vs_true_centre_mm": p8[pl]["err_xy_mm"], "r2_err_vs_true_centre_mm": p9[pl]["err_xy_mm"]}
    out["da3_" + pl] = rec
    print("DA3", pl, json.dumps({k: ([round(x, 4) for x in v] if isinstance(v, list) else round(v, 3)) for k, v in rec.items()}))
json.dump(out, open(OUT, "w"), indent=1)
