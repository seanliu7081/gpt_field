import json
P = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_runs.json"
D = json.load(open(P))
ORDER = ["t04_can_obstacle_001", "t04_can_obstacle_006", "t04_can_obstacle_008", "t04_can_obstacle_002", "t04_can_obstacle_009",
         "t04_can_obstacle_003", "t04_can_obstacle_005", "t04_can_obstacle_007", "t04_can_obstacle_004",
         "t08_bottle_obstacle_001", "t08_bottle_obstacle_004", "t08_bottle_obstacle_005", "t08_bottle_obstacle_002", "t08_bottle_obstacle_003",
         "t07_original_001"]
print("=== CONTACTS (terminal_evaluator_status; episodes from trace per-action counters)")
for n in ORDER:
    r = D[n]; te = r["terminal_eval"]
    pc = {k: v for k, v in te["points_by_class"].items() if k in ("robot_scene", "robot_nonfinger_manipulated_object", "robot_object", "manipulated_object_scene")}
    print("%-24s forbidden=%6d last_row=%6d pairs_total=%6d | by class %s | runs(strict)=%d actions_with=%d merged_gap5=%d first_step=%s" % (
        n, te["forbidden_contact_points"], r["forbidden_points_last_action_row"], r["forbidden_pairs_points_total"],
        json.dumps(pc).replace('"', ''), len(r["forbidden_contact_runs"]), r["forbidden_contact_actions"], len(r["forbidden_contact_runs_merged_gap5"]), r["forbidden_first_step"]))
    for k, v in sorted(r["forbidden_points_by_class_and_owner_pair"].items(), key=lambda kv: -kv[1]):
        print("        %-90s %6d" % (k, v))
    print("        merged episodes [start,end,samples]:", r["forbidden_contact_runs_merged_gap5"][:14])
print()
print("=== ACTIONS BY PROFILE / SEGMENTS")
for n in ORDER:
    r = D[n]
    print("%-24s actions %4d = seg %4d + unattributed %3d | by profile %s | segs %s | by primitive %s | unpaired %s pending %s" % (
        n, r["actions_trace"], r["segment_actions_sum"], r["actions_unattributed"], json.dumps(r["actions_by_profile"]).replace('"', ''),
        json.dumps(r["segments_by_profile"]).replace('"', ''), json.dumps(r["actions_by_primitive"]).replace('"', ''),
        r["segments_unpaired_activations"], r["pending_activation_at_end"]))
print()
print("=== INTERRUPTED FRAGMENTS")
for n in ORDER:
    r = D[n]
    print("%-24s total %2d of %2d segs | %s | handoffs %s" % (n, r["interrupted_total"], len(r["segments"]),
          "; ".join("%s/%s/%s x%d" % (x["category"], x["reason"], x["detail"], x["count"]) for x in r["interrupted_fragments"]), r["handoffs"]))
print()
print("=== TRANSIT OBSTACLE BOXES / REFUSALS")
for n in ORDER:
    r = D[n]; t = r["transit"]
    print("%-24s transits %2d (routing rec %2d) boxes min/med/max %s/%s/%s hist %s zero-box %d | straight T/F %d/%d planner_calls %d planning_s %.3f grid %s clr %s max_steps %s | maps supplied %d boxes %s clr %s" % (
        n, t["segments"], t["with_routing_record"], t["obstacle_boxes_min"], t["obstacle_boxes_median"], t["obstacle_boxes_max"], t["obstacle_boxes_hist"],
        t["transits_with_zero_boxes"], t["straight_path_valid_true"], t["straight_path_valid_false"], t["planner_calls_sum"], t["planning_s_sum"],
        t["grid_spacings"], t["clearances"], t["max_steps_values"], r["obstacle_maps_supplied"], r["obstacle_map_box_counts_supplied"], r["obstacle_map_clearances_supplied"]))
    for x in t["route_refusals"]:
        print("        refusal:", x)
print()
print("=== MEASURE")
for n in ORDER:
    r = D[n]; m = r["measure"]
    print("%-24s measure calls %d tool_results %d requested %d results %d kinds %s status %s tool_elapsed %.2f vision_tool_s %.2f stats %s" % (
        n, m["measure_calls"], m["tool_results"], m["measurements_requested"], m["measurement_results"], m["by_kind"], m["by_status"],
        m["tool_elapsed_s_sum"], r["vision_tool_s_agent_stats"], m["vision_tools_stats"]))
print()
print("=== TIME BUDGET")
print("%-24s %8s %8s %6s %7s %7s %7s %7s | per action: %7s %7s %7s %7s" % ("run", "online", "model", "share", "vision", "sim", "guard", "resid", "sim", "guard", "other", "nonmodel"))
for n in ORDER:
    r = D[n]; t = r["time_budget"]; pa = t["per_action"]
    print("%-24s %8.2f %8.2f %6.3f %7.2f %7.2f %7.2f %7.2f | %7.4f %7.4f %7.4f %7.4f | sim med %.4f guard med %.4f rec %.2f fb %.2f dec_all %.2f" % (
        n, t["online_s"], t["model_s"], t["model_share"], t["vision_tool_s"], t["simulator_step_s"], t["robot_guard_s"], t["residual_other_s"],
        pa["simulator_step_s"], pa["robot_guard_s"], pa["other_s"], pa["non_model_s"], t["sim_step_median_s"], t["guard_median_s"] or 0, t["recording_submit_s"], t["feedback_s"], t["decision_s_all"]))
print()
print("=== SERVICE SPEED")
print("%-24s %5s %7s %7s %7s | %8s %8s %8s %8s | %7s %7s %7s" % ("run", "calls", "lat_mean", "reas/call", "out/call", "out_tps_gen", "vis_tps_win", "reas_tps_pre", "vis_tps_call", "hdr_s", "pre_s", "viswin_s"))
for n in ORDER:
    r = D[n]; s = r["stream"]
    print("%-24s %5d %7.2f %7.1f %7.1f | %8.2f %8.2f %8.2f %8.3f | %7.2f %7.2f %7.2f | in/call %.0f" % (
        n, r["calls_total"], r["latency_mean_s"], r["reasoning_tokens_per_call_mean"], r["output_tokens_per_call_mean"],
        s["output_tokens_per_s_generation"], s["visible_tokens_per_s_visible_window"], s["reasoning_tokens_per_s_pre_visible"], s["visible_tokens_per_s_whole_call"],
        s["sum_headers_wait_s"], s["sum_pre_visible_s"], s["sum_visible_window_s"], r["input_tokens_per_call_mean"]))
