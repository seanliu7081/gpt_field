"""H1 (T04 reference, oracle-stopped at first raw success) versus V3 r1 T04 runs on a common 'time to first raw success' clock."""
import json
RUNS = "/workspace/gpt_field/runs/foundation_vision_harness_V3_"
D = json.load(open("/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_runs.json"))
H = json.load(open("/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_h1.json"))
OUT = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_h1_compare.json"
out = {"v3": {}}
names = [n for n in D if n.startswith("t04")]
for n in names:
    r = D[n]
    fr = r["first_raw_trace_row"]
    rec = {"revision": r["revision"], "online_s": r["online_wall_s_result"], "actions": r["actions_trace"], "calls": r["calls_total"],
           "raw_at_terminal": r["flags_recomputed"]["raw_at_terminal"], "combined": r["flags_recomputed"]["combined"], "first_raw": fr}
    if fr:
        t1, s1 = fr["online_wall_s"], fr["step"]
        sim = guard = rec_s = 0.0; grip_at = None; gap_at = None; api_before = 0.0; n_api = 0
        with open(RUNS + n + "/trial/trace.jsonl") as f:
            for line in f:
                row = json.loads(line)
                if row["event"] != "action" or row["step"] > s1:
                    continue
                sim += row["simulator_step_wall_s"]; guard += (row.get("control_timing") or {}).get("robot_guard_wall_s", 0.0)
                rec_s += row["recording_submit_wall_s"]
                for c in row["decision"].get("api_calls") or []:
                    api_before += c["latency_s"]; n_api += 1
                if row["step"] == s1:
                    grip_at = row["action"][6]; st = row["after_state"]; gap_at = 1000 * (st[6] - st[7])
        calls_before = [c for c in r["calls"] if c["online_s_done"] <= t1]
        vis_before = 0.0
        for line in open(RUNS + n + "/trial/foundation_vision_harness_V3/events.jsonl"):
            e = json.loads(line)
            if e["event"] == "tool_result" and e["online_s"] <= t1:
                vis_before += e["result"].get("elapsed_s") or 0.0
        rec.update({"t_first_raw_s": t1, "actions_to_first_raw": s1, "calls_done_before_first_raw": len(calls_before),
                    "model_s_before_first_raw": sum(c["latency_s"] for c in calls_before), "model_s_before_first_raw_from_action_rows": api_before,
                    "api_calls_in_action_rows_before": n_api, "sim_s_before": sim, "guard_s_before": guard, "vision_s_before": vis_before,
                    "recording_submit_s_before": rec_s,
                    "other_s_before": t1 - sum(c["latency_s"] for c in calls_before) - sim - guard - vis_before,
                    "gripper_cmd_at_first_raw": grip_at, "finger_gap_mm_at_first_raw": gap_at,
                    "seconds_first_raw_to_finish": r["online_wall_s_result"] - t1, "actions_first_raw_to_finish": r["actions_trace"] - s1,
                    "calls_after_first_raw": r["calls_total"] - len(calls_before)})
    out["v3"][n] = rec
s = H["summary_stored"]; tc = s["timing_components"]
plan = H["review_requests_summary"]
h = {"actions_to_first_raw": H["first_raw_success_action_ordinal"], "execution_calls": H["execution_calls_from_trace"], "plan_calls": plan["n"],
     "calls_total": H["execution_calls_from_trace"] + plan["n"],
     "control_elapsed_with_video_s": s["control_elapsed_s"], "video_render_s": tc["video_render_s"],
     "control_without_video_s": H["recomputed_control_without_video_s"], "plan_call_stream_elapsed_s": plan["elapsed_sum_s"],
     "model_s_execution_trace": H["execution_call_latency_sum_s"], "decision_s_trace": H["decision_latency_sum_s"],
     "simulator_step_s_stored": tc["simulator_step_s"], "run_state_s_stored": tc["run_state_s"], "observe_transition_s_stored": tc["observe_transition_s"],
     "sim_s_per_action": tc["simulator_step_s"] / H["actions"],
     "gripper_closed_at_stop": H["gripper_closed_at_end"], "forbidden_points": H["forbidden_points_final"], "contact_episodes": len(H["forbidden_contact_runs_merged_gap5"]),
     "tokens": H["summary_budget"]}
h["common_clock_reset_to_first_raw_s"] = h["control_without_video_s"] + h["plan_call_stream_elapsed_s"]
h["common_clock_minus_run_state_logging_s"] = h["common_clock_reset_to_first_raw_s"] - h["run_state_s_stored"]
h["model_s_total_incl_plan"] = h["model_s_execution_trace"] + h["plan_call_stream_elapsed_s"]
h["non_model_s"] = h["control_without_video_s"] - h["model_s_execution_trace"]
h["non_model_s_per_action"] = h["non_model_s"] / H["actions"]
out["h1"] = h
json.dump(out, open(OUT, "w"), indent=1)
print("H1:", json.dumps(h, indent=None)[:1500])
print()
print("%-22s %-5s %8s %8s %6s %6s %8s %7s %7s %7s %7s | %6s %7s %6s | %s" % ("run", "rev", "online", "t1stRaw", "act@1", "calls", "model@1", "sim@1", "guard", "vision", "other", "grip", "gap_mm", "tail_s", "raw/comb"))
for n in names:
    r = out["v3"][n]
    if r.get("t_first_raw_s") is None:
        print("%-22s %-5s %8.2f %8s %6s %6s (never raw success)                                             raw=%s comb=%s" % (n, r["revision"].split("_")[2], r["online_s"], "-", "-", r["calls"], r["raw_at_terminal"], r["combined"]))
        continue
    print("%-22s %-5s %8.2f %8.2f %6d %6d %8.2f %7.2f %7.2f %7.2f %7.2f | %6.0f %7.1f %6.1f | %s/%s  (api rows %d, %.2f)" % (
        n, r["revision"].split("_")[2], r["online_s"], r["t_first_raw_s"], r["actions_to_first_raw"], r["calls_done_before_first_raw"], r["model_s_before_first_raw"],
        r["sim_s_before"], r["guard_s_before"], r["vision_s_before"], r["other_s_before"], r["gripper_cmd_at_first_raw"], r["finger_gap_mm_at_first_raw"],
        r["seconds_first_raw_to_finish"], r["raw_at_terminal"], r["combined"], r["api_calls_in_action_rows_before"], r["model_s_before_first_raw_from_action_rows"]))
hh = out["h1"]
print("H1 common clock: control w/o video %.2f + plan call %.2f = %.2f s (minus its 13.0 s run_state logging: %.2f); actions %d; calls %d; model s %.2f; sim %.2f; non-model/action %.4f" % (
    hh["control_without_video_s"], hh["plan_call_stream_elapsed_s"], hh["common_clock_reset_to_first_raw_s"], hh["common_clock_minus_run_state_logging_s"],
    hh["actions_to_first_raw"], hh["calls_total"], hh["model_s_total_incl_plan"], hh["simulator_step_s_stored"], hh["non_model_s_per_action"]))
for n in ("t04_can_obstacle_001", "t04_can_obstacle_008"):
    r = out["v3"][n]
    d = r["t_first_raw_s"] - hh["common_clock_reset_to_first_raw_s"]
    print("  %s first raw %.2f vs H1 %.2f: %+.2f s (%+.1f%%); vs H1 minus run_state logging %.2f: %+.2f s (%+.1f%%)" % (
        n, r["t_first_raw_s"], hh["common_clock_reset_to_first_raw_s"], d, 100 * d / hh["common_clock_reset_to_first_raw_s"],
        hh["common_clock_minus_run_state_logging_s"], r["t_first_raw_s"] - hh["common_clock_minus_run_state_logging_s"],
        100 * (r["t_first_raw_s"] - hh["common_clock_minus_run_state_logging_s"]) / hh["common_clock_minus_run_state_logging_s"]))
