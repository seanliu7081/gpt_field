import json
P = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_runs.json"
D = json.load(open(P))
ORDER = ["t04_can_obstacle_001", "t04_can_obstacle_006", "t04_can_obstacle_008", "t04_can_obstacle_002", "t04_can_obstacle_009",
         "t04_can_obstacle_003", "t04_can_obstacle_005", "t04_can_obstacle_007", "t04_can_obstacle_004",
         "t08_bottle_obstacle_001", "t08_bottle_obstacle_004", "t08_bottle_obstacle_005", "t08_bottle_obstacle_002", "t08_bottle_obstacle_003",
         "t07_original_001"]
def b(x):
    return "T" if x is True else ("F" if x is False else "-")
print("%-24s %-34s %-9s %8s %8s %5s %5s %s" % ("run", "revision", "end", "online", "1stRaw", "act", "calls", "started_at(first call)"))
for n in ORDER:
    r = D[n]
    fr = r["first_raw_trace_row"]
    print("%-24s %-34s %-9s %8.2f %8s %5d %5d %s | trace_end %.3f match_steps %s" % (
        n, r["revision"], r["status"], r["online_wall_s_result"], ("%.2f@%d" % (fr["online_wall_s"], fr["step"])) if fr else "-",
        r["actions_trace"], r["calls_total"], r["first_call_started_at"], r["online_wall_s_trace_end"], r["actions_trace"] == r["actions_result"]))
print()
print("%-24s %-28s %8s %6s %6s %6s %6s %7s %7s %7s" % ("run", "calls by type", "model_s", "share", "mean", "median", "max", "in_tok", "out_tok", "reas_tok"))
for n in ORDER:
    r = D[n]
    print("%-24s %-28s %8.2f %6.3f %6.2f %6.2f %6.2f %7d %7d %7d | agent_stats model_s %.2f budget %s" % (
        n, json.dumps(r["calls_by_type"]).replace('"', '').replace(' ', ''), r["model_s_sum_events"], r["time_budget"]["model_share"],
        r["latency_mean_s"], r["latency_median_s"], r["latency_max_s"], r["input_tokens_sum"], r["output_tokens_sum"], r["reasoning_tokens_sum"],
        r["model_s_agent_stats"], [r["budget_snapshot_tokens"][k] for k in ("api_calls", "input_tokens", "output_tokens", "reasoning_tokens")]))
print()
print("%-24s %5s %5s %5s | %-5s %-5s %-5s %-5s %-5s | match" % ("run", "close", "open", "grasp", "rawT", "strT", "rawH", "strH", "comb"))
for n in ORDER:
    r = D[n]; f = r["flags_recomputed"]; s = r["flags_result_json"]
    print("%-24s %5d %5d %5s | %-5s %-5s %-5s %-5s %-5s | %s  stored: %s%s%s%s%s  hold_rows %d holdraw %s raw_iv %s" % (
        n, r["gripper_close_edges"], r["gripper_open_edges"], r["grasp_attempts_agent_stats"],
        b(f["raw_at_terminal"]), b(f["strict_at_terminal"]), b(f["raw_after_hold"]), b(f["strict_after_hold"]), b(f["combined"]),
        r["flags_match_result_json"], b(s["raw_success_at_terminal"]), b(s["strict_success_at_terminal"]), b(s["raw_success_after_same_gripper_hold"]),
        b(s["strict_success_after_same_gripper_hold"]), b(s["strict_success"]), r["hold_rows"],
        "".join(b(x) for x in r["hold_raw_sequence"]), r["raw_true_step_intervals"]))
