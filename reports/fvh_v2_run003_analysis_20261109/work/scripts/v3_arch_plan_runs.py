#!/usr/bin/env python3
"""Per-run inventory for the fifteen V3 runs: revision, argv, scoring flags,
call counts, timing accounting, guard/vision statistics, contact counts.
Read-only. Writes results/v3_arch_plan_runs.json."""
import json
import os

RUNS = "/workspace/gpt_field/runs"
SCR = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003"
ALL = [
    "t04_can_obstacle_001", "t08_bottle_obstacle_001", "t07_original_001",
    "t04_can_obstacle_002", "t04_can_obstacle_003", "t04_can_obstacle_004",
    "t04_can_obstacle_005", "t04_can_obstacle_006", "t08_bottle_obstacle_002",
    "t04_can_obstacle_007", "t08_bottle_obstacle_003", "t04_can_obstacle_008",
    "t08_bottle_obstacle_004", "t04_can_obstacle_009", "t08_bottle_obstacle_005",
]


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:  # noqa
        return {"__error__": f"{type(e).__name__}: {e}"}


def g(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


out = {}
for name in ALL:
    root = f"{RUNS}/foundation_vision_harness_V3_{name}"
    cfg = load(f"{root}/configuration.json")
    auth = load(f"{root}/authorization.json")
    res = load(f"{root}/result.json")
    summ = load(f"{root}/trial/summary.json")
    src = res if "__error__" not in res else summ
    tes = load(f"{root}/trial/terminal_evaluator_status.json")
    tt = load(f"{root}/trial/truth_terminal.json")
    th = load(f"{root}/trial/truth_after_same_gripper_hold.json")
    audit = load(f"{root}/terminal_source_audit.json")
    argv = auth.get("argv", [])
    flags = [a for a in argv if isinstance(a, str) and a.startswith("--")]
    # flag -> value map
    fmap = {}
    for i, a in enumerate(argv):
        if isinstance(a, str) and a.startswith("--"):
            nxt = argv[i + 1] if i + 1 < len(argv) and not str(argv[i + 1]).startswith("--") else True
            fmap[a] = nxt
    counts = g(tes, "collision", "counts", default={}) or {}
    timings = g(src, "performance", "timings", default={}) or {}
    row = {
        "result_json_present": "__error__" not in res,
        "revision_cfg": cfg.get("revision"),
        "revision_stats": g(src, "agent_stats", "revision"),
        "task": cfg.get("task"),
        "task_prompt": cfg.get("task_prompt"),
        "model": cfg.get("model"),
        "reasoning_effort": cfg.get("reasoning_effort"),
        "billing_cfg": cfg.get("billing"),
        "transit_command_cap_m": cfg.get("transit_command_cap_m"),
        "osc_translation_scale_m": cfg.get("osc_translation_scale_m"),
        "transit_grid_spacing_m": cfg.get("transit_grid_spacing_m", "ABSENT"),
        "transit_segment_step_cap": cfg.get("transit_segment_step_cap", "ABSENT"),
        "vision_mode": g(cfg, "vision", "mode"),
        "vision_max_age_s": g(cfg, "vision", "max_age_s"),
        "sim_seed": g(cfg, "simulator", "seed"),
        "sim_settle_steps": g(cfg, "simulator", "settle_steps"),
        "sim_collision_check_mode": g(cfg, "simulator", "collision_check_mode"),
        "sim_stop_on_success": g(cfg, "simulator", "stop_on_success"),
        "sim_bddl_override": os.path.basename(str(g(cfg, "simulator", "task_bddl_override"))),
        "sim_init_override": os.path.basename(str(g(cfg, "simulator", "initial_state_override"))),
        "sub_endpoint": g(cfg, "subscription", "endpoint"),
        "sub_timeout_s": g(cfg, "subscription", "timeout_s"),
        "sub_max_output_tokens": g(cfg, "subscription", "max_output_tokens"),
        "sub_max_api_calls": g(cfg, "subscription", "max_api_calls"),
        "argv_flags": flags,
        "argv_map": fmap,
        "status": src.get("status"),
        "error": src.get("error"),
        "steps": src.get("steps"),
        "online_wall_s": src.get("online_wall_s"),
        "evaluation_hold_wall_s": src.get("evaluation_hold_wall_s"),
        "terminal_claim_kind": g(src, "terminal_claim", "kind"),
        "terminal_claim_step": g(src, "terminal_claim", "step"),
        "first_raw_success": src.get("first_raw_success"),
        "raw_success_at_terminal": src.get("raw_success_at_terminal"),
        "strict_success_at_terminal": src.get("strict_success_at_terminal"),
        "raw_success_after_same_gripper_hold": src.get("raw_success_after_same_gripper_hold"),
        "strict_success_after_same_gripper_hold": src.get("strict_success_after_same_gripper_hold"),
        "strict_success": src.get("strict_success"),
        "same_gripper_hold_steps": src.get("same_gripper_hold_steps"),
        "completion_wall_s": src.get("completion_wall_s"),
        "source_unchanged": src.get("source_unchanged"),
        "audit_unchanged": audit.get("unchanged"),
        "model_decisions": g(src, "agent_stats", "model_decisions"),
        "grasp_attempts": g(src, "agent_stats", "grasp_attempts"),
        "completed_segments": g(src, "agent_stats", "completed_segments"),
        "model_s": g(src, "agent_stats", "timing", "model_s"),
        "vision_tool_s": g(src, "agent_stats", "timing", "vision_tool_s"),
        "robot_guard_s": g(src, "agent_stats", "timing", "robot_guard_s"),
        "policy_wall_s": g(src, "agent_stats", "timing", "wall_s"),
        "guard_calls": g(src, "agent_stats", "robot_guard", "calls"),
        "guard_rejected": g(src, "agent_stats", "robot_guard", "rejected"),
        "guard_shape_checks": g(src, "agent_stats", "robot_guard", "shape_checks"),
        "guard_cache_hits": g(src, "agent_stats", "robot_guard", "cache_hits"),
        "guard_pred_err_rad_max": g(src, "agent_stats", "robot_guard", "prediction_error_rad_max"),
        "vision_calls": g(src, "agent_stats", "vision_tools", "calls"),
        "vision_requests": g(src, "agent_stats", "vision_tools", "requests"),
        "vision_segment_backend_calls": g(src, "agent_stats", "vision_tools", "segment_backend_calls"),
        "vision_depth_backend_calls": g(src, "agent_stats", "vision_tools", "depth_backend_calls"),
        "vision_unavailable_results": g(src, "agent_stats", "vision_tools", "unavailable_results"),
        "vision_expired_results": g(src, "agent_stats", "vision_tools", "expired_results"),
        "vision_backend_errors": g(src, "agent_stats", "vision_tools", "backend_errors"),
        "vision_elapsed_s": g(src, "agent_stats", "vision_tools", "elapsed_s"),
        "vision_initialized_backends": g(src, "agent_stats", "vision_tools", "initialized_backends"),
        "api_calls": g(src, "client_stats", "budget_snapshot", "api_calls"),
        "api_key_calls": g(src, "client_stats", "budget_snapshot", "api_key_calls"),
        "subscription_inference_calls": g(src, "client_stats", "budget_snapshot", "subscription_inference_calls"),
        "unknown_usage_calls": g(src, "client_stats", "budget_snapshot", "unknown_usage_calls"),
        "billing": g(src, "client_stats", "budget_snapshot", "billing"),
        "input_tokens": g(src, "client_stats", "budget_snapshot", "input_tokens"),
        "output_tokens": g(src, "client_stats", "budget_snapshot", "output_tokens"),
        "reasoning_tokens": g(src, "client_stats", "budget_snapshot", "reasoning_tokens"),
        "history_protocol": g(src, "client_stats", "history_stats", "protocol"),
        "history_messages": g(src, "client_stats", "history_stats", "messages"),
        "history_contract_limit": g(src, "client_stats", "history_stats", "history_contract_limit"),
        "overload_retry_policy": g(src, "client_stats", "history_stats", "overload_retry_policy"),
        "transient_retry_policy": g(src, "client_stats", "history_stats", "transient_retry_policy"),
        "accepted_harness": g(src, "client_stats", "history_stats", "accepted_by_kind", "harness"),
        "calls_harness": g(src, "client_stats", "history_stats", "calls_by_kind", "harness"),
        "decision_total_s": g(timings, "decision", "total_s"),
        "decision_count": g(timings, "decision", "count"),
        "decision_p50_s": g(timings, "decision", "p50_s"),
        "decision_p95_s": g(timings, "decision", "p95_s"),
        "failed_decision_total_s": g(timings, "failed_decision", "total_s"),
        "sim_step_total_s": g(timings, "simulator_step", "total_s"),
        "sim_step_mean_s": g(timings, "simulator_step", "mean_s"),
        "sim_step_p50_s": g(timings, "simulator_step", "p50_s"),
        "feedback_total_s": g(timings, "feedback", "total_s"),
        "feedback_p50_s": g(timings, "feedback", "p50_s"),
        "feedback_p95_s": g(timings, "feedback", "p95_s"),
        "feedback_max_s": g(timings, "feedback", "max_s"),
        "recording_total_s": g(timings, "recording_submit", "total_s"),
        "trace_write_total_s": g(timings, "trace_write", "total_s"),
        "status_write_total_s": g(timings, "status_write", "total_s"),
        "accounted_online_components_s": g(src, "performance", "accounted_online_components_s"),
        "other_online_wall_s": g(src, "performance", "other_online_wall_s"),
        "video": bool(g(src, "video")),
        "forbidden_contact_points": counts.get("forbidden_contact_points"),
        "points_robot_scene": counts.get("points_robot_scene"),
        "points_robot_object": counts.get("points_robot_object"),
        "points_robot_nonfinger_manipulated_object": counts.get("points_robot_nonfinger_manipulated_object"),
        "points_manipulated_object_scene": counts.get("points_manipulated_object_scene"),
        "contact_checks": counts.get("checks"),
        "collision_detected": g(tes, "collision", "detected"),
        "evaluator_libero_success": tes.get("libero_success"),
        "truth_terminal": {k: tt.get(k) for k in ("check_success", "raw_conjunction", "strict_conjunction",
                                                   "libero_success_status", "window_steps", "truth_version",
                                                   "available", "error")},
        "truth_hold": {k: th.get(k) for k in ("check_success", "raw_conjunction", "strict_conjunction",
                                               "libero_success_status", "window_steps", "available", "error")},
    }
    # derived: per-step non-model overhead = (decision_total - model_s - vision_tool_s)/steps
    try:
        steps = row["steps"] or 0
        if steps:
            row["derived_policy_nonmodel_per_step_s"] = (
                row["decision_total_s"] - row["model_s"] - row["vision_tool_s"]) / steps
            row["derived_nonsim_nonmodel_per_step_s"] = (
                row["online_wall_s"] - row["model_s"] - row["vision_tool_s"] - row["sim_step_total_s"]) / steps
            row["derived_all_nonmodel_per_step_s"] = (
                row["online_wall_s"] - row["model_s"] - row["vision_tool_s"]) / steps
            row["derived_guard_per_step_s"] = row["robot_guard_s"] / steps
    except Exception as e:  # noqa
        row["derived_error"] = str(e)
    # recompute the V3 strict rule from the four flags
    row["recomputed_strict_rule"] = bool(
        row["status"] == "finish" and row["raw_success_at_terminal"] and row["strict_success_at_terminal"]
        and row["raw_success_after_same_gripper_hold"] and row["strict_success_after_same_gripper_hold"])
    out[name] = row

os.makedirs(f"{SCR}/results", exist_ok=True)
with open(f"{SCR}/results/v3_arch_plan_runs.json", "w") as f:
    json.dump(out, f, indent=1, sort_keys=True)

hdr = ["run", "rev", "status", "steps", "online_s", "calls", "rawT", "strT", "rawH", "strH", "strict", "forb",
       "apikey", "vis_calls", "guard_rej", "model_s", "tool_s"]
print("\t".join(hdr))
for name, r in out.items():
    print("\t".join(str(x) for x in [
        name, (r["revision_cfg"] or "")[12:], r["status"], r["steps"],
        None if r["online_wall_s"] is None else round(r["online_wall_s"], 1), r["model_decisions"],
        r["raw_success_at_terminal"], r["strict_success_at_terminal"], r["raw_success_after_same_gripper_hold"],
        r["strict_success_after_same_gripper_hold"], r["strict_success"], r["forbidden_contact_points"],
        r["api_key_calls"], r["vision_calls"], r["guard_rejected"],
        None if r["model_s"] is None else round(r["model_s"], 1),
        None if r["vision_tool_s"] is None else round(r["vision_tool_s"], 1)]))
print()
for name, r in out.items():
    print(name, "| flags:", " ".join(r["argv_flags"]))
print()
for name, r in out.items():
    print(name, "| task", r["task"], "| bddl", r["sim_bddl_override"], "| init", r["sim_init_override"],
          "| cap", r["transit_command_cap_m"], "| grid", r["transit_grid_spacing_m"], "| stepcap",
          r["transit_segment_step_cap"], "| vis", r["vision_mode"], r["vision_max_age_s"], "| billing", r["billing"],
          "| err", r["error"])
print()
print("per-step overheads (s): policy_nonmodel / all nonsim-nonmodel / all nonmodel / guard / sim_step_mean / decision_p50")
for name, r in out.items():
    def f(x):
        return "None" if x is None else f"{x:.4f}"
    print(name, f(r.get("derived_policy_nonmodel_per_step_s")), f(r.get("derived_nonsim_nonmodel_per_step_s")),
          f(r.get("derived_all_nonmodel_per_step_s")), f(r.get("derived_guard_per_step_s")),
          f(r.get("sim_step_mean_s")), f(r.get("decision_p50_s")), "video" if r["video"] else "novideo")
