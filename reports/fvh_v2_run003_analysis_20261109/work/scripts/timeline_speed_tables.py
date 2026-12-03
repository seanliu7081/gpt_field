#!/usr/bin/env python
"""Emit markdown tables (per-step timeline, perception jobs, model requests, H1 comparison) from the saved summary."""
import json
import numpy as np

OUT = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003"
S = json.load(open(OUT + "/tables/timeline_speed_summary.json"))
T = json.load(open(OUT + "/tables/timeline_speed_steps.json"))
H1 = json.load(open("/workspace/gpt_field/runs/agent_speedup_v2_uc71_can_obstacle_transit100_t04_20261103_001/result_summary.json"))


def f(x, n=2):
    return "-" if x is None else ("%.*f" % (n, x))


lines = ["| row | kind | online start-end (s) | dur (s) | model (s) | perception wait+oh (s) | filter (s)/calls | sim (s) | variant / scale | scene age (s) / job | cand -> accepted -> actual (mm) | events during this decision |",
         "|---:|---|---|---:|---:|---:|---|---:|---|---|---|---|"]
for t in T:
    kind = {"hold": "HOLD", "fragment": "FRAG", "terminal(no action)": "TERMINAL"}.get(t["primitive"], t["primitive"])
    var = "-" if t["variant"] is None else "%s / %s" % (t["variant"], f(t["scale"], 3))
    age = "-" if t["scene_age_s"] is None else "%s / j%s" % (f(t["scene_age_s"], 1), t["scene_rev"])
    mot = ("%s -> %s -> %s" % (f(t["cand_xyz_mm"], 1), f(t["acc_xyz_mm"], 2), f(t["actual_mm"], 2))) if t["cand_xyz_mm"] is not None else (
        "- -> - -> %s" % f(t["actual_mm"], 2) if t["actual_mm"] is not None else "-")
    wait = f(t["wait_plus_overhead_s"]) if t["wait_plus_overhead_s"] > 0.15 else "0"
    ev = t["events"].replace("|", "/")
    if t["rejected_option_reasons"]:
        ev += (" / rejected options: " + t["rejected_option_reasons"][:90])
    lines.append("| %d | %s | %s-%s | %s | %s | %s | %s/%d | %s | %s | %s | %s | %s |" % (
        t["row"], kind, f(t["online_start"]), f(t["online_end"]), f(t["duration_s"]), f(t["model_s"]) if t["model_s"] else "0",
        wait, f(t["filter_s"]), t["filter_calls"], f(t["sim_s"]), var, age, mot, ev))
open(OUT + "/tables/timeline_table.md", "w").write("\n".join(lines) + "\n")

# perception jobs
J = S["jobs"]
lines = ["| job | frame | kind | captured (online s) | submitted est. | generated | processing est. (s) | queue wait est. | gen-captured (s) | SAM | DA3 | geom | untimed remainder | cache (seg/depth) | publish interval (s) |",
         "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
for j in J:
    lines.append("| %d | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s/%s | %s |" % (
        j["job"], j["frame"], j["kind"].split(" ~")[0], f(j["captured_online"]), f(j["submit_online_est"]), f(j["generated_online"]),
        f(j["processing_s_est"]), f(j["queue_wait_s_est"]), f(j["latency_from_capture_s"]), f(j["segmentation_s"]), f(j["depth_s"]), f(j["geometry_s"]),
        f(j["processing_s_est"] - j["subtimers_s"]), "hit" if j["seg_hit"] else "miss", "hit" if j["depth_hit"] else "miss", f(j["publish_interval_s"])))
open(OUT + "/tables/jobs_table.md", "w").write("\n".join(lines) + "\n")

# requests
R = S["requests"]
lines = ["| # | row | status | start-end (online s) | latency (s) | headers (s) | first visible (s) | output gen (s) | input tok | output tok | reasoning tok | visible tok | visible tok/s | s per reasoning tok | H1 fit (s) | obs - fit (s) | server created->completed (s) |",
         "|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|"]
for r in R:
    lines.append("| %d | %d | %s | %s-%s | %s | %s | %s | %s | %d | %d | %d | %d | %s | %s | %s-%s | %s | %d |" % (
        r["ordinal"], r["row"], r["status"], f(r["start_online"]), f(r["end_online"]), f(r["latency_s"]), f(r["headers_s"]), f(r["first_visible_s"]),
        f(r["output_generation_s"]), r["input_tokens"], r["output_tokens"], r["reasoning_tokens"], r["visible_tokens"], f(r["visible_tok_per_s"], 1),
        f(r["s_per_reasoning_token"], 3), f(r["h1_model_pred_s"][0], 1), f(r["h1_model_pred_s"][1], 1), f(r["obs_minus_pred_mid_s"]), r["server_elapsed_s"]))
open(OUT + "/tables/requests_table.md", "w").write("\n".join(lines) + "\n")

# H1 comparison
h1t = H1["timing"]; h1m = H1["model_calls"]
v2 = json.load(open("/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003/result.json"))
agent_t = v2["agent_stats"]["timing"]
comp = [["outcome", "success (libero_success=%s), grasp reached" % H1["libero_success"], "blocked at step 61; 0 gripper closures, 0 grasp attempts; raw/strict false"],
        ["run completeness", "completed run", "incomplete run (terminated by harness logic)"],
        ["wall (wrapper/launch total)", "%.1f s (total_wrapper_wall_s)" % h1t["total_wrapper_wall_s"], "%.1f s (launch_total_wall_s)" % v2["launch_total_wall_s"]],
        ["control + plan", "%.1f s (control_without_video_s %.1f + initial_plan_model_s %.1f)" % (h1t["control_without_video_s"] + h1t["initial_plan_model_s"], h1t["control_without_video_s"], h1t["initial_plan_model_s"]),
         "%.2f s online wall (includes perception waits; video is asynchronous)" % v2["online_wall_s"]],
        ["actions", "%d" % H1["steps"], "61 (51 fragment + 10 observation-hold)"],
        ["model requests", "%d execution + %d initial plan" % (h1m["execution"], h1m["initial_plan"]), "6 (5 accepted plans + 1 protocol repair)"],
        ["model time", "%.1f s (execution_model_pipeline_s %.1f + initial plan %.1f) = %.0f%% of control+plan" % (h1t["execution_model_pipeline_s"] + h1t["initial_plan_model_s"], h1t["execution_model_pipeline_s"], h1t["initial_plan_model_s"], 100 * (h1t["execution_model_pipeline_s"] + h1t["initial_plan_model_s"]) / (h1t["control_without_video_s"] + h1t["initial_plan_model_s"])),
         "%.2f s = %.1f%% of online wall" % (agent_t["model_s"], 100 * agent_t["model_s"] / v2["online_wall_s"])],
        ["mean model latency", "%.1f s (execution calls)" % (h1t["execution_model_pipeline_s"] / h1m["execution"]), "%.2f s" % (agent_t["model_s"] / 6)],
        ["non-model time per action", "%.3f s/action incl. simulator stepping ((control_without_video - execution model)/steps)" % ((h1t["control_without_video_s"] - h1t["execution_model_pipeline_s"]) / H1["steps"]),
         "%.2f s/action incl. perception waits; %.2f s/step on the 48 pure control steps (filter 0.51 + sim 0.16 + other 0.10)" % ((v2["online_wall_s"] - agent_t["model_s"]) / 61, S["cost"]["step_period_s"]["mean"])],
        ["perception waits", "n/a (no foundation-vision pipeline; model-written obstacle boxes)", "%.2f s = %.1f%%" % (agent_t["perception_wait_s"], 100 * agent_t["perception_wait_s"] / v2["online_wall_s"])],
        ["end-effector travel", "reached the mug (grasp), per brief; not recomputed here", "net %.1f mm; one 50 mm nominal segment completed (47.4 mm path, 39 steps)" % S["motion"]["whole_run"]["net_displacement_mm"]],
        ["forbidden contacts (evaluator)", "palm-on-target contacts recorded (per brief)", "0 forbidden contact points (terminal_evaluator_status.json)"]]
lines = ["| quantity | H1 uc7.1 transit100 T04 (completed run; result_summary.json) | V2 run 003 (incomplete run) |", "|---|---|---|"]
for row in comp:
    lines.append("| %s | %s | %s |" % tuple(row))
open(OUT + "/tables/h1_comparison.md", "w").write("\n".join(lines) + "\n")
print(open(OUT + "/tables/h1_comparison.md").read())
print("H1 timing:", h1t, "model_calls:", {k: h1m[k] for k in ("initial_plan", "execution", "total")}, "steps", H1["steps"], "libero_success", H1["libero_success"])
