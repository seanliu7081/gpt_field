#!/usr/bin/env python3
"""Per-step timing accounting for the fifteen V3 runs from trial/trace.jsonl
(runner-recorded wall times) joined with the harness event log for segment profiles.
Also derives the plan's I-19 'policy time' (steps*0.05 + blocking waits + compute beyond
the control period) for comparison. Read-only. Writes results/v3_arch_plan_timing.json."""
import json
import statistics as st

RUNS = "/workspace/gpt_field/runs"
SCR = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003"
ORDER = ["t04_can_obstacle_001", "t08_bottle_obstacle_001", "t07_original_001", "t04_can_obstacle_006",
         "t04_can_obstacle_008", "t08_bottle_obstacle_004", "t04_can_obstacle_002", "t04_can_obstacle_009",
         "t08_bottle_obstacle_005", "t04_can_obstacle_003", "t04_can_obstacle_005", "t04_can_obstacle_007",
         "t08_bottle_obstacle_002", "t08_bottle_obstacle_003", "t04_can_obstacle_004"]
REV = {"t04_can_obstacle_001": "r1", "t04_can_obstacle_006": "r1", "t04_can_obstacle_008": "r1",
       "t08_bottle_obstacle_001": "r1", "t08_bottle_obstacle_004": "r1", "t07_original_001": "r1",
       "t04_can_obstacle_002": "r2", "t04_can_obstacle_009": "r2", "t08_bottle_obstacle_005": "r2",
       "t04_can_obstacle_003": "r3", "t04_can_obstacle_005": "r3", "t04_can_obstacle_007": "r3",
       "t08_bottle_obstacle_002": "r3", "t08_bottle_obstacle_003": "r3", "t04_can_obstacle_004": "r4"}
DT = 0.05


def q(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


out = {}
for name in ORDER:
    base = f"{RUNS}/foundation_vision_harness_V3_{name}/trial"
    # step -> profile from events (candidate_activated at step s covers actions issued from step s until the result)
    spans = []
    cur = None
    for line in open(f"{base}/foundation_vision_harness_V3/events.jsonl"):
        e = json.loads(line)
        if e["event"] == "candidate_activated":
            r = e["resolved"]
            kind = r["profile"] if r["skill"] in ("move_to_pose", "move_relative", "approach") else r["skill"]
            cur = [e["step"], None, kind]
        elif e["event"] in ("segment_result", "candidate_failed") and cur is not None:
            cur[1] = e["step"]
            spans.append(tuple(cur))
            cur = None
    if cur is not None:
        spans.append((cur[0], 10 ** 9, cur[2]))

    def kind_of(decision_step):
        for a, b, k in spans:
            if a <= decision_step < b:
                return k
        return "unknown"

    rows = []
    hold_rows = model_rows = 0
    terminal_latency = None
    for line in open(f"{base}/trace.jsonl"):
        r = json.loads(line)
        if r["event"] == "policy_terminal":
            terminal_latency = r.get("decision_latency_s")
        if r["event"] != "action":
            continue
        d = r["decision"]
        calls = d.get("api_calls") or []
        guard = (r.get("control_timing") or {}).get("robot_guard_wall_s", 0.0)
        total = r["decision_latency_s"] + r["simulator_step_wall_s"] + r["feedback_wall_s"] + r["recording_submit_wall_s"]
        rows.append({"step": d["step"], "prim": d["primitive"], "model": bool(calls),
                     "api_latency": d.get("api_latency_s", 0.0), "decision": r["decision_latency_s"],
                     "sim": r["simulator_step_wall_s"], "feedback": r["feedback_wall_s"],
                     "rec": r["recording_submit_wall_s"], "guard": guard, "total": total,
                     "kind": kind_of(d["step"]) if d["primitive"] != "observation_hold" else "hold",
                     "online": r["online_wall_s"]})
        hold_rows += d["primitive"] == "observation_hold"
        model_rows += bool(calls)
    nm = [x for x in rows if not x["model"]]
    res = {"revision": REV[name], "n_action_rows": len(rows), "n_hold_rows": hold_rows, "n_model_rows": model_rows,
           "terminal_decision_latency_s": terminal_latency}
    res["nonmodel_step_total_median_s"] = st.median(x["total"] for x in nm)
    res["nonmodel_step_total_p95_s"] = q([x["total"] for x in nm], .95)
    res["nonmodel_step_total_mean_s"] = st.mean(x["total"] for x in nm)
    for comp in ("decision", "sim", "feedback", "rec", "guard"):
        res[f"nonmodel_{comp}_median_s"] = st.median(x[comp] for x in nm)
        res[f"nonmodel_{comp}_p95_s"] = q([x[comp] for x in nm], .95)
    # harness-side overhead excluding the simulator IPC (decision + feedback + recording)
    res["nonmodel_harness_only_median_s"] = st.median(x["decision"] + x["feedback"] + x["rec"] for x in nm)
    res["nonmodel_harness_only_p95_s"] = q([x["decision"] + x["feedback"] + x["rec"] for x in nm], .95)
    by_kind = {}
    for x in nm:
        by_kind.setdefault(x["kind"], []).append(x)
    res["by_kind"] = {k: {"n": len(v), "feedback_median_s": st.median(y["feedback"] for y in v),
                          "feedback_p95_s": q([y["feedback"] for y in v], .95),
                          "feedback_max_s": max(y["feedback"] for y in v),
                          "feedback_sum_s": sum(y["feedback"] for y in v),
                          "decision_median_s": st.median(y["decision"] for y in v),
                          "decision_p95_s": q([y["decision"] for y in v], .95),
                          "decision_max_s": max(y["decision"] for y in v),
                          "total_median_s": st.median(y["total"] for y in v)} for k, v in sorted(by_kind.items())}
    # drift of per-step cost across the episode (first vs last third, non-model rows)
    third = max(1, len(nm) // 3)
    res["nonmodel_total_median_first_third_s"] = st.median(x["total"] for x in nm[:third])
    res["nonmodel_total_median_last_third_s"] = st.median(x["total"] for x in nm[-third:])
    # model time attached to action rows + terminal decision
    api_sum = sum(x["api_latency"] for x in rows)
    res["api_latency_on_action_rows_s"] = api_sum
    # plan I-19 policy time: simulated motion + blocking waits + compute beyond the control period
    # non-model rows only: on model rows the decision time also contains the vision-tool wait,
    # which is already counted as a blocking wait (agent_stats.timing.vision_tool_s).
    over = sum(max(0.0, x["decision"] + x["feedback"] - DT) for x in rows if not x["model"])
    res["compute_beyond_period_s"] = over
    res["n_rows_compute_beyond_period"] = sum(1 for x in rows if not x["model"] and x["decision"] + x["feedback"] > DT)
    res["max_nonmodel_decision_s"] = max(x["decision"] for x in rows if not x["model"])
    res["max_nonmodel_feedback_s"] = max(x["feedback"] for x in rows if not x["model"])
    out[name] = res

runs = json.load(open(f"{SCR}/results/v3_arch_plan_runs.json"))
for name in ORDER:
    r, o = runs[name], out[name]
    o["steps"] = r["steps"]
    o["online_wall_s"] = r["online_wall_s"]
    o["model_s"] = r["model_s"]
    o["vision_tool_s"] = r["vision_tool_s"]
    o["plan_policy_time_s"] = r["steps"] * DT + r["model_s"] + r["vision_tool_s"] + o["compute_beyond_period_s"]
    o["sim_motion_s"] = r["steps"] * DT
    o["model_share_of_online"] = r["model_s"] / r["online_wall_s"]
    o["sim_step_share_of_online"] = r["sim_step_total_s"] / r["online_wall_s"]

with open(f"{SCR}/results/v3_arch_plan_timing.json", "w") as f:
    json.dump(out, f, indent=1, sort_keys=True)


def f(x, n=4):
    return "None" if x is None else f"{x:.{n}f}"


print("run rev | rows hold model | nonmodel total median p95 mean | sim med | decision med | guard med | feedback med p95 | harness-only med p95 | first/last third")
for name in ORDER:
    o = out[name]
    print(name.replace("_can_obstacle", "").replace("_bottle_obstacle", "").replace("_original", ""), o["revision"], "|",
          o["n_action_rows"], o["n_hold_rows"], o["n_model_rows"], "|", f(o["nonmodel_step_total_median_s"]),
          f(o["nonmodel_step_total_p95_s"]), f(o["nonmodel_step_total_mean_s"]), "|", f(o["nonmodel_sim_median_s"]), "|",
          f(o["nonmodel_decision_median_s"]), "|", f(o["nonmodel_guard_median_s"]), "|", f(o["nonmodel_feedback_median_s"]),
          f(o["nonmodel_feedback_p95_s"]), "|", f(o["nonmodel_harness_only_median_s"]), f(o["nonmodel_harness_only_p95_s"]),
          "|", f(o["nonmodel_total_median_first_third_s"]), f(o["nonmodel_total_median_last_third_s"]))
print()
print("run rev | transit steps: n fb_med fb_p95 fb_max fb_sum dec_med dec_p95 dec_max | contact steps: n fb_med fb_p95 fb_max")
for name in ORDER:
    o = out[name]
    t, c = o["by_kind"].get("transit"), o["by_kind"].get("contact")
    print(name.replace("_can_obstacle", "").replace("_bottle_obstacle", "").replace("_original", ""), o["revision"], "|",
          t["n"], f(t["feedback_median_s"]), f(t["feedback_p95_s"]), f(t["feedback_max_s"]), f(t["feedback_sum_s"], 2),
          f(t["decision_median_s"]), f(t["decision_p95_s"]), f(t["decision_max_s"]), "|",
          c["n"], f(c["feedback_median_s"]), f(c["feedback_p95_s"]), f(c["feedback_max_s"]),
          "| kinds", {k: v["n"] for k, v in o["by_kind"].items()})
print()
print("run rev | steps online model_s tool_s | sim motion | compute>period | plan policy time | model share | sim-step share")
for name in ORDER:
    o = out[name]
    print(name.replace("_can_obstacle", "").replace("_bottle_obstacle", "").replace("_original", ""), o["revision"], "|",
          o["steps"], f(o["online_wall_s"], 1), f(o["model_s"], 1), f(o["vision_tool_s"], 1), "|", f(o["sim_motion_s"], 1),
          "|", f(o["compute_beyond_period_s"], 2), o["n_rows_compute_beyond_period"], f(o["max_nonmodel_decision_s"], 3),
          f(o["max_nonmodel_feedback_s"], 3), "|", f(o["plan_policy_time_s"], 1), "|",
          f(o["model_share_of_online"], 3), f(o["sim_step_share_of_online"], 3))
