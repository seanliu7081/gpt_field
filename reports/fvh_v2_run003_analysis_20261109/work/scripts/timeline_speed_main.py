#!/usr/bin/env python
"""timeline_speed: where the 208 s went and how fast the robot moved (V2 run 003).

Read-only on the run directory. Writes CSV/JSON/markdown fragments to the scratchpad.
Run with:  <venv>/bin/python -I timeline_speed_main.py
"""
import json
import os
import sys
from collections import OrderedDict, Counter

import numpy as np

RUN = "/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003"
OUT = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003"
TRANSLATION_SCALE_M = 0.1   # harness + patched live OSC scale (configuration.json osc_translation_scale_m)
ROTATION_SCALE_RAD = 0.5
STALE_SLOW_S, UNAVAILABLE_S, UNKNOWN_CMD_M = 5.0, 20.0, 0.005

os.makedirs(OUT + "/tables", exist_ok=True)


def jl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


trace = jl(RUN + "/trial/trace.jsonl")
events = jl(RUN + "/trial/foundation_vision_harness_V2/events.jsonl")
snaps = jl(RUN + "/trial/foundation_vision_harness_V2/vision/snapshots.jsonl")
result = json.load(open(RUN + "/result.json"))
perf = result["performance"]["timings"]

rows = [r for r in trace if r["event"] == "action"]
term_row = [r for r in trace if r["event"] == "policy_terminal"][0]
assert len(rows) == 61, len(rows)
W = {0: trace[0]["online_wall_s"]}            # online_wall_s at end of row k
for r in rows:
    W[r["step"]] = r["online_wall_s"]
W[62] = term_row["online_wall_s"]

# ---------------------------------------------------------------- clock offset
# monotonic() (events, policy) and perf_counter() (scene service) share CLOCK_MONOTONIC on Linux.
term_ev = [e for e in events if e["event"] == "terminal"][0]
started_at = term_ev["at_s"] - term_ev["wall_s"]          # policy.started_at (executor.py:212,227)
# Estimate control_started (T0) from the 51 accepted filter calls: call_time = captured_at + scene_age_s
job_by_rev = {s["evidence"]["revision"]: s for s in snaps}
est = []
for r in rows:
    me = r["decision"].get("motion_evidence") or {}
    if me.get("filter_status") in ("execute", "scaled"):
        snap = job_by_rev[me["scene_revision"]]
        call_t = snap["captured_at_s"] + me["scene_age_s"]
        # remaining in-row after the filter call: this call's filter_wall, recording(both), sim, feedback
        est.append(call_t + me["filter_wall_s"] + r["recording_submit_wall_s"] + r["simulator_step_wall_s"]
                   + r["feedback_wall_s"] - r["online_wall_s"])
est = np.array(est)
T0_filter = float(np.median(est))
fb = {e["step"]: e for e in events if e["event"] == "feedback"}
est2 = np.array([fb[r["step"]]["at_s"] - r["online_wall_s"] for r in rows])
T0_feedback = float(np.median(est2))
T0 = T0_filter
clock = {"policy_started_at_mono": started_at, "T0_from_filter_calls_median": T0_filter,
         "T0_from_filter_calls_spread_s": [float(est.min()), float(est.max())],
         "T0_from_feedback_events_median_(lower_bound)": T0_feedback,
         "T0_minus_started_at_s": T0_filter - started_at,
         "note": "online_s = at_s - T0; T0 uncertain by ~0.03 s (per-step overhead not individually timed)"}


def online(at_s):
    return at_s - T0


# ---------------------------------------------------------------- events per row
# decision-time events carry step = row-1; feedback carries step = row
ev_by_row = {k: [] for k in range(1, 63)}
for e in events:
    if e["event"] == "feedback":
        ev_by_row[e["step"]].append(e)
    else:
        ev_by_row[e["step"] + 1].append(e)

# ---------------------------------------------------------------- perception jobs
model_req_events = [e for e in events if e["event"] == "model_request"]
jobs = []
prev_gen = None
for j, s in enumerate(snaps, 1):
    ev = s["evidence"]
    t = ev["timings_s"]
    sub = sum(t.values())
    jobs.append(OrderedDict(job=j, frame=s["frame_id"], token=ev["request_token"],
                            captured_online=online(s["captured_at_s"]), generated_online=online(s["generated_at_s"]),
                            latency_from_capture_s=s["generated_at_s"] - s["captured_at_s"],
                            segmentation_s=t.get("segmentation_s", 0.0), depth_s=t.get("depth_s", 0.0),
                            geometry_s=t.get("geometry_s", 0.0), subtimers_s=sub,
                            remainder_s=s["generated_at_s"] - s["captured_at_s"] - sub,
                            depth_hit=ev["inference_cache"]["depth_hit"], seg_hit=ev["inference_cache"]["segmentation_hit"],
                            publish_interval_s=None if prev_gen is None else s["generated_at_s"] - prev_gen,
                            identity=ev["identity_counts"], targets_rev=ev["targets_revision"][:8],
                            captured_at_s=s["captured_at_s"], generated_at_s=s["generated_at_s"]))
    prev_gen = s["generated_at_s"]

# submit-time reconstruction (kind of job): binding jobs are submitted right after the model_request event
# (executor.py:378); forced refreshes right after a rejected filter call; cadence jobs at capture.
binding_tokens = {2: 1, 3: 3, 5: 4, 13: 5, 18: 6}   # token -> model request ordinal (events: source_binding)
forced_refresh_tokens = {4, 6, 11, 12, 14, 15, 16}  # local_reobserve events (7)
cadence_tokens = {1, 7, 8, 9, 10, 17}
assert set(binding_tokens) | forced_refresh_tokens | cadence_tokens == set(range(1, 19))
mr_by_ord = {e["ordinal"]: e for e in model_req_events}
lro = [e for e in events if e["event"] == "local_reobserve"]
# publish time ~ local_reobserve/source_binding event for waited jobs (after _save); gap vs generated_at = save cost
pub_gap = []
for e in events:
    if e["event"] in ("local_reobserve", "source_binding"):
        # find the job published just before this event
        cands = [s for s in snaps if s["generated_at_s"] <= e["at_s"]]
        s = max(cands, key=lambda s: s["generated_at_s"])
        pub_gap.append((e["event"], e["step"], s["evidence"]["revision"], e["at_s"] - s["generated_at_s"]))
for jb in jobs:
    tok = jb["token"]
    if tok in binding_tokens:
        sub_t = mr_by_ord[binding_tokens[tok]]["at_s"]
        kind = "binding(after model #%d)" % binding_tokens[tok]
    elif tok in cadence_tokens:
        sub_t = jb["captured_at_s"]
        kind = "cadence/refresh_steps"
    else:
        # forced refresh in _recover: submitted after a rejected filter call; use the preceding event
        # (candidate_selected or local_reobserve) + ~0.45 s typical rejected-filter wall as the lower bound
        prev_ev = max((e for e in events if e["at_s"] < jb["generated_at_s"] and e["event"] in
                       ("candidate_selected", "local_reobserve", "feedback")), key=lambda e: e["at_s"])
        sub_t = prev_ev["at_s"]
        kind = "forced_refresh(_recover) ~after %s@step%d" % (prev_ev["event"], prev_ev["step"])
    prev_done = jobs[jb["job"] - 2]["generated_at_s"] + 0.42 if jb["job"] > 1 else -np.inf
    start = max(sub_t, prev_done)
    jb["kind"] = kind
    jb["submit_online_est"] = online(sub_t)
    jb["processing_s_est"] = jb["generated_at_s"] - start
    jb["queue_wait_s_est"] = max(0.0, start - sub_t)
save_gap = np.array([g[3] for g in pub_gap])

# ---------------------------------------------------------------- per-row table
req_rows = {}
table = []
for r in rows + [term_row]:
    k = r["step"]
    if r["event"] == "policy_terminal":
        d = {"primitive": "terminal(no action)", "api_calls": [], "api_latency_s": 0.0,
             "control_timing": {"filter_wall_s": 0.0115, "filter_calls": 1}, "motion_evidence": {}, "phase": "segment_01"}
        k = 62
        prog = {}
        sim = fbk = rec = 0.0
        act = None
        before = after = None
    else:
        d = r["decision"]
        prog = r["progress"]
        sim, fbk, rec = r["simulator_step_wall_s"], r["feedback_wall_s"], r["recording_submit_wall_s"]
        act = r["action"]
        before, after = np.array(r["before_state"]), np.array(r["after_state"])
    me = d.get("motion_evidence") or {}
    ct = d.get("control_timing") or {}
    api = d.get("api_latency_s", 0.0) or 0.0
    dec = r["decision_latency_s"]
    filt = ct.get("filter_wall_s", 0.0)
    wait_overhead = dec - api - filt
    evs = ev_by_row.get(k, [])
    tags = []
    for e in evs:
        if e["event"] == "model_request":
            tags.append("model#%d %.2fs %s" % (e["ordinal"], e["latency_s"], "ok" if e["ok"] else e["error_type"]))
            req_rows[e["ordinal"]] = k
        elif e["event"] == "semantic_plan":
            segs = e["answer"].get("segments", [])
            tags.append("plan:" + "; ".join("%s %s%s" % (s["id"], s["candidates"][0]["skill"],
                        "" if s["candidates"][0].get("xyz_m") is None else str(s["candidates"][0]["xyz_m"])) for s in segs))
        elif e["event"] == "source_binding":
            tags.append("binding frame%d waited=%s @%.2f" % (e["source_frame_id"], e["waited"], online(e["at_s"])))
        elif e["event"] == "segment_started":
            tags.append("seg_start %s @%.2f" % (e["segment"]["id"], online(e["at_s"])))
        elif e["event"] == "candidate_selected":
            tags.append("cand%d selected @%.2f" % (e["candidate"], online(e["at_s"])))
        elif e["event"] == "candidate_unavailable":
            tags.append("cand%d UNAVAILABLE %s @%.2f" % (e["candidate"], e["reason"], online(e["at_s"])))
        elif e["event"] == "local_reobserve":
            tags.append("reobserve(%s) @%.2f" % (e["reason"], online(e["at_s"])))
        elif e["event"] == "recovery_handoff":
            tags.append("handoff(%s)" % e["reason"])
        elif e["event"] == "protocol_repair":
            tags.append("protocol_repair")
        elif e["event"] == "segment_result":
            tags.append("segment_result %s" % e["outcome"]["status"])
        elif e["event"] == "checkpoint":
            tags.append("checkpoint passed")
        elif e["event"] == "terminal":
            tags.append("TERMINAL blocked")
    cand = np.array(me.get("candidate_action", [np.nan] * 7))
    acc = np.array(me.get("accepted_action", [np.nan] * 7))
    row = OrderedDict(
        row=k, primitive=("hold" if d.get("primitive") == "observation_hold" else
                           "fragment" if d.get("primitive") == "measured_v2_fragment" else d.get("primitive")),
        phase=d.get("phase"), online_start=W[k - 1], online_end=W[k], duration_s=W[k] - W[k - 1],
        decision_s=dec, model_s=api, filter_s=filt, filter_calls=ct.get("filter_calls", 0),
        wait_plus_overhead_s=wait_overhead, sim_s=sim, feedback_s=fbk, recording_s=rec,
        variant=me.get("variant"), scale=me.get("scale"), scene_age_s=me.get("scene_age_s"),
        scene_rev=me.get("scene_revision"), reason=me.get("reason"), filter_status=me.get("filter_status"),
        response_model_slowdown=me.get("response_model_slowdown"), unknown_nearby=me.get("unknown_nearby_points"),
        n_rejected_options=len(me.get("rejected_options", [])),
        rejected_option_reasons=";".join("%s:%s" % (o["option"], o["reason"]) for o in me.get("rejected_options", [])),
        cand_xyz_mm=float(np.linalg.norm(cand[:3]) * TRANSLATION_SCALE_M * 1e3) if me else None,
        acc_xyz_mm=float(np.linalg.norm(acc[:3]) * TRANSLATION_SCALE_M * 1e3) if me else None,
        cand_rot_mrad=float(np.linalg.norm(cand[3:6]) * ROTATION_SCALE_RAD * 1e3) if me else None,
        acc_rot_mrad=float(np.linalg.norm(acc[3:6]) * ROTATION_SCALE_RAD * 1e3) if me else None,
        actual_mm=None if before is None else float(np.linalg.norm(after[:3] - before[:3]) * 1e3),
        actual_rot_mrad=None if not prog else prog.get("rotation_rad", 0) * 1e3,
        goal_dist_before_mm=None if not prog or prog.get("goal_distance_before_m") is None else prog["goal_distance_before_m"] * 1e3,
        events=" | ".join(tags))
    table.append(row)

# ---------------------------------------------------------------- partition
dec_total = sum(r["decision_latency_s"] for r in rows) + term_row["decision_latency_s"]
api_total = sum((r["decision"].get("api_latency_s") or 0) for r in rows)
filt_total = sum((r["decision"].get("control_timing") or {}).get("filter_wall_s", 0) for r in rows) + 0.011518466053530574
sim_total = sum(r["simulator_step_wall_s"] for r in rows)
fb_total = sum(r["feedback_wall_s"] for r in rows)
rec_total = sum(r["recording_submit_wall_s"] for r in rows)
status_total, trace_total = perf["status_write"]["total_s"], perf["trace_write"]["total_s"]
online_wall = result["online_wall_s"]
accounted = dec_total + sim_total + fb_total + rec_total + status_total + trace_total
agent_t = result["agent_stats"]["timing"]
partition = OrderedDict(
    online_wall_s=online_wall,
    decision_total_s=dec_total, decision_count=len(rows) + 1,
    model_s_from_trace=api_total, model_s_result=agent_t["model_s"],
    filter_s_from_trace=filt_total, filter_s_result=agent_t["command_filter_s"],
    perception_wait_result=agent_t["perception_wait_s"],
    decision_minus_model_minus_filter_s=dec_total - api_total - filt_total,
    decision_overhead_residual_s=dec_total - api_total - filt_total - agent_t["perception_wait_s"],
    simulator_step_s=sim_total, feedback_s=fb_total, recording_submit_s=rec_total,
    status_write_s=status_total, trace_write_s=trace_total,
    accounted_s=accounted, other_unaccounted_s=online_wall - accounted,
    check_sum_s=agent_t["model_s"] + agent_t["perception_wait_s"] + agent_t["command_filter_s"]
    + (dec_total - api_total - filt_total - agent_t["perception_wait_s"]) + sim_total + fb_total + rec_total
    + status_total + trace_total + (online_wall - accounted))

# non-model/non-filter decision time by row (= perception wait + small overhead), attributed to wait episodes
wait_rows = [(t["row"], t["wait_plus_overhead_s"], t["events"]) for t in table if t["wait_plus_overhead_s"] > 0.2]

# event-interval estimates of each wait episode
def ev(step, name, nth=0):
    found = [e for e in events if e["step"] == step and e["event"] == name]
    return found[nth]

episodes = []
# binding waits: segment_started -> source_binding (step 4, 6, 48, 61); step 1: decision start -> source_binding
sb = {e["step"]: e for e in events if e["event"] == "source_binding"}
dec_start_row2 = T0 + W[1]  # + status_write (~0.01) ; lower bound of wait
episodes.append(("binding wait", 1, 2, sb[1]["at_s"] - dec_start_row2, "job2(frame0)", "needed: segment_01 has grounding (executor.py:424-435 uses source_scene)"))
for st, job, need in ((4, "job3(frame3)", "anchor correction path executor.py:438-442 (delta was 0: resolved xyz == model xyz)"),
                      (6, "job5(frame5)", "NOT used: move_relative -> executor.py:412-416; line 438 tests original skill == move_to_pose -> False"),
                      (48, "job13(frame47)", "NOT used: move_relative (same)"),
                      (61, "job18(frame60)", "NOT used: move_relative (same); grounding only on later segment_02")):
    seg = ev(st, "segment_started")
    episodes.append(("binding wait", st, st + 1, sb[st]["at_s"] - seg["at_s"], job, need))
# forced refresh waits: previous (candidate_selected | local_reobserve) -> local_reobserve, minus one rejected filter call
for e in lro:
    prev = max((p for p in events if p["at_s"] < e["at_s"] and p["event"] in ("candidate_selected", "local_reobserve", "feedback")),
               key=lambda p: p["at_s"])
    episodes.append(("forced refresh (_recover) wait incl. one rejected filter call", e["step"], e["step"] + 1,
                     e["at_s"] - prev["at_s"], "reason=%s" % e["reason"], "after %s" % prev["event"]))

# ---------------------------------------------------------------- scene age at every filter call
# accepted calls: logged. rejected calls: reconstruct from latest published scene at the time.
def latest_scene_at(t_mono):
    cands = [s for s in snaps if s["generated_at_s"] + 0.42 <= t_mono]   # published after save (~0.42 s)
    return max(cands, key=lambda s: s["generated_at_s"]) if cands else None

ages_accepted = [t["scene_age_s"] for t in table if t["filter_status"] in ("execute", "scaled")]
# rejected calls: times from events
rejected_calls = []
for e in events:
    if e["event"] == "candidate_unavailable" and "scene_age_s" in e.get("evidence", {}):
        rejected_calls.append((e["step"], e["reason"], e["evidence"]["scene_age_s"], "logged"))
# others: candidate_selected -> first filter call shortly after; local_reobserve -> next filter call
for e in events:
    if e["event"] in ("candidate_selected", "local_reobserve") and e["step"] in (4, 46, 49):
        # scene in use right after this event
        if e["event"] == "local_reobserve":
            s = max((s for s in snaps if s["generated_at_s"] < e["at_s"]), key=lambda s: s["generated_at_s"])
        else:
            s = latest_scene_at(e["at_s"]) if e["step"] != 4 else job_by_rev[3]   # step4: binding job3 just consumed
            if e["step"] == 46:
                s = latest_scene_at(e["at_s"])
        rejected_calls.append((e["step"], "next filter call after %s" % e["event"], e["at_s"] - s["captured_at_s"],
                               "reconstructed(job%d)" % s["evidence"]["revision"]))

# ---------------------------------------------------------------- motion
frag = [t for t in table if t["primitive"] == "fragment"]
hold = [t for t in table if t["primitive"] == "hold"]
seg_rows = [r for r in rows if 7 <= r["step"] <= 45]
P = np.array([r["before_state"][:3] for r in seg_rows] + [seg_rows[-1]["after_state"][:3]])
path = float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))
net = float(np.linalg.norm(P[-1] - P[0]))
seg_elapsed_incl_entry = W[45] - W[6]
seg_elapsed_ctrl = W[45] - W[7]
seg_first_fb = fb[7]["at_s"]; seg_last_fb = fb[45]["at_s"]
seg_wait = sum(t["wait_plus_overhead_s"] for t in table if 7 <= t["row"] <= 45)
seg_model = sum(t["model_s"] for t in table if 7 <= t["row"] <= 45)
seg_filter = sum(t["filter_s"] for t in table if 7 <= t["row"] <= 45)
seg_sim = sum(t["sim_s"] for t in table if 7 <= t["row"] <= 45)
cand_mm = np.array([t["cand_xyz_mm"] for t in frag]); acc_mm = np.array([t["acc_xyz_mm"] for t in frag])
act_mm = np.array([t["actual_mm"] for t in frag]); scales = np.array([t["scale"] for t in frag])
ages = np.array([t["scene_age_s"] for t in frag])
variants = Counter(t["variant"] for t in frag)
statuses = Counter(t["filter_status"] for t in frag)
rms = Counter(bool(t["response_model_slowdown"]) for t in frag)
# expected age-limit scale: limit = min(1, 0.005/length_m)
lengths = cand_mm / 1e3
limit = np.minimum(1.0, UNKNOWN_CMD_M / np.maximum(lengths, 1e-12))
age_limited = ages > STALE_SLOW_S
scale_eq_limit = np.isclose(scales, limit, rtol=1e-6)
scale_below_limit = scales < limit * (1 - 1e-6)
unresolved_reason = Counter(t["rejected_option_reasons"] for t in frag)
gain = act_mm / np.where(acc_mm > 1e-9, acc_mm, np.nan)
all_rows_act = np.array([float(np.linalg.norm(np.array(r["after_state"][:3]) - np.array(r["before_state"][:3])) * 1e3) for r in rows])
near_zero = all_rows_act < 0.2
first_state = np.array(rows[0]["before_state"]); last_state = np.array(rows[-1]["after_state"])
net_run = float(np.linalg.norm(last_state[:3] - first_state[:3]) * 1e3)
seg_cand = cand_mm[[i for i, t in enumerate(frag) if 7 <= t["row"] <= 45]]
seg_acc = acc_mm[[i for i, t in enumerate(frag) if 7 <= t["row"] <= 45]]
seg_act = act_mm[[i for i, t in enumerate(frag) if 7 <= t["row"] <= 45]]
seg_gain = np.nanmedian(seg_act / seg_acc)
motion = OrderedDict(
    fragment_steps=len(frag), hold_steps=len(hold),
    completed_segment=OrderedDict(rows="7-45", steps=len(seg_rows), path_mm=path * 1e3, net_mm=net * 1e3,
                                  nominal_mm=50.0, start_xyz=P[0].tolist(), end_xyz=P[-1].tolist(),
                                  elapsed_incl_row7_waits_s=seg_elapsed_incl_entry, elapsed_rows8_45_s=seg_elapsed_ctrl,
                                  elapsed_first_to_last_feedback_s=seg_last_fb - seg_first_fb,
                                  mm_per_step=path * 1e3 / len(seg_rows),
                                  mm_per_s_incl_entry=path * 1e3 / seg_elapsed_incl_entry,
                                  mm_per_s_rows8_45=(path * 1e3 - seg_act[0]) / seg_elapsed_ctrl,
                                  model_s=seg_model, wait_plus_overhead_s=seg_wait, filter_s=seg_filter, sim_s=seg_sim,
                                  sum_requested_cand_mm=float(seg_cand.sum()), sum_commanded_acc_mm=float(seg_acc.sum()),
                                  sum_actual_mm=float(seg_act.sum()), median_osc_gain_actual_over_commanded=float(seg_gain),
                                  counterfactual_arithmetic_only=OrderedDict(
                                      note="candidate(mm) x median gain; NOT a prediction (OSC saturates, candidate shrinks near goal)",
                                      per_step_mm_if_scale1=float(np.median(seg_cand) * seg_gain),
                                      median_candidate_mm=float(np.median(seg_cand)), median_accepted_mm=float(np.median(seg_acc)),
                                      median_actual_mm=float(np.median(seg_act)))),
    all_fragment=OrderedDict(variants=dict(variants), statuses=dict(statuses), response_model_slowdown_true=rms.get(True, 0),
                             scene_age_min=float(ages.min()), scene_age_median=float(np.median(ages)), scene_age_max=float(ages.max()),
                             steps_age_gt_5s=int(age_limited.sum()), steps_scale_equals_age_limit=int(scale_eq_limit.sum()),
                             steps_scale_below_age_limit=int(scale_below_limit.sum()),
                             rows_scale_below_limit=[t["row"] for t, b in zip(frag, scale_below_limit) if b],
                             rejected_option_reasons=dict(unresolved_reason),
                             actual_mm_median=float(np.median(act_mm)), actual_mm_sum=float(act_mm.sum()),
                             accepted_mm_median=float(np.median(acc_mm)), candidate_mm_median=float(np.median(cand_mm)),
                             gain_median=float(np.nanmedian(gain)), gain_p10_p90=[float(np.nanpercentile(gain, 10)), float(np.nanpercentile(gain, 90))]),
    whole_run=OrderedDict(net_displacement_mm=net_run, start_xyz=first_state[:3].tolist(), end_xyz=last_state[:3].tolist(),
                          sum_path_all_rows_mm=float(all_rows_act.sum()),
                          near_zero_steps_lt_0p2mm=int(near_zero.sum()), near_zero_rows=[int(r["step"]) for r, b in zip(rows, near_zero) if b],
                          near_zero_fragment_rows=[int(r["step"]) for r, b in zip(rows, near_zero) if b and r["decision"].get("primitive") == "measured_v2_fragment"]))

# ---------------------------------------------------------------- per-step cost (fragment rows without waits)
pure = [t for t in frag if t["wait_plus_overhead_s"] < 0.2 and t["model_s"] == 0]
def q(a):
    a = np.array(a, float)
    return OrderedDict(n=len(a), mean=float(a.mean()), p50=float(np.median(a)), p95=float(np.percentile(a, 95)), max=float(a.max()), sum=float(a.sum()))
cost = OrderedDict(
    pure_control_rows=len(pure),
    step_period_s=q([t["duration_s"] for t in pure]),
    decision_s=q([t["decision_s"] for t in pure]), filter_s=q([t["filter_s"] for t in pure]),
    decision_minus_filter_s=q([t["decision_s"] - t["filter_s"] for t in pure]),
    sim_s=q([t["sim_s"] for t in pure]), feedback_s=q([t["feedback_s"] for t in pure]), recording_s=q([t["recording_s"] for t in pure]),
    status_write_result=perf["status_write"], trace_write_result=perf["trace_write"],
    other_per_step_s=q([t["duration_s"] - t["decision_s"] - t["sim_s"] - t["feedback_s"] - t["recording_s"] for t in pure]),
    filter_latency_buckets=result["agent_stats"]["motion"]["timing"]["latency"])
# contention: step period while a perception job is being processed vs not
busy = []
for jb in jobs:
    busy.append((T0 + jb["submit_online_est"] if jb["kind"].startswith("cadence") else jb["generated_at_s"] - jb["processing_s_est"], jb["generated_at_s"] + 0.42))
def in_busy(t):
    return any(a <= t <= b for a, b in busy)
per_contended = [t["duration_s"] for t in pure if in_busy(T0 + 0.5 * (t["online_start"] + t["online_end"]))]
per_free = [t["duration_s"] for t in pure if not in_busy(T0 + 0.5 * (t["online_start"] + t["online_end"]))]
cost["step_period_while_perception_worker_busy"] = q(per_contended) if per_contended else None
cost["step_period_while_worker_idle"] = q(per_free) if per_free else None
cost["filter_while_busy"] = q([t["filter_s"] for t in pure if in_busy(T0 + 0.5 * (t["online_start"] + t["online_end"]))])
cost["filter_while_idle"] = q([t["filter_s"] for t in pure if not in_busy(T0 + 0.5 * (t["online_start"] + t["online_end"]))])

# ---------------------------------------------------------------- model requests
reqs = []
import glob
prev = None
for f in sorted(glob.glob(RUN + "/trial/requests/*.result.json")):
    d = json.load(open(f)); b = d["budget"]
    cur = {k: b[k] for k in ("input_tokens", "output_tokens", "reasoning_tokens", "cached_input_tokens")}
    delta = {k: cur[k] - (prev[k] if prev else 0) for k in cur}
    prev = cur
    ordn = int(os.path.basename(f)[:6])
    resp = json.load(open(f.replace(".result.json", ".response.json")))
    usage = resp["usage"]
    stream = json.load(open(f.replace(".result.json", ".stream.json")))
    mr = mr_by_ord[ordn]; rt = mr["request_timing"]
    reasoning = usage["output_tokens_details"]["reasoning_tokens"]; visible = usage["output_tokens"] - reasoning
    pred_lo = 6.6 + 0.051 * reasoning + 0.007 * visible + 0.019 * usage["input_tokens"] / 1000
    pred_hi = 6.9 + 0.051 * reasoning + 0.007 * visible + 0.019 * usage["input_tokens"] / 1000
    reqs.append(OrderedDict(ordinal=ordn, row=req_rows.get(ordn), status=rt["status"], error=mr["error_type"],
                            start_online=online(mr["at_s"]) - mr["latency_s"], end_online=online(mr["at_s"]),
                            latency_s=mr["latency_s"], transport_s=rt["transport_elapsed_s"], headers_s=rt["headers_received_s"],
                            first_visible_s=rt["first_visible_output_s"], output_generation_s=rt["output_generation_s"],
                            completion_s=rt["completion_s"], input_tokens=usage["input_tokens"], output_tokens=usage["output_tokens"],
                            reasoning_tokens=reasoning, visible_tokens=visible, budget_delta_matches_usage=(delta["input_tokens"] == usage["input_tokens"] and delta["output_tokens"] == usage["output_tokens"] and delta["reasoning_tokens"] == reasoning),
                            visible_tok_per_s=visible / rt["output_generation_s"] if rt["output_generation_s"] else None,
                            visible_chars=stream["visible_characters"], server_created=resp["created_at"], server_completed=resp["completed_at"],
                            server_elapsed_s=resp["completed_at"] - resp["created_at"],
                            h1_model_pred_s=[pred_lo, pred_hi], obs_minus_pred_mid_s=mr["latency_s"] - 0.5 * (pred_lo + pred_hi),
                            reasoning_phase_s=rt["first_visible_output_s"] - rt["headers_received_s"],
                            s_per_reasoning_token=(rt["first_visible_output_s"] - rt["headers_received_s"]) / reasoning if reasoning else None))
model_total = sum(r["latency_s"] for r in reqs)

# step-59 claim: request 6 vs job 17
job17 = job_by_rev[17]; job18 = job_by_rev[18]
mr6 = mr_by_ord[6]
req6_start = mr6["at_s"] - mr6["latency_s"]
handoff59 = ev(59, "recovery_handoff")
step59 = OrderedDict(handoff_online=online(handoff59["at_s"]), request6_start_online=online(req6_start),
                     job17_captured_online=online(job17["captured_at_s"]), job17_generated_online=online(job17["generated_at_s"]),
                     job17_published_est_online=online(job17["generated_at_s"]) + float(np.median(save_gap)),
                     job17_generated_minus_handoff_s=job17["generated_at_s"] - handoff59["at_s"],
                     job17_published_minus_request6_start_s=job17["generated_at_s"] + float(np.median(save_gap)) - req6_start,
                     request6_end_online=online(mr6["at_s"]), job18_captured_online=online(job18["captured_at_s"]),
                     job18_generated_online=online(job18["generated_at_s"]), binding61_online=online(sb[61]["at_s"]),
                     scene_age_at_step61_filter_s=ev(61, "candidate_unavailable")["evidence"]["scene_age_s"],
                     age_of_job17_at_step61_filter_s=ev(61, "candidate_unavailable")["at_s"] - job17["captured_at_s"])

# scene age at first filter call after each binding = request latency + binding wait (+ small)
binding_age = []
for st, tok in ((4, 3), (6, 5), (48, 13), (61, 18)):
    snap = job_by_rev[tok]
    cs = ev(st, "candidate_selected") if st != 61 else ev(61, "candidate_selected")
    binding_age.append(OrderedDict(step=st, job=tok, frame=snap["frame_id"], age_at_candidate_selected_s=cs["at_s"] - snap["captured_at_s"],
                                   model_request_s=mr_by_ord[binding_tokens[tok]]["latency_s"],
                                   binding_wait_s=[e for e in episodes if e[0] == "binding wait" and e[1] == st][0][3]))

out = OrderedDict(clock=clock, partition=partition, wait_rows=wait_rows, wait_episodes=episodes,
                  save_gap_generated_to_publish_event_s=OrderedDict(n=len(save_gap), median=float(np.median(save_gap)), min=float(save_gap.min()), max=float(save_gap.max()), detail=pub_gap),
                  jobs=jobs, worker_s_result=result["agent_stats"]["perception"]["worker_s"],
                  worker_s_est_sum_processing=float(sum(j["processing_s_est"] for j in jobs)),
                  subtimer_sums=OrderedDict(segmentation=float(sum(j["segmentation_s"] for j in jobs)), depth=float(sum(j["depth_s"] for j in jobs)), geometry=float(sum(j["geometry_s"] for j in jobs))),
                  cadence=result["agent_stats"]["perception"],
                  ages_accepted=ages_accepted, rejected_calls_age=rejected_calls, binding_age=binding_age,
                  motion=motion, cost=cost, requests=reqs, model_total_s=model_total, step59=step59)
json.dump(out, open(OUT + "/tables/timeline_speed_summary.json", "w"), indent=1, default=float)

# CSV of table
import csv
with open(OUT + "/tables/timeline_speed_steps.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
    w.writeheader()
    for t in table:
        w.writerow(t)
json.dump(table, open(OUT + "/tables/timeline_speed_steps.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float)[:200000])
