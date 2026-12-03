"""Independent per-run extraction for the fifteen foundation_vision_harness_V3 runs.

Reads ONLY: result.json, trial/summary.json, trial/trace.jsonl, trial/truth_terminal.json,
trial/truth_after_same_gripper_hold.json, trial/terminal_evaluator_status.json,
trial/foundation_vision_harness_V3/events.jsonl, trial/requests/*.response.json, *.stream.json,
configuration.json.  analysis.json and REPORT.md are never opened.
Writes results/v3_outcomes_audit_runs.json (one record per run, including per-call rows).
"""
import glob, json, math, os, statistics, sys, collections, datetime

RUNS_DIR = "/workspace/gpt_field/runs"
OUT = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_runs.json"
NAMES = (["t04_can_obstacle_%03d" % i for i in range(1, 10)]
         + ["t08_bottle_obstacle_%03d" % i for i in range(1, 6)] + ["t07_original_001"])


def jl(path):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load(path):
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


def med(xs):
    return statistics.median(xs) if xs else None


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def owner(name):
    return name.split(":")[0]


def atom_record(a):
    rec = {"atom": a.get("atom"), "kind": a.get("kind"), "raw": a.get("raw"), "strict": a.get("strict"),
           "why_not": a.get("why_not"),
           "failing_checks": sorted(k for k, v in (a.get("checks") or {}).items() if v is not True)}
    lib = a.get("libero") or {}
    num = a.get("numbers") or {}
    rec["origin"] = num.get("origin")
    rec["tilt_deg"] = num.get("tilt_deg")
    rec["robot_contacts"] = num.get("robot_contacts")
    rec["other_supports"] = num.get("other_supports")
    rec["speed_mps"] = num.get("speed_mps")
    rec["com_margin_target_mm"] = num.get("com_margin_target_mm", num.get("com_margin_region_mm"))
    if a.get("kind") == "on_object":
        rec["xy_dist_mm"] = lib.get("xy_dist_mm")
        rec["xy_limit_mm"] = 30.0
        rec["libero_xy_ok"] = lib.get("xy_ok")
        rec["libero_z_ok"] = lib.get("z_ok")
        rec["libero_contact"] = lib.get("contact")
    elif a.get("kind") == "on_fixture_region":
        d = lib.get("d_site")
        h = lib.get("half_xy")
        if d and h:
            rec["xy_dist_mm"] = round(1000 * math.hypot(d[0], d[1]), 2)      # distance of origin from region centre (site frame)
            rec["region_half_xy_mm"] = [1000 * h[0], 1000 * h[1]]
            rec["region_xy_margin_mm"] = round(1000 * min(h[0] - abs(d[0]), h[1] - abs(d[1])), 2)
            rec["d_site_m"] = d
        rec["libero_under"] = lib.get("under")
        rec["libero_parent_contact"] = lib.get("parent_contact")
    else:
        rec["libero"] = lib
    return rec


def extract(name):
    root = f"{RUNS_DIR}/foundation_vision_harness_V3_{name}"
    trial = root + "/trial"
    res = load(root + "/result.json")
    summ = load(trial + "/summary.json")
    conf = load(root + "/configuration.json")
    tt = load(trial + "/truth_terminal.json")
    th = load(trial + "/truth_after_same_gripper_hold.json")
    tes = load(trial + "/terminal_evaluator_status.json")
    out = {"name": name, "task": res.get("task"), "task_prompt": conf.get("task_prompt"),
           "revision": res["agent_stats"].get("revision"), "conf_revision": conf.get("revision"),
           "bddl_override": (conf.get("simulator") or {}).get("task_bddl_override"),
           "init_override": (conf.get("simulator") or {}).get("initial_state_override"),
           "expected_initial_sha": conf.get("expected_initial_observation_sha256"),
           "transit_command_cap_m": conf.get("transit_command_cap_m")}

    # ---------------- trace ----------------
    acts = []
    other = []
    for r in jl(trial + "/trace.jsonl"):
        if r["event"] == "action":
            ev = r.get("evaluator") or {}
            col = (ev.get("collision") or {})
            cnt = col.get("counts") or {}
            dec = r.get("decision") or {}
            acts.append({
                "step": r["step"], "t": r["online_wall_s"], "grip": r["action"][6],
                "dec_lat": r["decision_latency_s"], "sim": r["simulator_step_wall_s"],
                "fb": r["feedback_wall_s"], "rec": r["recording_submit_wall_s"],
                "guard": (r.get("control_timing") or {}).get("robot_guard_wall_s", 0.0),
                "api": dec.get("api_calls") or [], "api_lat": dec.get("api_latency_s") or 0.0,
                "prim": dec.get("primitive"), "phase": dec.get("phase"),
                "raw": bool(ev.get("raw_success")),
                "forb": cnt.get("forbidden_contact_points", 0),
                "cls": {k[7:]: v for k, v in cnt.items() if k.startswith("points_")},
                "gap": (r["after_state"][6] - r["after_state"][7]) if len(r.get("after_state", [])) >= 8 else None,
                "trans": (r.get("progress") or {}).get("translation_m"),
            })
        else:
            other.append({k: v for k, v in r.items() if k not in ("action",)})
    out["trace_other_events"] = [{"event": o["event"], "step": o["step"], "online_wall_s": o.get("online_wall_s"),
                                  **{k: o[k] for k in ("decision_latency_s", "action_withheld", "reason", "withheld_decisions", "hold_index", "raw_success") if k in o}}
                                 for o in other if o["event"] != "evaluator_same_gripper_hold"]
    holds = [o for o in other if o["event"] == "evaluator_same_gripper_hold"]
    out["hold_rows"] = len(holds)
    out["hold_raw_sequence"] = [bool(h.get("raw_success")) for h in holds]
    n = len(acts)
    out["actions_trace"] = n
    out["actions_result"] = res.get("steps")
    term_rows = [o for o in other if o["event"] in ("policy_terminal", "operator_stop", "error")]
    out["end_event_trace"] = term_rows[-1]["event"] if term_rows else None
    out["online_wall_s_trace_end"] = term_rows[-1]["online_wall_s"] if term_rows else None
    out["online_wall_s_result"] = res.get("online_wall_s")
    out["status"] = res.get("status")
    out["terminal_claim_kind"] = (res.get("terminal_claim") or {}).get("kind")
    out["terminal_claim_reason"] = (res.get("terminal_claim") or {}).get("reason")
    out["error"] = res.get("error")
    # first raw
    fr_rows = [o for o in other if o["event"] == "raw_success_first_reached"]
    out["first_raw_trace_row"] = ({"step": fr_rows[0]["step"], "online_wall_s": fr_rows[0]["online_wall_s"]} if fr_rows else None)
    first_true = next((a for a in acts if a["raw"]), None)
    out["first_raw_from_action_rows"] = ({"step": first_true["step"], "online_wall_s_action_row": first_true["t"]} if first_true else None)
    out["first_raw_result"] = res.get("first_raw_success")
    # raw timeline: intervals of raw true
    iv = []
    cur = None
    for a in acts:
        if a["raw"] and cur is None:
            cur = [a["step"], a["step"]]
        elif a["raw"]:
            cur[1] = a["step"]
        elif cur is not None:
            iv.append(cur); cur = None
    if cur is not None:
        iv.append(cur)
    out["raw_true_step_intervals"] = iv
    out["raw_true_at_last_action"] = acts[-1]["raw"] if acts else None
    out["actions_after_first_raw"] = (n - first_true["step"]) if first_true else None
    out["seconds_after_first_raw"] = (out["online_wall_s_result"] - fr_rows[0]["online_wall_s"]) if fr_rows else None

    # gripper command edges
    closes = opens = 0
    prev = None
    close_steps = []
    for a in acts:
        g = 1 if a["grip"] > 0 else -1
        if prev is not None and g != prev:
            if g > 0:
                closes += 1; close_steps.append(a["step"])
            else:
                opens += 1
        prev = g
    out["gripper_close_edges"] = closes
    out["gripper_open_edges"] = opens
    out["gripper_close_edge_steps"] = close_steps
    out["grasp_attempts_agent_stats"] = res["agent_stats"].get("grasp_attempts")

    # timing sums from trace
    s_sim = sum(a["sim"] for a in acts); s_guard = sum(a["guard"] for a in acts)
    s_dec = sum(a["dec_lat"] for a in acts); s_fb = sum(a["fb"] for a in acts); s_rec = sum(a["rec"] for a in acts)
    s_api_trace = sum(a["api_lat"] for a in acts)
    out["trace_sum"] = {"simulator_step_s": s_sim, "robot_guard_s": s_guard, "decision_s_action_rows": s_dec,
                        "feedback_s": s_fb, "recording_submit_s": s_rec, "api_latency_s_action_rows": s_api_trace}
    prim = collections.Counter(a["prim"] for a in acts)
    out["actions_by_primitive"] = dict(prim)

    # contact episodes: runs of consecutive actions whose cumulative forbidden counter increased
    def episodes(series):
        ep = 0; inrun = False; prevv = 0; steps_with = 0; first = None; runs = []
        start = None
        for st, v in series:
            d = v - prevv
            if d > 0:
                steps_with += 1
                if not inrun:
                    ep += 1; inrun = True; start = st
                    if first is None:
                        first = st
                last = st
                acc = (acc + d) if 'acc' in dir() and inrun and start != st else d
            else:
                if inrun:
                    runs.append(start)
                inrun = False
            prevv = v
        return ep, steps_with, first
    out["forbidden_points_last_action_row"] = acts[-1]["forb"] if acts else None
    ep, sw, first = episodes([(a["step"], a["forb"]) for a in acts])
    out["forbidden_contact_episodes"] = ep
    out["forbidden_contact_actions"] = sw
    out["forbidden_first_step"] = first
    # explicit run list (start step, end step, samples)
    runs = []
    prevv = 0; curr = None
    for a in acts:
        d = a["forb"] - prevv
        if d > 0:
            if curr is None:
                curr = [a["step"], a["step"], d]
            else:
                curr[1] = a["step"]; curr[2] += d
        elif curr is not None:
            runs.append(curr); curr = None
        prevv = a["forb"]
    if curr is not None:
        runs.append(curr)
    out["forbidden_contact_runs"] = runs
    # same with a gap tolerance of 5 actions (merge runs separated by <=5 quiet actions)
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= 6:
            merged[-1][1] = r[1]; merged[-1][2] += r[2]
        else:
            merged.append(list(r))
    out["forbidden_contact_runs_merged_gap5"] = merged

    # ---------------- terminal evaluator status ----------------
    if tes:
        col = tes.get("collision") or {}
        cnt = col.get("counts") or {}
        out["terminal_eval"] = {"libero_success": tes.get("libero_success"), "success": tes.get("success"),
                                "collision_free_success": tes.get("collision_free_success"), "steps": tes.get("steps"),
                                "task_id": tes.get("task_id"), "forbidden_contact_points": cnt.get("forbidden_contact_points"),
                                "forbidden_classes": col.get("forbidden_classes"), "allowed_classes": col.get("allowed_classes"),
                                "points_by_class": {k[7:]: v for k, v in cnt.items() if k.startswith("points_")},
                                "physics_substeps": cnt.get("physics_substeps"), "checks": cnt.get("checks"),
                                "bddl_sha256": tes.get("bddl_sha256"), "initial_state_sha256": tes.get("initial_state_override_sha256")}
        forb = set(col.get("forbidden_classes") or [])
        pairs = []
        by_owner = collections.Counter()
        for cls, lst in (col.get("pairs_by_class") or {}).items():
            if cls not in forb:
                continue
            for p in lst:
                pairs.append({"class": cls, "pair": p["pair"], "points": p["points"], "first_action_index": p.get("first_action_index")})
                key = cls + " | " + " ~ ".join(sorted(owner(x) for x in p["pair"]))
                by_owner[key] += p["points"]
        out["forbidden_pairs"] = sorted(pairs, key=lambda p: -p["points"])
        out["forbidden_points_by_class_and_owner_pair"] = dict(by_owner)
        out["forbidden_pairs_points_total"] = sum(p["points"] for p in pairs)

    # ---------------- truth ----------------
    def truth_rec(t):
        if not isinstance(t, dict):
            return None
        return {"available": t.get("available", True), "state": t.get("state"), "steps": t.get("steps"),
                "raw_conjunction": t.get("raw_conjunction"), "strict_conjunction": t.get("strict_conjunction"),
                "check_success": t.get("check_success"), "libero_success_status": t.get("libero_success_status"),
                "contact_record_detected": t.get("contact_record_detected"),
                "atoms": [atom_record(a) for a in (t.get("atoms") or [])]}
    out["truth_terminal"] = truth_rec(tt)
    out["truth_after_hold"] = truth_rec(th)

    # flags: as stored and as recomputed with the runner rule (runner.py:319-324)
    stored = {k: res.get(k) for k in ("raw_success_at_terminal", "strict_success_at_terminal",
                                      "raw_success_after_same_gripper_hold", "strict_success_after_same_gripper_hold",
                                      "strict_success", "completion_time_eligible", "completion_wall_s", "same_gripper_hold_steps",
                                      "evaluation_hold_wall_s")}
    out["flags_result_json"] = stored
    raw_at_terminal = bool(tes and (tes.get("libero_success", tes.get("success", False))))
    strict_terminal = isinstance(tt, dict) and tt.get("strict_conjunction") is True
    strict_hold = isinstance(th, dict) and th.get("strict_conjunction") is True
    raw_hold = isinstance(th, dict) and th.get("check_success") is True
    combined = (res.get("status") == "finish") and raw_at_terminal and strict_terminal and raw_hold and strict_hold
    out["flags_recomputed"] = {"raw_at_terminal": raw_at_terminal, "strict_at_terminal": strict_terminal,
                               "raw_after_hold": raw_hold, "strict_after_hold": strict_hold, "combined": bool(combined)}
    out["flags_match_result_json"] = (raw_at_terminal == stored["raw_success_at_terminal"]
                                      and strict_terminal == stored["strict_success_at_terminal"]
                                      and raw_hold == stored["raw_success_after_same_gripper_hold"]
                                      and strict_hold == stored["strict_success_after_same_gripper_hold"]
                                      and bool(combined) == stored["strict_success"])
    out["summary_equals_result_on_flags"] = all(summ.get(k) == res.get(k) for k in stored) if summ else None

    # ---------------- harness events ----------------
    ev = list(jl(trial + "/foundation_vision_harness_V3/events.jsonl"))
    reqs = [e for e in ev if e["event"] == "model_request"]
    plans = [e for e in ev if e["event"] == "model_plan"]
    tools = [e for e in ev if e["event"] == "tool_result"]
    # per-call rows; join request files by ordinal
    resp_files = {int(os.path.basename(p).split("-")[0]): p for p in glob.glob(trial + "/requests/*.response.json")}
    stream_files = {int(os.path.basename(p).split("-")[0]): p for p in glob.glob(trial + "/requests/*.stream.json")}
    out["request_files"] = {"response": len(resp_files), "stream": len(stream_files),
                            "request": len(glob.glob(trial + "/requests/*.request.json")),
                            "result": len(glob.glob(trial + "/requests/*.result.json"))}
    calls = []
    for i, rq in enumerate(reqs):
        o = rq["ordinal"]
        plan = plans[i]["answer"] if i < len(plans) else None
        row = {"ordinal": o, "step": rq["step"], "online_s_done": rq["online_s"], "latency_s": rq["latency_s"],
               "status_http": rq["status"], "kind": rq.get("kind")}
        if plan is not None:
            row["type"] = plan.get("status")
            row["n_segments"] = len(plan.get("segments") or [])
            row["n_candidates"] = sum(len(s.get("candidates") or []) for s in plan.get("segments") or [])
            row["n_measurements"] = len(plan.get("measurements") or [])
            om = plan.get("obstacle_map")
            row["obstacle_map"] = (None if om is None else {"boxes": len(om.get("avoid_boxes") or []), "clearance_m": om.get("clearance_m")})
            row["plan_step"] = plans[i]["step"]
        rp = load(resp_files[o]) if o in resp_files else None
        if rp:
            u = rp.get("usage") or {}
            row["input_tokens"] = u.get("input_tokens")
            row["cached_tokens"] = (u.get("input_tokens_details") or {}).get("cached_tokens")
            row["output_tokens"] = u.get("output_tokens")
            row["reasoning_tokens"] = (u.get("output_tokens_details") or {}).get("reasoning_tokens")
            row["created_at"] = rp.get("created_at"); row["completed_at"] = rp.get("completed_at")
            row["resp_status"] = rp.get("status"); row["resp_model"] = rp.get("model")
            row["effort"] = (rp.get("reasoning") or {}).get("effort")
            row["service_tier"] = rp.get("service_tier")
        st = load(stream_files[o]) if o in stream_files else None
        if st:
            for k in ("started_at", "elapsed_s", "headers_received_s", "first_event_s", "last_event_s",
                      "first_visible_output_s", "last_visible_output_s", "completion_s", "visible_characters",
                      "visible_delta_events", "http_status", "phase"):
                row["st_" + k] = st.get(k)
        calls.append(row)
    out["calls"] = calls
    out["calls_total"] = len(calls)
    out["calls_by_type"] = dict(collections.Counter(c.get("type") for c in calls))
    lat = [c["latency_s"] for c in calls]
    out["model_s_sum_events"] = sum(lat)
    out["model_s_agent_stats"] = res["agent_stats"]["timing"].get("model_s")
    out["vision_tool_s_agent_stats"] = res["agent_stats"]["timing"].get("vision_tool_s")
    out["robot_guard_s_agent_stats"] = res["agent_stats"]["timing"].get("robot_guard_s")
    out["latency_mean_s"] = mean(lat); out["latency_median_s"] = med(lat)
    out["latency_min_s"] = min(lat) if lat else None; out["latency_max_s"] = max(lat) if lat else None
    for k in ("input_tokens", "output_tokens", "reasoning_tokens"):
        vals = [c.get(k) for c in calls if c.get(k) is not None]
        out[k + "_sum"] = sum(vals); out[k + "_calls_with_usage"] = len(vals)
    out["visible_tokens_sum"] = out["output_tokens_sum"] - out["reasoning_tokens_sum"]
    bs = (res.get("client_stats") or {}).get("budget_snapshot") or {}
    out["budget_snapshot_tokens"] = {k: bs.get(k) for k in ("api_calls", "input_tokens", "output_tokens", "reasoning_tokens", "cached_input_tokens")}
    # stream-based speed
    def ssum(f):
        return sum(f(c) for c in calls if c.get("st_completion_s") is not None and c.get("output_tokens") is not None)
    gen = ssum(lambda c: c["st_completion_s"] - c["st_first_event_s"])
    viswin = sum((c["st_last_visible_output_s"] - c["st_first_visible_output_s"]) for c in calls
                 if c.get("st_first_visible_output_s") is not None and c.get("st_last_visible_output_s") is not None)
    pre = sum((c["st_first_visible_output_s"] - c["st_first_event_s"]) for c in calls
              if c.get("st_first_visible_output_s") is not None)
    hdr = ssum(lambda c: c["st_headers_received_s"])
    out["stream"] = {"sum_elapsed_s": ssum(lambda c: c["st_elapsed_s"]), "sum_headers_wait_s": hdr,
                     "sum_generation_window_s": gen, "sum_pre_visible_s": pre, "sum_visible_window_s": viswin,
                     "output_tokens_per_s_generation": (out["output_tokens_sum"] / gen) if gen else None,
                     "visible_tokens_per_s_visible_window": (out["visible_tokens_sum"] / viswin) if viswin else None,
                     "reasoning_tokens_per_s_pre_visible": (out["reasoning_tokens_sum"] / pre) if pre else None,
                     "visible_tokens_per_s_whole_call": (out["visible_tokens_sum"] / out["model_s_sum_events"]) if lat else None,
                     "output_tokens_per_s_whole_call": (out["output_tokens_sum"] / out["model_s_sum_events"]) if lat else None}
    out["reasoning_tokens_per_call_mean"] = out["reasoning_tokens_sum"] / len(calls) if calls else None
    out["output_tokens_per_call_mean"] = out["output_tokens_sum"] / len(calls) if calls else None
    out["input_tokens_per_call_mean"] = out["input_tokens_sum"] / len(calls) if calls else None
    out["first_call_started_at"] = calls[0].get("st_started_at") if calls else None
    out["last_call_started_at"] = calls[-1].get("st_started_at") if calls else None

    # measure tools
    pts = collections.Counter(); st_c = collections.Counter(); tool_elapsed = 0.0; n_results = 0
    for t in tools:
        r = t["result"]
        tool_elapsed += r.get("elapsed_s") or 0.0
        for x in r.get("results") or []:
            n_results += 1
            pts[x.get("kind")] += 1
            st_c[x.get("status")] += 1
    out["measure"] = {"measure_calls": out["calls_by_type"].get("measure", 0), "tool_results": len(tools),
                      "measurements_requested": sum(c.get("n_measurements") or 0 for c in calls),
                      "measurement_results": n_results, "by_kind": dict(pts), "by_status": dict(st_c),
                      "tool_elapsed_s_sum": tool_elapsed,
                      "vision_tools_stats": {k: (res["agent_stats"].get("vision_tools") or {}).get(k)
                                             for k in ("calls", "requests", "depth_backend_calls", "segment_backend_calls", "elapsed_s", "backend_errors", "unavailable_results")}}

    # segments
    act_ev = [e for e in ev if e["event"] == "candidate_activated"]
    res_ev = [e for e in ev if e["event"] in ("segment_result", "candidate_failed")]
    segs = []
    # pair sequentially: each activation is followed by exactly one result (segment_result or candidate_failed)
    seq = [e for e in ev if e["event"] in ("candidate_activated", "segment_result", "candidate_failed")]
    pending = None
    unpaired = 0
    for e in seq:
        if e["event"] == "candidate_activated":
            if pending is not None:
                unpaired += 1
            pending = e
        else:
            a = pending; pending = None
            o = e["outcome"]; evd = o.get("evidence") or {}
            s0 = (evd.get("segments") or [{}])[0]
            routing = s0.get("routing")
            rt = s0.get("route_tracking") or {}
            resolved = (a or {}).get("resolved") or {}
            segs.append({"event": e["event"], "act_step": (a or {}).get("step"), "end_step": e["step"],
                         "end_online_s": e["online_s"], "act_online_s": (a or {}).get("online_s"),
                         "segment_id": e["segment"].get("id"), "object": e["segment"].get("object"),
                         "checkpoint": e["segment"].get("checkpoint"),
                         "candidate": (a or {}).get("candidate"), "n_candidates": len(e["segment"].get("candidates") or []),
                         "skill": resolved.get("skill"), "profile": resolved.get("profile"), "gripper": resolved.get("gripper"),
                         "max_steps": resolved.get("max_steps"),
                         "xyz": resolved.get("xyz_m"),
                         "status": o.get("status"), "reason": o.get("reason"), "actions": o.get("actions"),
                         "detail": evd.get("detail"), "budget_steps": evd.get("budget_steps"),
                         "position_error_m": evd.get("position_error_m"), "orientation_error_rad": evd.get("orientation_error_rad"),
                         "entry_xyz": (s0.get("entry_pose_wxyz") or [None] * 3)[:3],
                         "last_xyz": (s0.get("last_pose_wxyz") or evd.get("measured_pose_wxyz") or [None] * 3)[:3],
                         "map_revision": (a or {}).get("obstacle_map_revision"),
                         "routing": None if routing is None else {
                             "grid_spacing_m": (routing.get("grid") or {}).get("spacing_m"), "grid_size": (routing.get("grid") or {}).get("size"),
                             "obstacle_count": routing.get("obstacle_count"), "intersecting_box_count": routing.get("intersecting_box_count"),
                             "clearance_m": routing.get("clearance_m"), "straight_path_valid": routing.get("straight_path_valid"),
                             "planner_calls": (routing.get("planner") or {}).get("calls"),
                             "settled": (routing.get("planner") or {}).get("settled_vertex_count"),
                             "planning_s": routing.get("planning_s"), "path_length_m": routing.get("path_length_m"),
                             "path_points": len(routing.get("path_xyz_m") or []),
                             "status": routing.get("status"), "reason": routing.get("reason"),
                             "map_revision": routing.get("map_revision"), "geometry_source": routing.get("geometry_source"),
                             "expanded_boxes": routing.get("expanded_boxes"), "center_xyz_m": routing.get("center_xyz_m")},
                         "route_tracking_status": rt.get("status"), "rt_reason": rt.get("reason"),
                         "rt_progress_m": rt.get("progress_m"), "rt_path_length_m": rt.get("path_length_m"),
                         "rt_endpoint_distance_m": rt.get("endpoint_distance_m"), "rt_shortened": rt.get("shortened_for_validity")})
    out["segments"] = segs
    out["segments_unpaired_activations"] = unpaired + (1 if pending is not None else 0)
    out["pending_activation_at_end"] = (None if pending is None else {"step": pending["step"], "skill": pending["resolved"].get("skill"),
                                                                       "profile": pending["resolved"].get("profile")})

    def cat(s):
        if s["skill"] == "set_gripper":
            return "gripper"
        if s["skill"] == "move_to_pose":
            return "transit_motion" if s["profile"] == "transit" else "contact_motion"
        return "other"
    by_prof_act = collections.Counter(); by_prof_seg = collections.Counter()
    for s in segs:
        by_prof_act[cat(s)] += s["actions"] or 0
        by_prof_seg[cat(s)] += 1
    out["actions_by_profile"] = dict(by_prof_act)
    out["segments_by_profile"] = dict(by_prof_seg)
    out["segment_actions_sum"] = sum(by_prof_act.values())
    out["actions_unattributed"] = n - out["segment_actions_sum"]
    # interrupted
    inter = collections.Counter()
    for s in segs:
        if s["status"] != "succeeded":
            inter[(cat(s), s["reason"], s["detail"] or s["rt_reason"] or "")] += 1
    out["interrupted_fragments"] = [{"category": k[0], "reason": k[1], "detail": k[2], "count": v} for k, v in sorted(inter.items())]
    out["interrupted_total"] = sum(inter.values())
    out["interrupted_by_reason"] = dict(collections.Counter(s["reason"] for s in segs if s["status"] != "succeeded"))
    # transit obstacle boxes and route refusals
    tr = [s for s in segs if s["skill"] == "move_to_pose" and s["profile"] == "transit"]
    oc = [s["routing"]["obstacle_count"] for s in tr if s["routing"] is not None and s["routing"]["obstacle_count"] is not None]
    out["transit"] = {"segments": len(tr), "with_routing_record": len(oc),
                      "obstacle_boxes_min": min(oc) if oc else None, "obstacle_boxes_median": med(oc), "obstacle_boxes_max": max(oc) if oc else None,
                      "obstacle_boxes_hist": dict(collections.Counter(oc)),
                      "transits_with_zero_boxes": sum(1 for x in oc if x == 0),
                      "straight_path_valid_true": sum(1 for s in tr if s["routing"] and s["routing"]["straight_path_valid"] is True),
                      "straight_path_valid_false": sum(1 for s in tr if s["routing"] and s["routing"]["straight_path_valid"] is False),
                      "planner_calls_sum": sum((s["routing"]["planner_calls"] or 0) for s in tr if s["routing"]),
                      "planning_s_sum": sum((s["routing"]["planning_s"] or 0.0) for s in tr if s["routing"]),
                      "grid_spacings": dict(collections.Counter(str(s["routing"]["grid_spacing_m"]) for s in tr if s["routing"])),
                      "clearances": dict(collections.Counter(str(s["routing"]["clearance_m"]) for s in tr if s["routing"])),
                      "max_steps_values": dict(collections.Counter(str(s["max_steps"]) for s in tr)),
                      "route_refusals": [{"step": s["end_step"], "kind": ("start_refused" if s["event"] == "candidate_failed" else "in_flight"),
                                          "detail": s["detail"], "actions": s["actions"], "boxes": (s["routing"] or {}).get("obstacle_count"),
                                          "intersecting": (s["routing"] or {}).get("intersecting_box_count")}
                                         for s in tr if s["reason"] == "route_unavailable"]}
    out["transit"]["route_refusals_total"] = len(out["transit"]["route_refusals"])
    hand = collections.Counter(e.get("reason") for e in ev if e["event"] == "handoff")
    out["handoffs"] = dict(hand)
    # obstacle map revisions supplied by model
    maps = [c.get("obstacle_map") for c in calls if c.get("obstacle_map") is not None]
    out["obstacle_maps_supplied"] = len(maps)
    out["obstacle_map_box_counts_supplied"] = [m["boxes"] for m in maps]
    out["obstacle_map_clearances_supplied"] = [m["clearance_m"] for m in maps]

    # ---------------- per-action non-model time ----------------
    online = out["online_wall_s_result"]
    model_s = out["model_s_sum_events"]
    vis_s = out["vision_tool_s_agent_stats"] or 0.0
    out["time_budget"] = {
        "online_s": online, "model_s": model_s, "model_share": model_s / online if online else None,
        "vision_tool_s": vis_s, "simulator_step_s": s_sim, "robot_guard_s": s_guard,
        "feedback_s": s_fb, "recording_submit_s": s_rec,
        "decision_s_all": (res["performance"]["timings"].get("decision") or {}).get("total_s"),
        "trace_write_s": (res["performance"]["timings"].get("trace_write") or {}).get("total_s"),
        "status_write_s": (res["performance"]["timings"].get("status_write") or {}).get("total_s"),
        "other_online_s": res["performance"].get("other_online_wall_s"),
        "non_model_s": online - model_s,
        "non_model_non_vision_s": online - model_s - vis_s,
        "residual_other_s": online - model_s - vis_s - s_sim - s_guard,
        "per_action": {"simulator_step_s": s_sim / n if n else None, "robot_guard_s": s_guard / n if n else None,
                       "other_s": (online - model_s - vis_s - s_sim - s_guard) / n if n else None,
                       "non_model_s": (online - model_s) / n if n else None,
                       "non_model_non_vision_s": (online - model_s - vis_s) / n if n else None},
        "sim_step_median_s": med([a["sim"] for a in acts]), "guard_median_s": med([a["guard"] for a in acts if a["guard"] > 0]),
    }
    out["robot_guard_stats"] = res["agent_stats"].get("robot_guard")
    out["video"] = {k: (res.get("video") or {}).get(k) for k in ("asynchronous", "dropped_events", "rendered_events", "sampled_events")}
    out["video_time_subtracted"] = res.get("video_time_subtracted")
    return out


def main():
    allr = {}
    for nm in NAMES:
        allr[nm] = extract(nm)
    with open(OUT, "w") as f:
        json.dump(allr, f, indent=1)
    print("wrote", OUT, os.path.getsize(OUT), "bytes")


if __name__ == "__main__":
    main()
