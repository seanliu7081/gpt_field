"""Independent extraction for the H1 T04 reference run (agent_speedup_v2 obstacle harness, transit 100 mm).
Streams trial/trace.jsonl (308 MB) row by row; never prints image payloads."""
import glob, json, os, collections, statistics
H = "/workspace/gpt_field/runs/agent_speedup_v2_uc71_can_obstacle_transit100_t04_20261103_001"
OUT = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_h1.json"

def load(p):
    with open(p) as f:
        return json.load(f)

acts = []; execd = []; fb = []; other = []
last_status = None
with open(H + "/trial/trace.jsonl") as f:
    for line in f:
        r = json.loads(line)
        e = r["event"]
        if e == "action":
            d = r["diagnostics"]
            acts.append({"step": r["step"], "grip": r["action"][6], "dec_lat": r["decision_latency_s"],
                         "api_calls": [{k: c.get(k) for k in ("kind", "ordinal", "status", "latency_s", "step")} for c in (d.get("api_calls") or [])],
                         "api_latency_s": d.get("api_latency_s"), "macro": d.get("macro"), "primitive": d.get("primitive"),
                         "routing_type": ((d.get("routing") or {}).get("params") or {}).get("type"),
                         "obstacle_map_in_plan": ((d.get("routing") or {}).get("params") or {}).get("obstacle_map") is not None})
        elif e == "executed":
            ss = r.get("sim_status") or {}
            col = ss.get("collision") or {}
            cnt = col.get("counts") or {}
            execd.append({"step": r["step"], "success": bool(r.get("success")), "libero_success": ss.get("libero_success"),
                          "forb": cnt.get("forbidden_contact_points", 0),
                          "cls": {k[7:]: v for k, v in cnt.items() if k.startswith("points_")}})
            last_status = ss
        elif e == "feedback":
            pf = (r["feedback"] or {}).get("primitive_feedback") or {}
            fr = pf.get("fragment") or {}
            idx = fr.get("current_segment_index")
            segs = fr.get("segments") or []
            cur = segs[idx] if (idx is not None and idx < len(segs)) else {}
            req = cur.get("request") or {}
            row = {"step": r["step"], "primitive": r["feedback"].get("primitive"), "frag_status": fr.get("status"), "frag_reason": fr.get("reason"),
                   "done": pf.get("done"), "executed_steps": fr.get("executed_steps"), "seg_index": idx, "skill": req.get("skill") or cur.get("skill"),
                   "profile": req.get("profile"), "gripper_req": req.get("gripper"), "handoff_kind": fr.get("handoff_kind"),
                   "detail": fr.get("detail")}
            if fr.get("status") in ("succeeded", "failed") or pf.get("done"):
                row["segments"] = [{"index": s.get("index"), "skill": s.get("skill"), "profile": (s.get("request") or {}).get("profile"),
                                    "status": s.get("status"), "reason": s.get("reason"), "actions": s.get("actions"),
                                    "max_steps": (s.get("request") or {}).get("max_steps"),
                                    "obstacle_count": (s.get("routing") or {}).get("obstacle_count"),
                                    "straight_path_valid": (s.get("routing") or {}).get("straight_path_valid"),
                                    "planner_calls": ((s.get("routing") or {}).get("planner") or {}).get("calls"),
                                    "planning_s": (s.get("routing") or {}).get("planning_s"),
                                    "grid_spacing_m": ((s.get("routing") or {}).get("grid") or {}).get("spacing_m"),
                                    "clearance_m": (s.get("routing") or {}).get("clearance_m"),
                                    "routing_status": (s.get("routing") or {}).get("status"),
                                    "routing_reason": (s.get("routing") or {}).get("reason"),
                                    "rt_status": (s.get("route_tracking") or {}).get("status")} for s in segs]
            fb.append(row)
        else:
            other.append({k: (v if not isinstance(v, (dict, list)) else None) for k, v in r.items()})

out = {"run": H}
n = len(acts)
out["actions"] = n
out["executed_rows"] = len(execd)
first_succ = next((x for x in execd if x["success"]), None)
out["first_raw_success_step_index"] = first_succ["step"] if first_succ else None        # 0-based action index
out["first_raw_success_action_ordinal"] = (first_succ["step"] + 1) if first_succ else None
out["success_at_last_executed"] = execd[-1]["success"]
out["raw_true_rows"] = sum(1 for x in execd if x["success"])
out["decision_latency_sum_s"] = sum(a["dec_lat"] for a in acts)
calls = [c for a in acts for c in a["api_calls"]]
out["execution_calls_from_trace"] = len(calls)
out["execution_call_latency_sum_s"] = sum(c["latency_s"] or 0 for c in calls)
out["execution_call_latencies_s"] = [c["latency_s"] for c in calls]
out["execution_call_steps"] = [a["step"] for a in acts for c in a["api_calls"]]
out["call_types"] = dict(collections.Counter(a["routing_type"] for a in acts if a["api_calls"]))
out["actions_by_macro"] = dict(collections.Counter(a["macro"] for a in acts))
# gripper edges
closes = opens = 0; prev = None; close_steps = []
for a in acts:
    g = 1 if a["grip"] > 0 else -1
    if prev is not None and g != prev:
        if g > 0:
            closes += 1; close_steps.append(a["step"])
        else:
            opens += 1
    prev = g
out["gripper_close_edges"] = closes; out["gripper_open_edges"] = opens; out["gripper_close_edge_steps"] = close_steps
out["gripper_closed_at_end"] = acts[-1]["grip"] > 0
# contacts
out["forbidden_points_final"] = execd[-1]["forb"]
out["points_by_class_final"] = execd[-1]["cls"]
runs = []; prevv = 0; cur = None
for x in execd:
    d = x["forb"] - prevv
    if d > 0:
        if cur is None:
            cur = [x["step"], x["step"], d]
        else:
            cur[1] = x["step"]; cur[2] += d
    elif cur is not None:
        runs.append(cur); cur = None
    prevv = x["forb"]
if cur is not None:
    runs.append(cur)
merged = []
for r in runs:
    if merged and r[0] - merged[-1][1] <= 6:
        merged[-1][1] = r[1]; merged[-1][2] += r[2]
    else:
        merged.append(list(r))
out["forbidden_contact_runs"] = runs
out["forbidden_contact_runs_merged_gap5"] = merged
col = (last_status or {}).get("collision") or {}
forb = set(col.get("forbidden_classes") or [])
pairs = collections.Counter()
for cls, lst in (col.get("pairs_by_class") or {}).items():
    if cls in forb:
        for p in lst:
            pairs[cls + " | " + " ~ ".join(sorted(x.split(":")[0] for x in p["pair"]))] += p["points"]
out["forbidden_points_by_class_and_owner_pair"] = dict(pairs)
# profile per action
def cat(row):
    if row["skill"] == "set_gripper":
        return "gripper"
    if row["skill"] in ("move_to_pose", "approach", "retreat", "move_relative"):
        return "transit_motion" if row["profile"] == "transit" else ("contact_motion" if row["profile"] == "contact" else "motion_profile_" + str(row["profile"]))
    return "other:" + str(row["skill"]) + ":" + str(row["primitive"])
out["actions_by_profile"] = dict(collections.Counter(cat(r) for r in fb))
out["actions_by_skill_profile"] = {str(k): v for k, v in collections.Counter((r["skill"], r["profile"]) for r in fb).items()}
# fragments: terminal feedback rows
frs = [r for r in fb if r.get("segments") is not None and r["frag_status"] in ("succeeded", "failed")]
out["fragments_terminal_rows"] = len(frs)
out["fragment_outcomes"] = {str(k): v for k, v in collections.Counter((r["frag_status"], r["frag_reason"]) for r in frs).items()}
segs_all = []
for r in frs:
    for s in r["segments"]:
        segs_all.append(dict(s, frag_step=r["step"]))
out["segments_total"] = len(segs_all)
out["segment_outcomes"] = {str(k): v for k, v in collections.Counter((s["skill"], s["profile"], s["status"], s["reason"]) for s in segs_all).items()}
tr = [s for s in segs_all if s["profile"] == "transit" and s["skill"] != "set_gripper"]
oc = [s["obstacle_count"] for s in tr if s["obstacle_count"] is not None]
out["transit"] = {"segments": len(tr), "with_routing": len(oc), "boxes_min": min(oc) if oc else None,
                  "boxes_median": statistics.median(oc) if oc else None, "boxes_max": max(oc) if oc else None,
                  "hist": dict(collections.Counter(oc)), "straight_true": sum(1 for s in tr if s["straight_path_valid"] is True),
                  "straight_false": sum(1 for s in tr if s["straight_path_valid"] is False),
                  "planner_calls": sum(s["planner_calls"] or 0 for s in tr), "planning_s": sum(s["planning_s"] or 0 for s in tr),
                  "grid": dict(collections.Counter(str(s["grid_spacing_m"]) for s in tr)), "clearance": dict(collections.Counter(str(s["clearance_m"]) for s in tr)),
                  "routing_status": dict(collections.Counter(str(s["routing_status"]) + "/" + str(s["routing_reason"]) for s in tr)),
                  "max_steps": dict(collections.Counter(str(s["max_steps"]) for s in tr))}
out["other_trace_events"] = other[:12]

# ---- summary / timing as stored by H1 (not re-derivable from the trace: rows carry no wall stamps)
s = load(H + "/trial/summary.json")
out["summary_stored"] = {k: s.get(k) for k in ("status", "steps", "api_calls", "control_elapsed_s", "control_without_video_s", "elapsed_s",
                                                "startup_to_initial_observation_s", "libero_success", "task_success", "v2_success",
                                                "completion_time_eligible", "gripper_close_actions", "gripper_open_actions", "path_length_m",
                                                "timing_components", "physical_truth", "v2_success_rule", "seed", "task_key")}
out["summary_budget"] = {k: (s.get("budget") or {}).get(k) for k in ("api_calls", "input_tokens", "output_tokens", "reasoning_tokens", "cached_input_tokens", "elapsed_s")}
tc = s.get("timing_components") or {}
out["recomputed_control_without_video_s"] = s["control_elapsed_s"] - tc.get("video_render_s", 0.0)
out["sum_components_without_video_s"] = sum(tc.get(k, 0.0) for k in ("decision_s", "simulator_step_s", "observe_transition_s", "run_state_s"))
# events wall clock
ev_last = None; ev_first_success = None; n_ev = 0
with open(H + "/trial/episode.events.jsonl") as f:
    for line in f:
        r = json.loads(line); n_ev += 1
        slim = {k: r.get(k) for k in ("event", "step", "wall_elapsed_s", "video_time_s", "success", "status", "model_calls")}
        if slim["success"] and ev_first_success is None:
            ev_first_success = slim
        ev_last = slim
out["events_rows"] = n_ev; out["events_first_success_row"] = ev_first_success; out["events_last_row"] = ev_last

# ---- request files (execution stage and review/plan stage)
def reqs(dirp):
    rows = []
    for p in sorted(glob.glob(dirp + "/*.response.json")):
        o = int(os.path.basename(p).split("-")[0])
        rp = load(p); u = rp.get("usage") or {}
        sp = p.replace(".response.json", ".stream.json")
        st = load(sp) if os.path.isfile(sp) else {}
        rs = p.replace(".response.json", ".result.json")
        rr = load(rs) if os.path.isfile(rs) else {}
        rows.append({"ordinal": o, "input_tokens": u.get("input_tokens"), "cached_tokens": (u.get("input_tokens_details") or {}).get("cached_tokens"),
                     "output_tokens": u.get("output_tokens"),
                     "reasoning_tokens": (u.get("output_tokens_details") or {}).get("reasoning_tokens"),
                     "effort": (rp.get("reasoning") or {}).get("effort"), "model": rp.get("model"),
                     "request_kind": rr.get("request_kind"), "result_status": rr.get("status"),
                     **{"st_" + k: st.get(k) for k in ("started_at", "elapsed_s", "headers_received_s", "first_event_s", "first_visible_output_s", "last_visible_output_s", "completion_s", "visible_characters")}})
    return rows
out["execution_requests"] = reqs(H + "/trial/requests")
out["review_requests"] = reqs(H + "/review/requests")
for key in ("execution_requests", "review_requests"):
    rows = out[key]
    out[key + "_summary"] = {"n": len(rows), "elapsed_sum_s": sum(r["st_elapsed_s"] or 0 for r in rows),
                             "input_tokens": sum(r["input_tokens"] or 0 for r in rows), "output_tokens": sum(r["output_tokens"] or 0 for r in rows),
                             "reasoning_tokens": sum(r["reasoning_tokens"] or 0 for r in rows),
                             "kinds": dict(collections.Counter(r["request_kind"] for r in rows))}
rows = out["execution_requests"]
vis = sum((r["output_tokens"] or 0) - (r["reasoning_tokens"] or 0) for r in rows)
viswin = sum((r["st_last_visible_output_s"] - r["st_first_visible_output_s"]) for r in rows if r["st_first_visible_output_s"] is not None and r["st_last_visible_output_s"] is not None)
gen = sum((r["st_completion_s"] - r["st_first_event_s"]) for r in rows if r["st_completion_s"] is not None and r["st_first_event_s"] is not None)
out["execution_stream_speed"] = {"visible_tokens": vis, "visible_window_s": viswin, "visible_tokens_per_s_visible_window": vis / viswin if viswin else None,
                                 "output_tokens_per_s_generation": (sum(r["output_tokens"] or 0 for r in rows) / gen) if gen else None}
# physical truth at stop
pt = load(H + "/trial/physical_truth.json")
def brief_truth(t):
    if not isinstance(t, dict):
        return None
    res = {k: t.get(k) for k in ("state", "steps", "raw_conjunction", "strict_conjunction", "check_success", "libero_success_status")}
    res["atoms"] = [{"atom": a.get("atom"), "raw": a.get("raw"), "strict": a.get("strict"), "why_not": a.get("why_not"),
                     "xy_dist_mm": (a.get("libero") or {}).get("xy_dist_mm"), "robot_contacts": (a.get("numbers") or {}).get("robot_contacts"),
                     "tilt_deg": (a.get("numbers") or {}).get("tilt_deg")} for a in (t.get("atoms") or [])]
    return res
out["physical_truth_keys"] = list(pt.keys())
for k, v in pt.items():
    if isinstance(v, dict) and "atoms" in v:
        out["physical_truth_" + k] = brief_truth(v)
rs = load(H + "/run_state.json")
out["run_state"] = {k: rs.get(k) for k in ("started_at_utc", "finished_at_utc", "transit_command_limit_m", "contact_command_limit_m", "routing", "layout", "expected_initial_observation_sha256", "seed")}
json.dump(out, open(OUT, "w"), indent=1)
print("wrote", OUT)
for k in ("actions", "first_raw_success_step_index", "first_raw_success_action_ordinal", "success_at_last_executed", "raw_true_rows", "decision_latency_sum_s",
          "execution_calls_from_trace", "execution_call_latency_sum_s", "call_types", "actions_by_macro", "gripper_close_edges", "gripper_open_edges", "gripper_close_edge_steps",
          "gripper_closed_at_end", "forbidden_points_final", "points_by_class_final", "forbidden_contact_runs", "forbidden_contact_runs_merged_gap5",
          "forbidden_points_by_class_and_owner_pair", "actions_by_profile", "actions_by_skill_profile", "fragments_terminal_rows", "fragment_outcomes", "segments_total",
          "segment_outcomes", "transit", "summary_stored", "summary_budget", "recomputed_control_without_video_s", "sum_components_without_video_s",
          "events_rows", "events_first_success_row", "events_last_row", "execution_requests_summary", "review_requests_summary", "execution_stream_speed",
          "physical_truth_keys", "run_state"):
    print(k, "=", json.dumps(out[k])[:1400])
for k in out:
    if k.startswith("physical_truth_") and k != "physical_truth_keys":
        print(k, "=", json.dumps(out[k])[:900])
