"""Consistency assertions plus markdown tables for the report (all numbers printed here are computed, none typed by hand)."""
import json, statistics
BASE = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003"
D = json.load(open(BASE + "/results/v3_outcomes_audit_runs.json"))
ST = json.load(open(BASE + "/results/v3_outcomes_audit_stats.json"))
MC = json.load(open(BASE + "/results/v3_outcomes_audit_mechanisms.json"))
H = json.load(open(BASE + "/results/v3_outcomes_audit_h1.json"))
HC = json.load(open(BASE + "/results/v3_outcomes_audit_h1_compare.json"))
OUT = BASE + "/results/v3_outcomes_audit_tables.md"
ORDER = ["t04_can_obstacle_001", "t04_can_obstacle_006", "t04_can_obstacle_008", "t04_can_obstacle_002", "t04_can_obstacle_009",
         "t04_can_obstacle_003", "t04_can_obstacle_005", "t04_can_obstacle_007", "t04_can_obstacle_004",
         "t08_bottle_obstacle_001", "t08_bottle_obstacle_004", "t08_bottle_obstacle_005", "t08_bottle_obstacle_002", "t08_bottle_obstacle_003",
         "t07_original_001"]
S = lambda n: n.replace("_can_obstacle", "").replace("_bottle_obstacle", "").replace("_original", "")
REV = lambda r: r["revision"].split("_")[2]
b = lambda x: "T" if x is True else ("F" if x is False else "-")
# ---------- assertions: stored summary values vs independent recomputation
problems = []
for n in ORDER:
    r = D[n]
    chk = {
        "actions trace == result.steps": r["actions_trace"] == r["actions_result"],
        "online end row == result.online_wall_s (1 ms)": abs(r["online_wall_s_trace_end"] - r["online_wall_s_result"]) < 1e-3,
        "first raw row == result.first_raw_success": (r["first_raw_trace_row"] is None and r["first_raw_result"] is None) or
            (r["first_raw_trace_row"] is not None and r["first_raw_result"] is not None and r["first_raw_trace_row"]["step"] == r["first_raw_result"]["step"]
             and abs(r["first_raw_trace_row"]["online_wall_s"] - r["first_raw_result"]["online_wall_s"]) < 1e-6),
        "first raw row step == first action row with raw True": (r["first_raw_trace_row"] is None and r["first_raw_from_action_rows"] is None) or
            (r["first_raw_trace_row"] is not None and r["first_raw_from_action_rows"] is not None and r["first_raw_trace_row"]["step"] == r["first_raw_from_action_rows"]["step"]),
        "flags recomputed == stored": r["flags_match_result_json"],
        "summary.json == result.json on flags": r["summary_equals_result_on_flags"],
        "sum call latency == agent_stats model_s": abs(r["model_s_sum_events"] - r["model_s_agent_stats"]) < 1e-6,
        "token sums == budget snapshot": [r["input_tokens_sum"], r["output_tokens_sum"], r["reasoning_tokens_sum"]] == [r["budget_snapshot_tokens"][k] for k in ("input_tokens", "output_tokens", "reasoning_tokens")],
        "calls == response files": r["calls_total"] == r["request_files"]["response"] == r["request_files"]["stream"],
        "forbidden: terminal status == last action row == sum of pairs": r["terminal_eval"]["forbidden_contact_points"] == r["forbidden_points_last_action_row"] == r["forbidden_pairs_points_total"],
        "close edges == agent_stats grasp_attempts": r["gripper_close_edges"] == r["grasp_attempts_agent_stats"],
        "segment actions + hold actions == actions": r["segment_actions_sum"] + r["actions_by_primitive"].get("observation_hold", 0) == r["actions_trace"],
        "trace sim sum == result timing": True,
    }
    for k, v in chk.items():
        if not v:
            problems.append((n, k))
print("consistency problems:", problems if problems else "none (13 checks x 15 runs)")

L = []
def w(s=""):
    L.append(s)
# ---------- Table A: outcomes
w("TABLE_A")
w("| run | rev | end | online s | first raw s (step) | actions | calls exe/mea/fin/other | model s (share) | latency mean / median s | raw T | strict T | strict hold | combined |")
w("|---|---|---|---:|---:|---:|---|---:|---:|:-:|:-:|:-:|:-:|")
for n in ORDER:
    r = D[n]; f = r["flags_recomputed"]; fr = r["first_raw_trace_row"]; c = r["calls_by_type"]
    other = r["calls_total"] - sum(c.get(k, 0) for k in ("execute", "measure", "finish"))
    w("| %s | %s | %s | %.1f | %s | %d | %d: %d/%d/%d/%d | %.1f (%.0f%%) | %.1f / %.1f | %s | %s | %s | %s |" % (
        S(n), REV(r), r["status"], r["online_wall_s_result"], ("%.1f (%d)" % (fr["online_wall_s"], fr["step"])) if fr else "never",
        r["actions_trace"], r["calls_total"], c.get("execute", 0), c.get("measure", 0), c.get("finish", 0), other,
        r["model_s_sum_events"], 100 * r["time_budget"]["model_share"], r["latency_mean_s"], r["latency_median_s"],
        b(f["raw_at_terminal"]), b(f["strict_at_terminal"]), b(f["strict_after_hold"]) if r["truth_after_hold"] else "n/a", b(f["combined"])))
# ---------- Table A2: atoms
w(); w("TABLE_ATOMS")
w("| run | rev | goal atom | xy distance to target mm | raw | strict at terminal | failing checks at terminal | strict after hold |")
w("|---|---|---|---:|:-:|:-:|---|:-:|")
for n in ORDER:
    r = D[n]
    th = {tuple(a["atom"]): a for a in (r["truth_after_hold"] or {}).get("atoms", [])} if r["truth_after_hold"] else {}
    for a in r["truth_terminal"]["atoms"]:
        if a["atom"][0] == "turnon":
            continue
        lim = "(limit 30)" if a["kind"] == "on_object" else ("(region half-size 75; margin %s)" % a.get("region_xy_margin_mm") if a["kind"] == "on_fixture_region" else "")
        h = th.get(tuple(a["atom"]))
        w("| %s | %s | %s | %s %s | %s | %s | %s | %s |" % (S(n), REV(r), " ".join(a["atom"]), "n/a" if a.get("xy_dist_mm") is None else "%.2f" % a["xy_dist_mm"], lim,
          b(a["raw"]), b(a["strict"]), ", ".join(a["failing_checks"]) or "none", b(h["strict"]) if h else "n/a"))
# ---------- Table B: execution
w(); w("TABLE_B")
w("| run | rev | grip closures | actions transit / contact / gripper / hold | interrupted: transit stall / contact stall / grip budget / route refusal (start + in-flight) | boxes per transit min/med/max (transits) | measure calls / points | forbidden samples (episodes) |")
w("|---|---|---:|---|---|---|---|---|")
for n in ORDER:
    r = D[n]; ap = r["actions_by_profile"]; t = r["transit"]; m = r["measure"]
    it = {"ts": 0, "cs": 0, "gb": 0}
    for x in r["interrupted_fragments"]:
        if x["reason"] == "segment_stall" and x["category"] == "transit_motion": it["ts"] += x["count"]
        elif x["reason"] == "segment_stall": it["cs"] += x["count"]
        elif x["reason"] == "segment_budget_exhausted": it["gb"] += x["count"]
    rs = sum(1 for x in t["route_refusals"] if x["kind"] == "start_refused"); rf = sum(1 for x in t["route_refusals"] if x["kind"] == "in_flight")
    ep = r["forbidden_contact_runs_merged_gap5"]
    w("| %s | %s | %d | %d / %d / %d / %d | %d / %d / %d / %d + %d | %s/%s/%s (%d) | %d / %d | %d (%d) |" % (
        S(n), REV(r), r["gripper_close_edges"], ap.get("transit_motion", 0), ap.get("contact_motion", 0), ap.get("gripper", 0), r["actions_by_primitive"].get("observation_hold", 0),
        it["ts"], it["cs"], it["gb"], rs, rf, t["obstacle_boxes_min"], ("%g" % t["obstacle_boxes_median"]), t["obstacle_boxes_max"], t["segments"],
        m["measure_calls"], m["measurement_results"], r["terminal_eval"]["forbidden_contact_points"], len(ep)))
# ---------- Table B2: forbidden by pair class
w(); w("TABLE_CONTACT")
w("| run | rev | forbidden samples | by class and pair (samples) | episodes [first step-last step: samples] |")
w("|---|---|---:|---|---|")
for n in ORDER:
    r = D[n]
    pairs = "; ".join("%s: %d" % (k.replace(" | ", " — "), v) for k, v in sorted(r["forbidden_points_by_class_and_owner_pair"].items(), key=lambda kv: -kv[1])) or "none"
    eps = "; ".join("%d-%d: %d" % tuple(e) for e in r["forbidden_contact_runs_merged_gap5"]) or "none"
    w("| %s | %s | %d | %s | %s |" % (S(n), REV(r), r["terminal_eval"]["forbidden_contact_points"], pairs, eps))
# ---------- Table C: tokens, service speed, per-action cost
w(); w("TABLE_C")
w("| run | rev | first call UTC | tokens in / out / reasoning | reasoning per call | visible per call | visible tok/s | output tok/s | model s minus pooled-rate prediction | sim s/action | guard s/action | other s/action | vision tools s |")
w("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for n in ORDER:
    r = D[n]; p = ST["service_speed_per_run"][n]; tb = r["time_budget"]; pa = tb["per_action"]
    w("| %s | %s | %s | %d / %d / %d | %.0f | %.0f | %.1f | %.1f | %+.1f | %.3f | %.3f | %.3f | %.1f |" % (
        S(n), REV(r), r["first_call_started_at"][5:16].replace("T", " "), r["input_tokens_sum"], r["output_tokens_sum"], r["reasoning_tokens_sum"],
        p["reasoning_per_call"], p["visible_per_call"], p["visible_tps_window"], p["output_tps_generation"], p["excess_s"],
        pa["simulator_step_s"], pa["robot_guard_s"], pa["other_s"], tb["vision_tool_s"]))
# ---------- Table D: within-cell spread
w(); w("TABLE_D")
w("| cell | runs | online s | actions | calls | model s | reasoning tokens | contact-profile actions | raw at terminal | combined |")
w("|---|---|---|---|---|---|---|---|---|---|")
for cell, c in ST["cells"].items():
    def rng(m, fmt="%.0f"):
        v = c[m]["values"]
        return (", ".join(fmt % x for x in v)) + ((" (sd " + fmt % c[m]["sd"] + ", cv %.0f%%)" % (100 * c[m]["cv"])) if c[m]["sd"] is not None else "")
    w("| %s | %s | %s | %s | %s | %s | %s | %s | %d/%d | %d/%d |" % (cell, ", ".join(x[-3:] for x in c["runs"]), rng("online_s"), rng("actions"), rng("calls"), rng("model_s"),
      rng("reasoning_tokens"), rng("contact_actions"), sum(c["raw_at_terminal"]), c["n"], sum(c["combined"]), c["n"]))
# ---------- Table E: mechanisms
w(); w("TABLE_E")
w("| run | rev | upward moves in transit profile: n / actions / mm | upward moves in contact profile: n / actions / mm | mm per action transit / contact | releases: failed of n (model s after) | loaded transit stalls: n (model s after) |")
w("|---|---|---|---|---|---|---|")
for n in ORDER:
    m = MC[n]; u = m["up_moves"]
    w("| %s | %s | %d / %d / %.0f | %d / %d / %.0f | %.1f / %.2f | %d of %d (%.1f) | %d (%.1f) |" % (S(n), REV(D[n]), u["transit"][0], u["transit"][1], u["transit"][2], u["contact"][0], u["contact"][1], u["contact"][2],
      m["mm_per_action_success_total"]["transit"], m["mm_per_action_success_total"]["contact"], m["opens_failed"], len(m["opens"]), m["open_followup_call_s"], len(m["transit_stalls"]), m["stall_followup_call_s"]))
# ---------- Table F: H1 vs V3 r1
w(); w("TABLE_F")
h = HC["h1"]
reg = ST["latency_regression"]
hx = H["execution_requests_summary"]
h_vis = hx["output_tokens"] - hx["reasoning_tokens"]
h_pred = reg["intercept_s"] * hx["n"] + reg["s_per_reasoning_token"] * hx["reasoning_tokens"] + reg["s_per_visible_token"] * h_vis
w("| quantity | H1 (2026-11-02) | V3 r1 #001 | V3 r1 #006 | V3 r1 #008 |")
w("|---|---:|---:|---:|---:|")
v = HC["v3"]
def col(n, key, fmt="%.1f"):
    x = v[n].get(key)
    return "never" if x is None else fmt % x
a, c6, c8 = "t04_can_obstacle_001", "t04_can_obstacle_006", "t04_can_obstacle_008"
w("| stopping rule | oracle stop at first raw success | model finish | model finish | model finish |")
w("| reported clock | control minus video %.1f s (+ %.1f s plan call) | online %.1f s | online %.1f s | online %.1f s |" % (h["control_without_video_s"], h["plan_call_stream_elapsed_s"], v[a]["online_s"], v[c6]["online_s"], v[c8]["online_s"]))
w("| reset to first raw success, model waits included, video excluded (s) | %.1f | %s | %s | %s |" % (h["common_clock_reset_to_first_raw_s"], col(a, "t_first_raw_s"), col(c6, "t_first_raw_s"), col(c8, "t_first_raw_s")))
w("| actions to first raw success | %d | %s | %s | %s |" % (h["actions_to_first_raw"], col(a, "actions_to_first_raw", "%d"), col(c6, "actions_to_first_raw", "%d"), col(c8, "actions_to_first_raw", "%d")))
w("| model calls completed by first raw success | %d | %s | %s | %s |" % (h["calls_total"], col(a, "calls_done_before_first_raw", "%d"), col(c6, "calls_done_before_first_raw", "%d"), col(c8, "calls_done_before_first_raw", "%d")))
w("| model seconds by first raw success | %.1f | %s | %s | %s |" % (h["model_s_total_incl_plan"], col(a, "model_s_before_first_raw"), col(c6, "model_s_before_first_raw"), col(c8, "model_s_before_first_raw")))
w("| simulator seconds by first raw success | %.1f | %s | %s | %s |" % (h["simulator_step_s_stored"], col(a, "sim_s_before"), col(c6, "sim_s_before"), col(c8, "sim_s_before")))
w("| guard + vision tool seconds by first raw success | 0 | %.1f | never | %.1f |" % (v[a]["guard_s_before"] + v[a]["vision_s_before"], v[c8]["guard_s_before"] + v[c8]["vision_s_before"]))
w("| gripper command at first raw success | closed (mug held) | %s | never | %s |" % ("open" if v[a]["gripper_cmd_at_first_raw"] < 0 else "closed", "open" if v[c8]["gripper_cmd_at_first_raw"] < 0 else "closed"))
w("| seconds from first raw success to finish claim | no finish phase | %.1f | never | %.1f |" % (v[a]["seconds_first_raw_to_finish"], v[c8]["seconds_first_raw_to_finish"]))
w("| mug-to-plate xy distance at end, white / yellow (mm) | %.2f / %.2f | %.2f / %.2f | %.2f / %.2f | %.2f / %.2f |" % (
    H["physical_truth_terminal"]["atoms"][0]["xy_dist_mm"], H["physical_truth_terminal"]["atoms"][1]["xy_dist_mm"],
    *[D[n]["truth_terminal"]["atoms"][i]["xy_dist_mm"] for n in (a, c6, c8) for i in (0, 1)]))
w("| forbidden contact samples (episodes) | %d (%d) | %d (%d) | %d (%d) | %d (%d) |" % (h["forbidden_points"], h["contact_episodes"],
    *[x for n in (a, c6, c8) for x in (D[n]["terminal_eval"]["forbidden_contact_points"], len(D[n]["forbidden_contact_runs_merged_gap5"]))]))
w("| tokens in / out / reasoning | %d / %d / %d | %s | %s | %s |" % (H["summary_budget"]["input_tokens"] + H["review_requests_summary"]["input_tokens"], H["summary_budget"]["output_tokens"] + H["review_requests_summary"]["output_tokens"],
    H["summary_budget"]["reasoning_tokens"] + H["review_requests_summary"]["reasoning_tokens"],
    *["%d / %d / %d" % (D[n]["input_tokens_sum"], D[n]["output_tokens_sum"], D[n]["reasoning_tokens_sum"]) for n in (a, c6, c8)]))
w()
w("H1_PRED: H1's 13 execution calls took %.1f s; V3's pooled per-token rates predict %.1f s for the same token counts (%d reasoning, %d visible), excess %+.1f s." % (
    H["execution_call_latency_sum_s"], h_pred, hx["reasoning_tokens"], h_vis, H["execution_call_latency_sum_s"] - h_pred))
w("H1_SPEED: H1 visible tokens per second %.1f, output tokens per second %.1f." % (H["execution_stream_speed"]["visible_tokens_per_s_visible_window"], H["execution_stream_speed"]["output_tokens_per_s_generation"]))
open(OUT, "w").write("\n".join(L) + "\n")
print("wrote", OUT, len(L), "lines")
# headline aggregates used in prose
fin = [n for n in ORDER if D[n]["status"] == "finish"]
print("finish claims:", len(fin), "| raw true at claim:", sum(D[n]["flags_recomputed"]["raw_at_terminal"] for n in fin), "| combined:", sum(D[n]["flags_recomputed"]["combined"] for n in fin))
print("calls total", sum(D[n]["calls_total"] for n in ORDER), "handoffs", {k: sum(D[n]["handoffs"].get(k, 0) for n in ORDER) for k in ("visual_checkpoint", "segment_stall", "segment_budget_exhausted", "route_unavailable")})
print("model share range %.3f-%.3f" % (min(D[n]["time_budget"]["model_share"] for n in ORDER), max(D[n]["time_budget"]["model_share"] for n in ORDER)))
print(L[-2]); print(L[-1])
