"""Additional generated tables for the report: route refusals, placement decomposition, service-normalised model time, contrasts."""
import json
BASE = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003"
RG = json.load(open(BASE + "/results/v3_outcomes_audit_refusal_geometry.json"))
PD = json.load(open(BASE + "/results/v3_outcomes_audit_placement_decomp.json"))
ST = json.load(open(BASE + "/results/v3_outcomes_audit_stats.json"))
D = json.load(open(BASE + "/results/v3_outcomes_audit_runs.json"))
S = lambda n: n.replace("_can_obstacle", "").replace("_bottle_obstacle", "").replace("_original", "")
L = []
w = L.append
w("TABLE_R")
w("| run | rev | step | kind | grid | boxes / clearance | start inside an expanded box? | cell corners blocked | refused at 20 / 5 / 1 mm grid |")
w("|---|---|---:|---|---|---|---|---|---|")
for r in RG:
    rev = r["revision"].split("_")[2]
    if "as_run" not in r:
        w("| %s | %s | %d | in flight (%s) after %d actions | - | - | - | - | - |" % (S(r["run"]), rev, r["step"], r["detail"], r["actions"]))
        continue
    a = r["as_run"]
    ins = [b for b in a["box_relations"] if b["inside"]]
    if ins:
        txt = "yes, by %.2f mm" % max(b["penetration_min_axis_mm"] for b in ins)
    else:
        txt = "no, %.2f mm outside" % min(b["outside_gap_mm"] for b in a["box_relations"])
    alt = " / ".join("yes" if r["alt_grid_%s" % g]["query_refuses"] else "no" for g in ("0.02", "0.005", "0.001"))
    w("| %s | %s | %d | start refused | %d x %g mm | %d / %g mm | %s | %d of %d | %s |" % (S(r["run"]), rev, r["step"], a["grid_size"], 1000 * a["spacing_m"], r["boxes"], 1000 * r["clearance_m"], txt, a["corners_blocked"], a["corners"], alt))
w("")
w("TABLE_P")
w("| run | rev | mug | aim error dx, dy mm | final error dx, dy mm | carry and release residual dx, dy mm | evaluator distance mm | DA3 plate-point error dx, dy mm | raw |")
w("|---|---|---|---|---|---|---:|---|:-:|")
for p in sorted(PD, key=lambda p: (p["run"], p["mug"])):
    w("| %s | %s | %s | %+.1f, %+.1f | %+.1f, %+.1f | %+.1f, %+.1f | %.2f | %s | %s |" % (S(p["run"]), p["revision"].split("_")[2], "white" if p["mug"].startswith("porc") else "yellow",
      *p["aim_err_mm"], *p["final_err_mm"], *p["residual_mm"], p["reported_xy_dist_mm"],
      ("%+.1f, %+.1f" % tuple(p["da3_plate_err_mm"])) if p["da3_plate_err_mm"] else "no point measured", "T" if p["raw_atom"] else "F"))
w("")
w("TABLE_G")
w("| run | rev | calls | model s | model s predicted from token counts at pooled rates | difference s | difference per call s |")
w("|---|---|---:|---:|---:|---:|---:|")
for n, p in ST["service_speed_per_run"].items():
    w("| %s | %s | %d | %.1f | %.1f | %+.1f | %+.2f |" % (S(n), p["revision"].split("_")[2], p["calls"], p["model_s"], p["predicted_model_s_pooled_rates"], p["excess_s"], p["excess_per_call_s"]))
w("")
w("TABLE_K")
w("| contrast | metric | mean A -> mean B | difference | ranges overlap? | difference / pooled within-revision sd | Welch p (rough) |")
w("|---|---|---|---:|:-:|---:|---:|")
for key in ("T04 r1->r2", "T04 r2->r3", "T04 r1->r3", "T04 r3->r4", "T08 r1->r2", "T08 r1->r3"):
    for m in ("online_s", "actions", "calls"):
        c = ST["contrasts"]["%s %s" % (key, m)]
        w("| %s | %s | %.0f -> %.0f | %+.0f (%+.0f%%) | %s | %s | %s |" % (key, m.replace("_s", " s"), c["mean_a"], c["mean_b"], c["diff"], 100 * c["rel_diff"], "yes" if c["ranges_overlap"] else "no",
          "-" if c["diff_over_pooled_sd"] is None else "%.1f" % c["diff_over_pooled_sd"], ("%.2f" % c["welch_p_two_sided"]) if "welch_p_two_sided" in c else "n/a (single run)"))
open(BASE + "/results/v3_outcomes_audit_tables2.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
