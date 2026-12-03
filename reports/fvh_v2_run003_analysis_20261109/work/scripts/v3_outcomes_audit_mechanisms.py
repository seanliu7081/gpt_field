"""Cross-run mechanisms behind action counts and interruptions:
 (a) profile chosen for near-vertical upward moves (lifts / withdrawals) and its cost,
 (b) realised advance per action by profile, (c) release (open) fragments and the model call that follows,
 (d) loaded lateral transit stalls, (e) whether any transit hit its step budget."""
import json, math, statistics, collections
D = json.load(open("/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_runs.json"))
OUT = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_mechanisms.json"
ORDER = ["t04_can_obstacle_001", "t04_can_obstacle_006", "t04_can_obstacle_008", "t04_can_obstacle_002", "t04_can_obstacle_009",
         "t04_can_obstacle_003", "t04_can_obstacle_005", "t04_can_obstacle_007", "t04_can_obstacle_004",
         "t08_bottle_obstacle_001", "t08_bottle_obstacle_004", "t08_bottle_obstacle_005", "t08_bottle_obstacle_002", "t08_bottle_obstacle_003",
         "t07_original_001"]
out = {}
print("%-9s %-3s | up-moves transit: n act mm | up-moves contact: n act mm | mm/act transit(all ok) contact(all ok) | opens n/fail act call_s | lat-stalls n err_mm call_s | contact stalls | max transit act | after-refusal profile" % ("run", "rev"))
for n in ORDER:
    r = D[n]; segs = r["segments"]
    calls_by_step = collections.defaultdict(list)
    for c in r["calls"]:
        calls_by_step[c["step"]].append(c)
    up = {"transit": [0, 0, 0.0], "contact": [0, 0, 0.0]}
    adv = {"transit": [], "contact": []}
    tot = {"transit": [0, 0.0], "contact": [0, 0.0]}
    opens = []; lat = []; cstall = []; max_tr = 0; after_ref = []
    for i, s in enumerate(segs):
        if s["skill"] == "move_to_pose" and s["entry_xyz"] and s["entry_xyz"][0] is not None and s["xyz"]:
            d = [s["xyz"][k] - s["entry_xyz"][k] for k in range(3)]
            dist = 1000 * math.sqrt(sum(x * x for x in d)); dz = 1000 * d[2]; dxy = 1000 * math.hypot(d[0], d[1])
            if s["profile"] == "transit":
                max_tr = max(max_tr, s["actions"] or 0)
            if dz > 30 and dxy < 5 and (s["actions"] or 0) > 0:
                u = up[s["profile"]]; u[0] += 1; u[1] += s["actions"]; u[2] += dist
            if s["status"] == "succeeded" and (s["actions"] or 0) > 0 and dist > 20:
                adv[s["profile"]].append(dist / s["actions"]); tot[s["profile"]][0] += s["actions"]; tot[s["profile"]][1] += dist
            if s["status"] != "succeeded" and s["reason"] == "segment_stall":
                nxt = calls_by_step.get(s["end_step"], [])
                rec = {"step": s["end_step"], "profile": s["profile"], "err_mm": 1000 * s["position_error_m"], "dz": dz, "dxy": dxy, "actions": s["actions"],
                       "next_call_s": nxt[0]["latency_s"] if nxt else None}
                (lat if (s["profile"] == "transit") else cstall).append(rec)
        if s["skill"] == "set_gripper" and s["gripper"] == "open":
            nxt = calls_by_step.get(s["end_step"], [])
            opens.append({"step": s["end_step"], "status": s["status"], "reason": s["reason"], "actions": s["actions"], "next_call_s": nxt[0]["latency_s"] if nxt else None})
        if s["reason"] == "route_unavailable" and i + 1 < len(segs):
            after_ref.append(segs[i + 1]["profile"] + ":" + segs[i + 1]["skill"])
    closes = [s for s in segs if s["skill"] == "set_gripper" and s["gripper"] == "close"]
    rec = {"revision": r["revision"], "up_moves": up, "mm_per_action_success_total": {k: (v[1] / v[0] if v[0] else None) for k, v in tot.items()},
           "mm_per_action_median": {k: (statistics.median(v) if v else None) for k, v in adv.items()},
           "opens": opens, "opens_failed": sum(1 for o in opens if o["status"] != "succeeded"), "open_actions": sum(o["actions"] for o in opens),
           "open_followup_call_s": sum(o["next_call_s"] or 0 for o in opens if o["status"] != "succeeded"),
           "closes": [{"step": s["end_step"], "status": s["status"], "actions": s["actions"]} for s in closes],
           "transit_stalls": lat, "contact_stalls": cstall, "max_actions_in_a_transit": max_tr, "profile_after_route_refusal": after_ref,
           "stall_followup_call_s": sum(x["next_call_s"] or 0 for x in lat)}
    out[n] = rec
    S = n.replace("_can_obstacle", "").replace("_bottle_obstacle", "").replace("_original", "")
    print("%-9s %-3s | %d %3d %5.0f | %d %3d %5.0f | %5.1f %5.2f | %d/%d %3d %5.1f | %d %s %5.1f | %d %s | %3d | %s" % (
        S, r["revision"].split("_")[2], up["transit"][0], up["transit"][1], up["transit"][2], up["contact"][0], up["contact"][1], up["contact"][2],
        rec["mm_per_action_success_total"]["transit"] or 0, rec["mm_per_action_success_total"]["contact"] or 0,
        len(opens), rec["opens_failed"], rec["open_actions"], rec["open_followup_call_s"],
        len(lat), [round(x["err_mm"], 1) for x in lat], rec["stall_followup_call_s"], len(cstall), [round(x["err_mm"], 1) for x in cstall], max_tr, after_ref))
json.dump(out, open(OUT, "w"), indent=1)
# totals
allopens = [o for r in out.values() for o in r["opens"]]
print("\nopen fragments: %d, failed (budget) %d, action counts %s" % (len(allopens), sum(1 for o in allopens if o["status"] != "succeeded"), dict(collections.Counter(o["actions"] for o in allopens))))
allcloses = [c for r in out.values() for c in r["closes"]]
print("close fragments: %d, failed %d, action counts %s" % (len(allcloses), sum(1 for c in allcloses if c["status"] != "succeeded"), dict(collections.Counter(c["actions"] for c in allcloses))))
fo = [o["next_call_s"] for o in allopens if o["status"] != "succeeded" and o["next_call_s"] is not None]
print("model call following a failed open: n %d mean %.2f s median %.2f s total %.1f s" % (len(fo), sum(fo) / len(fo), statistics.median(fo), sum(fo)))
ts = [x for r in out.values() for x in r["transit_stalls"]]
print("transit stalls: %d; lateral (dxy>100): %d; err mm median %.1f range %.1f-%.1f; follow-up call s mean %.1f" % (len(ts), sum(1 for x in ts if x["dxy"] > 100), statistics.median(x["err_mm"] for x in ts), min(x["err_mm"] for x in ts), max(x["err_mm"] for x in ts), statistics.mean(x["next_call_s"] for x in ts if x["next_call_s"] is not None)))
cs = [x for r in out.values() for x in r["contact_stalls"]]
print("contact stalls: %d; downward (dz<-5): %d; err mm median %.1f range %.1f-%.1f" % (len(cs), sum(1 for x in cs if x["dz"] < -5), statistics.median(x["err_mm"] for x in cs), min(x["err_mm"] for x in cs), max(x["err_mm"] for x in cs)))
print("max actions in any transit fragment across r1-r3 runs:", max(v["max_actions_in_a_transit"] for k, v in out.items() if "r4" not in v["revision"]), "| r4:", out["t04_can_obstacle_004"]["max_actions_in_a_transit"])
