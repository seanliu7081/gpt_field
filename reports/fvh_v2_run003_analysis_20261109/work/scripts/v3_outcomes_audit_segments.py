import json, sys, math
P = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_runs.json"
D = json.load(open(P))
names = sys.argv[1:]
for n in names:
    r = D[n]
    print("=====", n, r["revision"], "actions", r["actions_trace"], "| close edge steps", r["gripper_close_edge_steps"], "| first raw", r["first_raw_trace_row"])
    calls = {c["step"]: c for c in r["calls"]}
    print("  calls: " + " ".join("%d@%d:%s(%.0fs,b%s)" % (c["ordinal"], c["step"], c["type"][:3], c["latency_s"], (c.get("obstacle_map") or {}).get("boxes")) for c in r["calls"]))
    for i, s in enumerate(r["segments"]):
        e, t = s["entry_xyz"], s["xyz"]
        if s["skill"] == "move_to_pose" and e and e[0] is not None and t:
            d = [t[k] - e[k] for k in range(3)]
            dist = 1000 * math.sqrt(sum(x * x for x in d)); dz = 1000 * d[2]; dxy = 1000 * math.hypot(d[0], d[1])
            geo = "req %6.1f mm (dz %+7.1f, dxy %6.1f)" % (dist, dz, dxy)
        else:
            geo = "gripper %s" % s["gripper"] if s["skill"] == "set_gripper" else ""
        rt = s["routing"] or {}
        print("  %2d step %4d->%4d %-12s %-8s %-9s act %3s %-10s %-24s %-34s %s%s posErr %s" % (
            i, s["act_step"] if s["act_step"] is not None else -1, s["end_step"], s["skill"], s["profile"], (s["object"] or "")[:9], s["actions"], s["status"],
            (s["reason"] or "")[:24], geo, ("boxes %s clr %s " % (rt.get("obstacle_count"), rt.get("clearance_m"))) if rt else "",
            "ckpt=" + str(s["checkpoint"]), ("%.1f mm" % (1000 * s["position_error_m"])) if s["position_error_m"] is not None else "-"))
