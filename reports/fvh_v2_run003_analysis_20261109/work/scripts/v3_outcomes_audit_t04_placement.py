"""T04 008 (r1) vs 009 (r2): grasp and placement grip-site targets for the yellow mug, DA3 plate measurements, final stall error."""
import json, math
RUNS = "/workspace/gpt_field/runs/foundation_vision_harness_V3_"
P = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_runs.json"
D = json.load(open(P))
out = {}
for n in ("t04_can_obstacle_008", "t04_can_obstacle_009"):
    r = D[n]
    print("=====", n, r["revision"])
    ev = [json.loads(l) for l in open(RUNS + n + "/trial/foundation_vision_harness_V3/events.jsonl")]
    for e in ev:
        if e["event"] == "tool_result":
            for x in e["result"]["results"]:
                pw = x.get("point_world_m")
                print("   measure step %d id=%-28s kind=%-8s view=%-8s pixel=%s status=%-9s point_world=%s depth=%s" % (
                    e["step"], x.get("id"), x.get("kind"), x.get("view"), x.get("pixel"), x.get("status"),
                    None if pw is None else [round(v, 4) for v in pw], None if x.get("depth_m") is None else round(x["depth_m"], 4)))
                if x.get("kind") in ("surface", "segment"):
                    keys = [k for k in x.keys() if any(s in k for s in ("center", "centroid", "plane", "height", "extent", "bbox", "top", "world"))]
                    print("        extra keys:", {k: (x[k] if not isinstance(x[k], (list, dict)) or len(json.dumps(x[k])) < 200 else "...") for k in keys})
    segs = r["segments"]
    for i, s in enumerate(segs):
        if s["skill"] == "set_gripper":
            prev = segs[i - 1]
            print("   gripper %-5s at step %d: preceding move target %s entry %s last %s posErr %.2f mm status %s/%s" % (
                s["gripper"], s["end_step"], prev["xyz"], [round(v, 4) for v in prev["entry_xyz"]], [round(v, 4) for v in prev["last_xyz"]],
                1000 * prev["position_error_m"], prev["status"], prev["reason"]))
    for a in r["truth_terminal"]["atoms"]:
        print("   atom", a["atom"], "origin", a["origin"], "xy_dist_mm", a["xy_dist_mm"], "tilt", a["tilt_deg"])
