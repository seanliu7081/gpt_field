"""T08 r3 user-stopped runs: gripper command / finger gap timeline, first forbidden contact, pot states (truth at stop)."""
import json
RUNS = "/workspace/gpt_field/runs/foundation_vision_harness_V3_"
D = json.load(open("/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_runs.json"))
for n in ("t08_bottle_obstacle_003", "t08_bottle_obstacle_002"):
    r = D[n]
    print("=====", n, "close edges", r["gripper_close_edge_steps"], "forbidden episodes", r["forbidden_contact_runs_merged_gap5"])
    gaps = {}; grip = {}
    for line in open(RUNS + n + "/trial/trace.jsonl"):
        row = json.loads(line)
        if row["event"] != "action":
            continue
        s = row["after_state"]; gaps[row["step"]] = 1000 * (s[6] - s[7]); grip[row["step"]] = row["action"][6]
    # compress: report gap at change points of command and every 40 steps while closed
    prev = None; out = []
    for st in sorted(gaps):
        g = grip[st]
        if prev is None or (g > 0) != (prev > 0):
            out.append("%d:%s gap %.1f" % (st, "CLOSE" if g > 0 else "open", gaps[st]))
        elif g > 0 and st % 25 == 0:
            out.append("%d: gap %.1f" % (st, gaps[st]))
        prev = g
    print("   ", " | ".join(out))
    print("   segments around closes:")
    for s in r["segments"]:
        if s["skill"] == "set_gripper" or (s["status"] != "succeeded"):
            print("      step %4s->%4d %-12s %-8s %-10s %-26s actions %3s gripper %s posErr %.1f mm" % (s["act_step"], s["end_step"], s["skill"], s["profile"], s["status"], s["reason"], s["actions"], s["gripper"], 1000 * (s["position_error_m"] or 0)))
