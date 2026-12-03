import json
P = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_runs.json"
D = json.load(open(P))
ORDER = ["t04_can_obstacle_001", "t04_can_obstacle_006", "t04_can_obstacle_008", "t04_can_obstacle_002", "t04_can_obstacle_009",
         "t04_can_obstacle_003", "t04_can_obstacle_005", "t04_can_obstacle_007", "t04_can_obstacle_004",
         "t08_bottle_obstacle_001", "t08_bottle_obstacle_004", "t08_bottle_obstacle_005", "t08_bottle_obstacle_002", "t08_bottle_obstacle_003",
         "t07_original_001"]
def b(x):
    return "T" if x is True else ("F" if x is False else "-")
print("=== ATOMS (terminal | after hold)")
for n in ORDER:
    r = D[n]
    for label in ("truth_terminal", "truth_after_hold"):
        t = r[label]
        if t is None:
            print("%-24s %-16s (no file)" % (n, label)); continue
        print("%-24s %-16s avail=%s raw_conj=%s strict_conj=%s check_success=%s libero=%s steps=%s" % (
            n, label, t.get("available"), b(t["raw_conjunction"]), b(t["strict_conjunction"]), b(t["check_success"]), b(t["libero_success_status"]), t["steps"]))
        for a in t["atoms"]:
            print("      %-58s raw=%s strict=%s xy=%s mm margin=%s tilt=%s fail=%s why=%s robot=%s other_sup=%s %s" % (
                " ".join(str(x) for x in a["atom"]), b(a["raw"]), b(a["strict"]), a.get("xy_dist_mm"), a.get("com_margin_target_mm"), a.get("tilt_deg"),
                a["failing_checks"], a["why_not"], a.get("robot_contacts"), a.get("other_supports"),
                ("region_margin=%s" % a.get("region_xy_margin_mm")) if a["kind"] == "on_fixture_region" else ("z_ok=%s contact=%s" % (b(a.get("libero_z_ok")), b(a.get("libero_contact"))))))
