"""Per-step trace analysis for V2 run 003 (read-only). Reproduces the numbers cited in lineage_vs_plan.md."""
import json, sys
import numpy as np
RUN = "/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003"
rows = [json.loads(l) for l in open(RUN + "/trial/trace.jsonl")]
acts = [r for r in rows if r.get("event") == "action"]
print("trace lines", len(rows), "action lines", len(acts))
frag = [r for r in acts if r["decision"]["primitive"] == "measured_v2_fragment"]
hold = [r for r in acts if r["decision"]["primitive"] == "observation_hold"]
print("fragment steps", len(frag), "hold steps", len(hold))
ages = np.array([r["decision"]["motion_evidence"].get("scene_age_s", np.nan) for r in frag])
print("scene_age_s fragment steps: min %.3f max %.3f median %.3f; all > 5 s: %s" % (np.nanmin(ages), np.nanmax(ages), np.nanmedian(ages), bool((ages > 5).all())))
variants = {}
for r in frag:
    v = r["decision"]["motion_evidence"].get("variant")
    variants[v] = variants.get(v, 0) + 1
print("variants", variants)
status = {}
for r in frag:
    s = r["decision"]["motion_evidence"].get("filter_status")
    status[s] = status.get(s, 0) + 1
print("filter_status", status)
trans = np.array([r["progress"]["translation_m"] for r in frag]) * 1000
print("actual translation per fragment step mm: median %.3f mean %.3f max %.3f sum %.1f" % (np.median(trans), trans.mean(), trans.max(), trans.sum()))
cmd_len = np.array([np.linalg.norm(np.array(r["decision"]["motion_evidence"]["accepted_action"][:3]) * 0.05) for r in frag]) * 1000
cand_len = np.array([np.linalg.norm(np.array(r["decision"]["motion_evidence"]["candidate_action"][:3]) * 0.05) for r in frag]) * 1000
print("accepted command length mm: median %.3f max %.3f ; candidate (pre-filter) median %.3f max %.3f" % (np.median(cmd_len), cmd_len.max(), np.median(cand_len), cand_len.max()))
fw = np.array([r["decision"]["motion_evidence"].get("filter_wall_s", np.nan) for r in frag])
print("filter_wall_s on accepted fragment steps: median %.3f mean %.3f p95 %.3f total %.2f" % (np.median(fw), fw.mean(), np.percentile(fw, 95), fw.sum()))
dl = np.array([r["decision_latency_s"] for r in acts])
print("decision_latency_s all steps: median %.3f mean %.3f total %.2f" % (np.median(dl), dl.mean(), dl.sum()))
dlf = np.array([r["decision_latency_s"] for r in frag])
print("decision_latency_s fragment steps: median %.3f mean %.3f p95 %.3f total %.2f" % (np.median(dlf), dlf.mean(), np.percentile(dlf, 95), dlf.sum()))
sim = np.array([r["simulator_step_wall_s"] for r in acts])
print("simulator_step_wall_s: median %.3f total %.2f" % (np.median(sim), sim.sum()))
api = np.array([r["decision"]["api_latency_s"] for r in acts])
print("api latency total (from decisions) %.2f ; steps with calls %d" % (api.sum(), int((api > 0).sum())))
# per-step overhead excluding model calls, sim step: decision latency without api
ovh = dlf  # fragment steps have no api calls? check
print("fragment steps with api calls:", int(sum(1 for r in frag if r["decision"]["api_latency_s"] > 0)))
# online wall from trace
print("first/last online_wall_s", acts[0]["online_wall_s"], acts[-1]["online_wall_s"])
# per-step table
print("\nstep | prim | phase | variant | scale | age_s | cand_mm | acc_mm | actual_mm | filter_s | dec_s | api_s")
for r in acts:
    d = r["decision"]; me = d["motion_evidence"]
    cand = np.linalg.norm(np.array(me.get("candidate_action", [0,0,0])[:3]) * 0.05) * 1000 if me.get("candidate_action") else float("nan")
    acc = np.linalg.norm(np.array(me.get("accepted_action", [0,0,0])[:3]) * 0.05) * 1000 if me.get("accepted_action") else float("nan")
    print("%3d | %s | %s | %s | %s | %s | %.2f | %.2f | %.3f | %.3f | %.3f | %.2f" % (
        r["step"], "frag" if d["primitive"] == "measured_v2_fragment" else "hold", d.get("phase"), me.get("variant"),
        ("%.3f" % me["scale"]) if "scale" in me else "-", ("%.2f" % me["scene_age_s"]) if "scene_age_s" in me else "-",
        cand, acc, r["progress"]["translation_m"] * 1000, me.get("filter_wall_s", float("nan")), r["decision_latency_s"], d["api_latency_s"]))
# segment 7-45 numbers
seg = [r for r in frag if 7 <= r["step"] <= 45]
print("\nsegment steps 7..45 count", len(seg), "sum translation mm %.2f" % (sum(r["progress"]["translation_m"] for r in seg) * 1000))
p0 = np.array(seg[0]["before_state"][:3]); p1 = np.array(seg[-1]["after_state"][:3])
print("net displacement mm", ((p1 - p0) * 1000).round(2), "norm %.2f" % (np.linalg.norm(p1 - p0) * 1000))
print("goal", seg[0]["decision"]["goal_xyz_m"], "final error mm %.2f" % (np.linalg.norm(np.array(seg[-1]["decision"]["goal_xyz_m"]) - p1) * 1000))
# total robot displacement over the run
s0 = np.array(acts[0]["before_state"][:3]); s1 = np.array(acts[-1]["after_state"][:3])
print("whole-run net EEF displacement mm", ((s1 - s0) * 1000).round(2), "norm %.2f" % (np.linalg.norm(s1 - s0) * 1000))
# gripper
g = [r["action"][6] for r in acts]
print("gripper commands >0 (close):", sum(1 for x in g if x > 0))
# evaluator contacts at final
ev = acts[-1].get("evaluator", {})
print("final evaluator collision counts:", json.dumps(ev.get("collision", {}).get("counts", {})))
print("raw_success final", ev.get("raw_success"))
