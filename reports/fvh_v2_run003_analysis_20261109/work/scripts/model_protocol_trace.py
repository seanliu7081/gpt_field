"""Per-step trace table: phase (segment), primitive, scene age, command variant/scale, translation; per-plan aggregation."""
import json, numpy as np
RUN="/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003"
rows=[json.loads(l) for l in open(RUN+"/trial/trace.jsonl") if l.strip()]
acts=[r for r in rows if r.get("event")=="action"]
print("n action rows",len(acts))
# plan ordinal per step: plan boundaries from semantic_plan steps: plan1@0, plan3@3, plan4@5, plan5@47, plan6@60 (request ordinals)
def plan_of(step):
    if step<=2: return "plan#1(req1)"
    if step<=4: return "plan#3(req3)"
    if step<=47: return "plan#4(req4)"
    if step<=60: return "plan#5(req5)"
    return "plan#6(req6)"
agg={}
print(f"{'step':>4} {'prim':>20} {'phase':>10} {'variant':>22} {'scale':>6} {'age_s':>6} {'|dxyz|mm':>8} {'cmd_norm':>8} {'api_lat':>7} {'dec_lat':>7}")
tot_tr=0
for r in acts:
    d=r["decision"]; me=d.get("motion_evidence") or {}; p=r.get("progress") or {}
    b=np.array(r["before_state"][:3]); a=np.array(r["after_state"][:3]); tr=float(np.linalg.norm(a-b))*1000
    cand=me.get("accepted_action") or me.get("candidate_action")
    cmd=float(np.linalg.norm(np.array(r["action"][:3]))) if r.get("action") else None
    key=(plan_of(r["step"]), d.get("primitive"), d.get("phase"))
    agg.setdefault(key,{"n":0,"tr":0.0,"ages":[],"scales":[]}); agg[key]["n"]+=1; agg[key]["tr"]+=tr
    if me.get("scene_age_s") is not None: agg[key]["ages"].append(me["scene_age_s"])
    if p.get("command_scale") is not None: agg[key]["scales"].append(p["command_scale"])
    print(f"{r['step']:>4} {d.get('primitive'):>20} {str(d.get('phase')):>10} {str(me.get('variant') or p.get('command_variant')):>22} {str(me.get('scale') or p.get('command_scale')):>6} {str(round(me['scene_age_s'],1)) if me.get('scene_age_s') is not None else '-':>6} {tr:>8.2f} {cmd if cmd is None else round(cmd,3):>8} {d.get('api_latency_s',0):>7.2f} {r.get('decision_latency_s',0):>7.2f}")
print("\nper (plan, primitive, phase): n steps, total translation mm, scene age min/max, command_scale set")
for k,v in agg.items():
    print(k, v["n"], round(v["tr"],2), (round(min(v["ages"]),1), round(max(v["ages"]),1)) if v["ages"] else None, sorted(set(v["scales"])) if v["scales"] else None)
print("\nmotion_evidence keys example:", list((acts[10]["decision"].get("motion_evidence") or {}).keys()))
print(json.dumps(acts[10]["decision"]["motion_evidence"])[:1500])
