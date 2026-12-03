"""What the geometry rejections contained: ladder options reported, leaf reasons, parts, point locations (and their image projections)."""
import json, numpy as np
RUN="/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003"
ev=[json.loads(l) for l in open(RUN+"/trial/foundation_vision_harness_V2/events.jsonl") if l.strip()]
z=np.load(RUN+"/trial/foundation_vision_harness_V2/vision/scene_000001_frame_000000.npz")
K=z["camera_0_intrinsics"]; W2C=z["camera_0_world_to_camera"]
def proj(p):
    pc=(W2C@np.append(np.asarray(p,float),1.))[:3]; return (round(float(K[0,0]*pc[0]/pc[2]+K[0,2]),1), round(float(K[1,1]*pc[1]/pc[2]+K[1,2]),1), round(float(pc[2]),3))
def walk(o, parts, reasons, points):
    if isinstance(o,dict):
        if isinstance(o.get("reason"),str): reasons.add(o["reason"])
        if o.get("part") is not None: parts.add(o["part"]); 
        if o.get("point_world_m") is not None: points.append((o.get("part"),o.get("reason"),o.get("owner",o.get("point_object_id")),[round(x,3) for x in o["point_world_m"]],o.get("overlap_m"),o.get("sigma_m")))
        for v in o.values(): walk(v,parts,reasons,points)
    elif isinstance(o,list):
        for v in o: walk(v,parts,reasons,points)
for e in ev:
    if e.get("event") in ("candidate_unavailable","recovery_handoff") and e.get("step") in (4,46,49,59,61):
        evd=e.get("evidence") or {}
        parts,reasons,points=set(),set(),[]
        walk(evd,parts,reasons,points)
        opts=[(o.get("option"),o.get("reason"),(o.get("detail") or {}).get("reason")) for o in (evd.get("rejected_options") or [])]
        print(f"step {e['step']} {e['event']} reason={e.get('reason')} filter_status={evd.get('filter_status')} options_reported={opts}")
        print("   leaf reasons:",sorted(reasons)); print("   parts:",sorted(parts))
        seen=set()
        for p in points:
            key=tuple(p[3])
            if key in seen: continue
            seen.add(key); print("   point:",p,"-> external pixel (u,v,depth):",proj(p[3]))
        print()
