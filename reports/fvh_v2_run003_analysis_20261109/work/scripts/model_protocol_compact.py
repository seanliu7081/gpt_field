"""Compact per-request view: context essentials + answer essentials. Reads model_protocol_requests.json."""
import json
recs=json.load(open("/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/scripts/model_protocol_requests.json"))
for r in recs:
    n=r["n"]
    cur=[m for m in r["input"] if m["role"]=="user"][-1]
    txt=[p["text"] for p in cur["parts"] if p["type"]=="input_text"][0]
    d=json.loads(txt)
    ctx=d["context"]
    sc=ctx["scene"]
    print("="*100)
    print(f"REQUEST {n} step={d['step']} frame={d['frame_id']} pose={[round(x,4) for x in d['robot_pose_wxyz']]} fingers={[round(x,4) for x in d['finger_joints_m']]}")
    print(" history msgs (assistant) =",sum(1 for m in r['input'] if m['role']=='assistant'), " total input msgs",len(r['input']))
    print(" scene.status=",sc.get("status"), " scene.frame_id=",sc.get("frame_id")," revision=",sc.get("revision")," age_s=",sc.get("age_s"))
    if "objects" in sc:
        for o in sc["objects"]:
            print(f"   obj {o['id']:18s} status={o['status']:8s} role={o['role']:9s} views={o['material_region_views']} obs_frame={o['observed_frame_id']} geom_age={o['geometry_age_s']} pos_err={o['position_error_m']} pts={o['visible_point_count']} bounds={[[round(x,3) for x in b] for b in o['bounds_m']]}")
        print("   points: external",sc.get("external_points"),"unresolved",sc.get("unresolved_points"),"disputed",sc.get("disputed_points"),"self",sc.get("self_points"))
    print(" current_segment=",json.dumps(ctx.get("current_segment")))
    print(" queue_remaining ids=",[q["id"] for q in ctx.get("queue_remaining",[])])
    print(" segment_history=",json.dumps(ctx.get("segment_history")))
    print(" FEEDBACK=",json.dumps(ctx.get("feedback"),ensure_ascii=False))
    print(" held=",json.dumps(ctx.get("held")), " gripper_command=",ctx.get("gripper_command"), " held_review=",json.dumps(ctx.get("held_review")))
    print(" recovery=",json.dumps(ctx.get("recovery")), " scene_status=",json.dumps(ctx.get("scene_status")), " action_authority=",json.dumps(ctx.get("action_authority")), " queue=",json.dumps(ctx.get("queue")))
    print(" timing=",json.dumps(ctx.get("timing")))
    print(" context keys=",sorted(ctx.keys()))
    print(" top-level keys=",sorted(d.keys()))
    a=r["output_json"]
    print(" --- ANSWER status=",a["status"]," why=",a["why"])
    print("   targets:",[(t["id"],t["role"],t["parent_id"],t["region_pixels"]) for t in a["targets"]])
    for i,s in enumerate(a["segments"]):
        print(f"   seg{i+1}: object={s['object']} anchor={s['anchor']} mode={s['contact_mode']} upright={s['keep_upright']} checkpoint={s['checkpoint']} grounding={s['grounding']}")
        for c in s["candidates"]:
            print("        cand:",c)
    print("   completion_conditions:",a["completion_conditions"])
    print("   usage:",r["usage"]," stream elapsed",r["stream"]["elapsed_s"]," headers",r["stream"]["headers_received_s"]," first_vis",r["stream"]["first_visible_output_s"]," last_vis",r["stream"]["last_visible_output_s"]," vis_chars",r["stream"]["visible_characters"])
