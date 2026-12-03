"""Dump the non-feedback events from events.jsonl in order (event, at_s, step, key fields), compactly."""
import json
P="/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003/trial/foundation_vision_harness_V2/events.jsonl"
ev=[json.loads(l) for l in open(P) if l.strip()]
from collections import Counter
print("n events",len(ev)); print(Counter(e.get("event") for e in ev))
t0=ev[0]["at_s"]
for i,e in enumerate(ev):
    k=e.get("event")
    if k=="feedback": continue
    d={kk:vv for kk,vv in e.items() if kk not in ("event","at_s","step")}
    # compact heavy fields
    if k=="semantic_plan":
        a=d["answer"]; d={"status":a["status"],"why":a["why"],"n_targets":len(a["targets"]),"target_ids":[t["id"] for t in a["targets"]],
            "segments":[{"id":s["id"],"skill":[c["skill"] for c in s["candidates"]],"xyz":[c["xyz_m"] for c in s["candidates"]],"quat":[c["quaternion_wxyz"] for c in s["candidates"]],"checkpoint":s["checkpoint"],"grounding":None if s["grounding"] is None else {kk:s["grounding"][kk] for kk in ("pixel","standoff_m","view","frame_id")}} for s in a["segments"]],"latency_s":d.get("latency_s")}
    if k in ("recovery_handoff","candidate_unavailable"):
        evd=d.get("evidence",{})
        d={"reason":d.get("reason"),"evidence_keys":list(evd) if isinstance(evd,dict) else evd,
           "rejected_options":[(o.get("option"),o.get("reason"),(o.get("detail") or {}).get("reason")) for o in (evd.get("rejected_options") or [])] if isinstance(evd,dict) else None,
           "scene_age_s":evd.get("scene_age_s") if isinstance(evd,dict) else None,"filter_status":evd.get("filter_status") if isinstance(evd,dict) else None,
           "segment_id":(d.get("segment") or {}).get("id"),"blocker_fingerprints":d.get("blocker_fingerprints"),"candidate":d.get("candidate")}
    if k=="segment_started":
        s=d["segment"]; d={"id":s["id"],"skills":[c["skill"] for c in s["candidates"]],"xyz":[c["xyz_m"] for c in s["candidates"]],"checkpoint":s["checkpoint"],"grounding":s["grounding"] is not None}
    if k=="protocol_repair":
        d={"reason":d["reason"],"error":d["error"],"draft_truncated":d["repair"]["draft_truncated"],"no_candidate_executed":d["repair"]["no_candidate_executed"]}
    if k=="model_request":
        rt=d["request_timing"]; d={"ordinal":d["ordinal"],"latency_s":round(d["latency_s"],3),"ok":d["ok"],"error_type":d["error_type"],"status":rt["status"],"client_elapsed_s":round(rt["client_elapsed_s"],3),"transport_elapsed_s":rt["transport_elapsed_s"],"headers_received_s":rt["headers_received_s"],"first_visible_output_s":rt["first_visible_output_s"],"output_generation_s":rt["output_generation_s"],"schema_validation_s":rt["schema_validation_s"]}
    s=json.dumps(d,ensure_ascii=False)
    print(f"[{i}] t+{e['at_s']-t0:8.3f}s step={e.get('step')} {k}: {s[:1500]}")
