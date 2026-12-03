"""Compact perception snapshot timeline relative to the first model_request event (same monotonic clock)."""
import json
RUN="/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003"
rows=[json.loads(l) for l in open(RUN+"/trial/foundation_vision_harness_V2/vision/snapshots.jsonl") if l.strip()]
ev=[json.loads(l) for l in open(RUN+"/trial/foundation_vision_harness_V2/events.jsonl") if l.strip()]
t0=ev[0]["at_s"]
print(f"t0 = at_s of first model_request end = {t0:.3f}; request 1 started at t0-26.526 = {-26.526:.3f}")
print(f"{'frame':>5} {'captured':>9} {'generated':>9} {'gen-cap':>8} {'token':>5} {'src_frame':>9} {'revision':>8} {'self':>5} {'objects':>7}  timings")
for r in rows:
    e=r["evidence"]
    print(f"{r['frame_id']:>5} {r['captured_at_s']-t0:>9.3f} {r['generated_at_s']-t0:>9.3f} {r['generated_at_s']-r['captured_at_s']:>8.3f} {e.get('request_token'):>5} {e.get('source_frame_id'):>9} {e.get('revision'):>8} {e.get('identity_counts',{}).get('self'):>5} {len(r.get('objects') or []):>7}  { {k:round(v,2) for k,v in e.get('timings_s',{}).items()} }")
# model request windows
print("\nmodel request windows (start=end-latency):")
for e in ev:
    if e.get("event")=="model_request":
        print(f"  ordinal {e['ordinal']}: start t+{e['at_s']-e['latency_s']-t0:8.3f}  end t+{e['at_s']-t0:8.3f}  latency {e['latency_s']:.2f}s  step {e['step']}")
for e in ev:
    if e.get("event") in ("source_binding","local_reobserve","candidate_unavailable","recovery_handoff","terminal") :
        extra=""
        if e.get("event")=="source_binding": extra=f"source_frame_id={e['source_frame_id']} waited={e['waited']}"
        if e.get("event")=="local_reobserve": extra=f"reason={e['reason']}"
        if e.get("event") in("candidate_unavailable","recovery_handoff"): extra=f"reason={e.get('reason')} scene_age_s={(e.get('evidence') or {}).get('scene_age_s')}"
        print(f"  {e['event']:>20} step {e['step']:>3} t+{e['at_s']-t0:8.3f} {extra}")
