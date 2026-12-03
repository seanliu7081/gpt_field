"""Perception publish latency per job and source-binding ages for V2 run 003 (read-only)."""
import json
RUN = "/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003"
rows = [json.loads(l) for l in open(RUN + "/trial/foundation_vision_harness_V2/vision/snapshots.jsonl")]
print("jobs", len(rows))
sub = {"segmentation_s": 0., "depth_s": 0., "geometry_s": 0.}
print("rev | frame | captured_at | generated_at | publish_latency_s (generated-captured) | sam | da3 | geom | cache(depth,seg)")
by_token = {}
for r in rows:
    ev = r["evidence"]; t = ev["timings_s"]; lat = r["generated_at_s"] - r["captured_at_s"]
    for k in sub: sub[k] += t.get(k, 0.)
    by_token[ev["revision"]] = r
    print("%3d | %3d | %.3f | %.3f | %6.3f | %.2f | %.2f | %.2f | %s" % (ev["revision"], r["frame_id"], r["captured_at_s"], r["generated_at_s"], lat, t.get("segmentation_s", 0), t.get("depth_s", 0), t.get("geometry_s", 0), (ev["inference_cache"]["depth_hit"], ev["inference_cache"]["segmentation_hit"])))
print("subtimer totals", {k: round(v, 2) for k, v in sub.items()}, "sum %.2f" % sum(sub.values()))
fresh = [r["generated_at_s"] - r["captured_at_s"] for r in rows if r["frame_id"] in (4, 6, 16, 26, 36, 59) ]
print("publish latency for frames refreshed without an intervening model call (4,6,16,26,36,59): %s" % [round(x, 2) for x in fresh])
# source bindings from events
ev = [json.loads(l) for l in open(RUN + "/trial/foundation_vision_harness_V2/events.jsonl")]
binds = [e for e in ev if e["event"] == "source_binding"]
print("\nsource bindings: step, source_frame_id, waited, scene age at binding (binding at_s - captured_at of that frame's latest revision before binding)")
for b in binds:
    cands = [r for r in rows if r["frame_id"] == b["source_frame_id"] and r["generated_at_s"] <= b["at_s"] + 1e-3]
    r = cands[-1] if cands else None
    age = None if r is None else b["at_s"] - r["captured_at_s"]
    print("  step %2d frame %2d waited=%s age_at_binding=%s publish_latency=%s" % (b["step"], b["source_frame_id"], b["waited"], None if age is None else round(age, 2), None if r is None else round(r["generated_at_s"] - r["captured_at_s"], 2)))
# model calls and the frames captured before them
calls = [e for e in ev if e["event"] == "model_request"]
print("\nmodel requests: ordinal, step, latency_s, ok, error")
for c in calls:
    print("  %d step %2d %.2f s ok=%s %s" % (c["ordinal"], c["step"], c["latency_s"], c["ok"], c["error_type"]))
print("total model latency %.2f over %d calls; mean %.2f" % (sum(c["latency_s"] for c in calls), len(calls), sum(c["latency_s"] for c in calls) / len(calls)))
# expiry events
for e in ev:
    if e["event"] in ("local_reobserve", "recovery_handoff", "candidate_unavailable", "terminal") and ("scene_expired" in json.dumps(e.get("reason", "")) or "scene_expired" in json.dumps(e.get("evidence", {}))[:400]):
        print("expiry-related:", e["event"], "step", e["step"], "at_s %.3f" % e["at_s"], "reason", e.get("reason"), "age", (e.get("evidence") or {}).get("scene_age_s"), "fps", e.get("blocker_fingerprints"))
