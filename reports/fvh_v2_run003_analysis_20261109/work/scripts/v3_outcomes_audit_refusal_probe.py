import json, os, sys
sys.path.insert(0, "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/scripts")
from v3_outcomes_audit_schema import show
RUNS_DIR = "/workspace/gpt_field/runs"
NAMES = ["t04_can_obstacle_%03d" % i for i in range(1, 10)] + ["t08_bottle_obstacle_%03d" % i for i in range(1, 6)] + ["t07_original_001"]
shown = 0
for n in NAMES:
    root = f"{RUNS_DIR}/foundation_vision_harness_V3_{n}"
    ev = [json.loads(l) for l in open(root + "/trial/foundation_vision_harness_V3/events.jsonl")]
    for i, e in enumerate(ev):
        if e["event"] == "candidate_failed":
            o = e["outcome"]
            evd = o.get("evidence") or {}
            segs = evd.get("segments") or []
            print(n, "candidate_failed step", e["step"], "online_s %.1f" % e["online_s"], "cand", e["candidate"], "seg", e["segment"].get("id"),
                  "| outcome", o.get("status"), o.get("reason"), "actions", o.get("actions"), "| detail", str(evd.get("detail"))[:300])
            for s in segs:
                print("      seg", s.get("index"), s.get("skill"), s.get("status"), s.get("reason"), "routing" in s, "rt" in s, {k: s[k] for k in s if k in ("detail", "route_error", "error")})
            if shown < 1:
                shown += 1
                show(e, maxdepth=6)
        if e["event"] == "segment_result" and e["outcome"].get("reason") == "route_unavailable":
            o = e["outcome"]; evd = o.get("evidence") or {}
            print(n, "segment_result route_unavailable step", e["step"], "online_s %.1f" % e["online_s"], "seg", e["segment"].get("id"), "actions", o.get("actions"), "| detail", str(evd.get("detail"))[:300])
            for s in evd.get("segments") or []:
                rt = s.get("route_tracking") or {}
                print("      seg", s.get("index"), s.get("skill"), s.get("status"), s.get("reason"), "rt.status", rt.get("status"), {k: (v if not isinstance(v, (list, dict)) else "...") for k, v in rt.items()})
        if e["event"] == "handoff" and e.get("reason") == "route_unavailable":
            print(n, "handoff route_unavailable step", e["step"], "online_s %.1f" % e["online_s"], "remaining", e.get("remaining_segment_ids"), "| seg", (e.get("segment") or {}).get("id") if isinstance(e.get("segment"), dict) else e.get("segment"))
