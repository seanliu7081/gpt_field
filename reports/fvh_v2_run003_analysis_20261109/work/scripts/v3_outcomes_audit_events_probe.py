"""Enumerate the vocabulary used in harness events and trace rows across all 15 V3 runs."""
import json, os, collections
RUNS_DIR = "/workspace/gpt_field/runs"
NAMES = ["t04_can_obstacle_%03d" % i for i in range(1, 10)] + ["t08_bottle_obstacle_%03d" % i for i in range(1, 6)] + ["t07_original_001"]
tot = collections.defaultdict(collections.Counter)
for n in NAMES:
    root = f"{RUNS_DIR}/foundation_vision_harness_V3_{n}"
    files = sorted(os.listdir(root + "/trial"))
    ev = [json.loads(l) for l in open(root + "/trial/foundation_vision_harness_V3/events.jsonl")]
    c = collections.Counter(e["event"] for e in ev)
    tr_kinds = collections.Counter()
    with open(root + "/trial/trace.jsonl") as f:
        for line in f:
            # cheap event extraction
            i = line.find('"event":"')
            tr_kinds[line[i + 9: line.find('"', i + 9)]] += 1
    print("==", n, "| trial files:", [x for x in files if not x.startswith("episode")])
    print("   events:", dict(c))
    print("   trace :", dict(tr_kinds))
    for e in ev:
        k = e["event"]
        if k == "segment_result":
            o = e["outcome"]
            tot["segment_result.status/reason"][(o.get("primitive"), o.get("status"), o.get("reason"))] += 1
            evd = o.get("evidence") or {}
            tot["evidence.keys"][tuple(sorted(evd.keys()))[:60]] += 1
            tot["evidence.handoff_kind"][evd.get("handoff_kind")] += 1
            tot["evidence.contact_or_collision_cause"][evd.get("contact_or_collision_cause")] += 1
            for s in evd.get("segments") or []:
                tot["seg.status/reason"][(s.get("skill"), s.get("status"), s.get("reason"))] += 1
                r = s.get("routing")
                if r:
                    tot["routing.keys"][tuple(sorted(r.keys()))] += 1
                    tot["routing.method"][r.get("method")] += 1
                    tot["routing.grid"][json.dumps(r.get("grid"))] += 1
                rt = s.get("route_tracking")
                if rt:
                    tot["route_tracking.status"][rt.get("status")] += 1
        elif k == "handoff":
            tot["handoff.kind/reason"][(e.get("kind"), e.get("reason"))] += 1
        elif k == "model_plan":
            a = e["answer"]
            tot["model_plan.status"][a.get("status")] += 1
            tot["model_plan.keys"][tuple(sorted(a.keys()))] += 1
        elif k == "model_request":
            tot["model_request.kind/status"][(e.get("kind"), e.get("status"))] += 1
        elif k == "candidate_activated":
            r = e["resolved"]
            tot["cand.skill/profile/gripper"][(r.get("skill"), r.get("profile"), r.get("gripper"))] += 1
        elif k == "terminal":
            tot["terminal.kind"][e.get("kind")] += 1
        else:
            tot["other_event:" + k][tuple(sorted(e.keys()))] += 1
for k, c in tot.items():
    print("#####", k)
    for v, m in c.most_common(40):
        print("    ", m, v)
