"""Regenerate w1/model_protocol_feedback_req{1..6}.json from the request payloads and
print compact verbatim excerpts of the feedback the model received at requests 4, 5, 6.
Run: /workspace/gpt_field/.venv-foundation-vision/bin/python -I model_protocol_feedback_dump.py
"""
import glob, json, os
RUN = "/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003"
OUT = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/w1"
os.makedirs(OUT, exist_ok=True)

def context_of(path):
    payload = json.load(open(path))["payload"]
    text = [c for c in payload["input"][-1]["content"] if c.get("type") == "input_text"][0]["text"]
    return json.loads(text)["context"]

for n, path in enumerate(sorted(glob.glob(f"{RUN}/trial/requests/*.request.json")), 1):
    ctx = context_of(path)
    fb = ctx.get("feedback")
    dst = f"{OUT}/model_protocol_feedback_req{n}.json"
    old = json.load(open(dst)) if os.path.exists(dst) else None
    with open(dst, "w") as f:
        json.dump(fb, f, indent=1, ensure_ascii=False)
    s = json.dumps(fb, ensure_ascii=False)
    print(f"request {n}: step {ctx['step']} feedback.reason={fb.get('reason')!r} chars={len(s)} "
          f"(= {100*len(s)/len(json.dumps(ctx, ensure_ascii=False)):.0f}% of context) unchanged_vs_previous_file={old == fb}")

def excerpt(n):
    fb = json.load(open(f"{OUT}/model_protocol_feedback_req{n}.json"))
    ev = fb["evidence"]
    print(f"\n--- request {n} feedback excerpt (keys verbatim; lists shortened) ---")
    print(json.dumps({"reason": fb["reason"], "evidence.reason": ev.get("reason"),
                      "evidence.scene_identity_counts": ev.get("scene_identity_counts"),
                      "evidence.scene_age_s": ev.get("scene_age_s"),
                      "evidence.filter_status": ev.get("filter_status")}, ensure_ascii=False))
    for i, opt in enumerate(ev.get("rejected_options", [])):
        det = opt.get("detail", {})
        conflicts = det.get("conflicts", {})
        parts = sorted({k.split("|")[0] for k in conflicts})
        ov = [round(v, 4) for v in conflicts.values()]
        exs = det.get("examples") or det.get("entered") or []
        ex_s = [{k: (round(v, 4) if isinstance(v, float) else [round(x, 3) for x in v] if isinstance(v, list) else v)
                 for k, v in e.items() if k in ("part", "kind", "point_object_id", "owner", "point_world_m", "overlap_m", "sigma_m", "reason")}
                for e in exs]
        print(json.dumps({"option": opt["option"], "reason": opt["reason"], "detail.reason": det.get("reason"),
                          "detail.safe": det.get("safe"), "conflict_parts": parts,
                          "overlap_m_range": [min(ov), max(ov)] if ov else None,
                          "n_conflict_cells": len(conflicts), "nearby": det.get("nearby"), "existing": det.get("existing"),
                          "examples": ex_s}, ensure_ascii=False))
    print("segment.candidates:", json.dumps(fb["segment"]["candidates"], ensure_ascii=False))
    print("remaining_segments:", len(fb.get("remaining_segments", [])), "| payload:", json.dumps(fb.get("payload")))

for n in (4, 5, 6):
    excerpt(n)

# Words/keys that would have told the model about the stale/expired regimes (grep over the six context texts)
texts = []
for path in sorted(glob.glob(f"{RUN}/trial/requests/*.request.json")):
    payload = json.load(open(path))["payload"]
    texts.append(payload["instructions"] + "\n" + [c for c in payload["input"][-1]["content"] if c.get("type") == "input_text"][0]["text"])
for w in ("stale", "scene_age_s", "unknown_command_m", "0.005", "expire", "20 s", "5 s", "age"):
    print(f"'{w}' occurrences per request:", [t.count(w) for t in texts])
