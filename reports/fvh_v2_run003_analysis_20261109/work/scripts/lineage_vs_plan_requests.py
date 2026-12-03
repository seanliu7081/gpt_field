"""Summarise the 6 model requests of V2 run 003: status/why/segments, usage, context size, instruction hash (read-only)."""
import json, glob, os, hashlib
RUN = "/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003/trial/requests"
reqs = sorted(glob.glob(RUN + "/*.request.json"))
for rq in reqs:
    base = rq[:-len(".request.json")]
    R = json.load(open(rq))
    print("=" * 100)
    print(os.path.basename(rq))
    print("top keys:", list(R.keys()))
    payload = R.get("payload", {})
    print("payload keys:", list(payload.keys()))
    instr = payload.get("instructions", "")
    print("instructions chars", len(instr), "sha", hashlib.sha256(instr.encode()).hexdigest()[:12])
    inp = payload.get("input", [])
    print("input messages", len(inp), "roles", [m.get("role") for m in inp])
    # last user message content
    user = inp[-1]
    texts = []; imgs = 0
    for part in user.get("content", []):
        if part.get("type") in ("input_text", "text"):
            texts.append(part.get("text", ""))
        elif part.get("type") == "input_image":
            imgs += 1
    print("user text chars", sum(len(t) for t in texts), "images", imgs)
    # parse context json from text if possible
    for t in texts:
        if t.lstrip().startswith("{"):
            try:
                ctx = json.loads(t)
                c = ctx.get("context", ctx)
                sc = c.get("scene", {})
                print("  step", ctx.get("step"), "frame_id", ctx.get("frame_id"), "scene frame", sc.get("frame_id"), "age_s", sc.get("age_s"),
                      "objects", [(o["id"], o["status"], o.get("position_error_m"), o.get("bounds_m")) for o in sc.get("objects", [])][:6])
                print("  feedback reason:", (c.get("feedback") or {}).get("reason"), "| keys:", list((c.get("feedback") or {}).keys()))
                print("  segment_history len", len(c.get("segment_history", [])), "queue_remaining", len(c.get("queue_remaining", [])), "current_segment", (c.get("current_segment") or {}).get("id"))
                print("  timing", c.get("timing"))
            except Exception as e:
                print("  ctx parse fail", e, t[:300])
        else:
            print("  text:", t[:200].replace("\n", " "))
    # response
    rs = base + ".response.json"
    if os.path.exists(rs):
        S = json.load(open(rs))
        print("response keys:", list(S.keys())[:20])
        resp = S.get("response", S)
        usage = resp.get("usage") if isinstance(resp, dict) else None
        if usage is None and isinstance(S, dict):
            usage = S.get("usage")
        print("usage:", usage)
        # find output text
        out = resp.get("output") if isinstance(resp, dict) else None
        text = None
        if isinstance(out, list):
            for item in out:
                if item.get("type") == "message":
                    for part in item.get("content", []):
                        if part.get("type") == "output_text":
                            text = part.get("text")
        if text:
            try:
                plan = json.loads(text)
                print("  status:", plan.get("status"), "| why:", plan.get("why"))
                print("  targets:", [(t.get("id"), t.get("role"), t.get("parent_id"), t.get("region_pixels")) for t in plan.get("targets", [])])
                for s in plan.get("segments", []):
                    print("   seg obj=%s anchor=%s mode=%s ckpt=%s grounding=%s cands=%s" % (s.get("object"), s.get("anchor"), s.get("contact_mode"), s.get("checkpoint"), s.get("grounding"), [(c.get("skill"), c.get("xyz_m"), c.get("profile"), c.get("quaternion_wxyz")) for c in s.get("candidates", [])]))
                print("  completion_conditions:", plan.get("completion_conditions"))
            except Exception as e:
                print("  output text (raw):", text[:1500])
    rr = base + ".result.json"
    if os.path.exists(rr):
        T = json.load(open(rr))
        print("result keys:", list(T.keys())[:30])
        for k in ("status", "error", "error_type", "reason", "message", "repair", "elapsed_s"):
            if k in T:
                v = T[k]
                print("  result.%s:" % k, (json.dumps(v, ensure_ascii=False)[:800] if not isinstance(v, str) else v[:800]))
