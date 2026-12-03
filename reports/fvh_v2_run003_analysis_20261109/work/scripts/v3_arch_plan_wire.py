#!/usr/bin/env python3
"""Wire-level audit of the fifteen V3 runs' model requests (never prints image payloads):
instructions/schema hashes per revision, benchmark-noun and evaluator-leak grep on the
instructions, schema and every request's text fields, context size and history bounds,
request/response timing and token counts. Read-only.
Writes results/v3_arch_plan_wire.json."""
import collections
import glob
import hashlib
import json
import os
import re

RUNS = "/workspace/gpt_field/runs"
SCR = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003"
REV = {
    "t04_can_obstacle_001": "r1", "t04_can_obstacle_006": "r1", "t04_can_obstacle_008": "r1",
    "t08_bottle_obstacle_001": "r1", "t08_bottle_obstacle_004": "r1", "t07_original_001": "r1",
    "t04_can_obstacle_002": "r2", "t04_can_obstacle_009": "r2", "t08_bottle_obstacle_005": "r2",
    "t04_can_obstacle_003": "r3", "t04_can_obstacle_005": "r3", "t04_can_obstacle_007": "r3",
    "t08_bottle_obstacle_002": "r3", "t08_bottle_obstacle_003": "r3",
    "t04_can_obstacle_004": "r4",
}
# task / benchmark nouns (objects and fixtures of LIBERO-10 and the two obstacle variants, plus benchmark names)
NOUNS = ["mug", "plate", "bowl", "can", "bottle", "moka", "pot", "stove", "drawer", "cabinet", "basket", "soup",
         "sauce", "cheese", "butter", "milk", "ketchup", "juice", "book", "caddy", "microwave", "wine", "rack",
         "kitchen", "living room", "study", "libero", "bddl", "robosuite", "mujoco", "simulat", "benchmark",
         "panda", "franka", "obstacle scene", "t04", "t08", "t07", "handle", "table", "red", "white", "yellow"]
LEAK = ["task_success", "libero_success", "raw_success", "strict", "reward", "oracle", "evaluator", "ground_truth",
        "physical_truth", "answer_key", "success_predicates", "simulator_contacts", "scene_object_poses",
        "object_truth", "collision", "forbidden", "contact_points", "bddl", "initial_state"]


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def count_tokens(text, words):
    low = text.lower()
    res = {}
    for w in words:
        n = len(re.findall(r"(?<![a-z_])" + re.escape(w) + r"(?![a-z])", low)) if w.isalpha() else low.count(w)
        if n:
            res[w] = n
    return res


out = {"by_run": {}, "instructions": {}, "schema": {}}
for name, rev in REV.items():
    d = f"{RUNS}/foundation_vision_harness_V3_{name}/trial/requests"
    reqs = sorted(glob.glob(f"{d}/*.request.json"))
    row = {"revision": rev, "n_requests": len(reqs), "instr_sha": collections.Counter(),
           "schema_sha": collections.Counter(), "models": collections.Counter(),
           "effort": collections.Counter(), "store": collections.Counter(),
           "history_items": [], "text_chars": [], "context_chars": [], "image_count": [], "image_detail": collections.Counter(),
           "leak_hits_user_text": collections.Counter(), "leak_hits_history": collections.Counter(),
           "context_keys": collections.Counter(), "fields_keys": collections.Counter(),
           "task_in_text": collections.Counter(), "timeout_s": collections.Counter(),
           "segment_history_len": [], "tool_results_len": [], "queue_remaining_len": [],
           "input_tokens": [], "output_tokens": [], "reasoning_tokens": [], "cached_tokens": [],
           "first_visible_s": [], "transport_elapsed_s": [], "result_status": collections.Counter(),
           "history_chars": [], "billing": collections.Counter(), "retry_flag": collections.Counter(),
           "api_key_fallback_flag": collections.Counter(), "feedback_kinds": collections.Counter(),
           "obstacle_map_source": collections.Counter(), "geometry_chars": []}
    for path in reqs:
        with open(path) as f:
            q = json.load(f)
        p = q["payload"]
        ins = p["instructions"]
        row["instr_sha"][sha(ins)[:12]] += 1
        out["instructions"].setdefault(sha(ins)[:12], {"text": ins, "revisions": set()})["revisions"].add(rev)
        sch = json.dumps(p["text"]["format"]["schema"], sort_keys=True)
        row["schema_sha"][sha(sch)[:12]] += 1
        out["schema"].setdefault(sha(sch)[:12], {"text": sch, "revisions": set()})["revisions"].add(rev)
        row["models"][p["model"]] += 1
        row["effort"][json.dumps(p["reasoning"])] += 1
        row["store"][str(p["store"])] += 1
        row["timeout_s"][str(q.get("timeout_s"))] += 1
        row["billing"][str(q.get("billing"))] += 1
        row["retry_flag"][str(q.get("automatic_request_retry"))] += 1
        row["api_key_fallback_flag"][str(q.get("api_key_fallback"))] += 1
        items = p["input"]
        row["history_items"].append(len(items) - 1)
        hist_chars = 0
        for it in items[:-1]:
            c = it["content"]
            txt = c if isinstance(c, str) else " ".join(x.get("text", "") for x in c if isinstance(x, dict))
            hist_chars += len(txt)
            for k, v in count_tokens(txt, LEAK).items():
                row["leak_hits_history"][k] += v
        row["history_chars"].append(hist_chars)
        user = items[-1]["content"]
        texts = [x["text"] for x in user if x["type"] == "input_text"]
        imgs = [x for x in user if x["type"] == "input_image"]
        row["image_count"].append(len(imgs))
        for im in imgs:
            row["image_detail"][str(im.get("detail"))] += 1
        main = texts[0]
        row["text_chars"].append(sum(len(t) for t in texts))
        for k, v in count_tokens(" ".join(texts), LEAK).items():
            row["leak_hits_user_text"][k] += v
        try:
            fields = json.loads(main)
        except Exception:
            fields = {}
        for k in fields:
            row["fields_keys"][k] += 1
        ctx = fields.get("context", {})
        row["context_chars"].append(len(json.dumps(ctx)))
        row["geometry_chars"].append(len(json.dumps(fields.get("geometry", {}))))
        for k in ctx:
            row["context_keys"][k] += 1
        row["segment_history_len"].append(len(ctx.get("segment_history", [])))
        row["tool_results_len"].append(len(ctx.get("tool_results", [])))
        row["queue_remaining_len"].append(len(ctx.get("queue_remaining", [])))
        row["feedback_kinds"][str((ctx.get("feedback") or {}).get("kind")) + ":" +
                              str((ctx.get("feedback") or {}).get("reason"))[:40]] += 1
        row["obstacle_map_source"][str((ctx.get("obstacle_map") or {}).get("source"))] += 1
        base = path[:-len(".request.json")]
        if os.path.isfile(base + ".response.json"):
            with open(base + ".response.json") as f:
                resp = json.load(f)
            u = resp.get("usage") or {}
            row["input_tokens"].append(u.get("input_tokens"))
            row["output_tokens"].append(u.get("output_tokens"))
            row["reasoning_tokens"].append((u.get("output_tokens_details") or {}).get("reasoning_tokens"))
            row["cached_tokens"].append((u.get("input_tokens_details") or {}).get("cached_tokens"))
        if os.path.isfile(base + ".stream.json"):
            with open(base + ".stream.json") as f:
                st = json.load(f)
            row["first_visible_s"].append(st.get("first_visible_output_s"))
            row["transport_elapsed_s"].append(st.get("elapsed_s"))
        if os.path.isfile(base + ".result.json"):
            with open(base + ".result.json") as f:
                rs = json.load(f)
            row["result_status"][str(rs.get("status"))] += 1
    for k, v in list(row.items()):
        if isinstance(v, collections.Counter):
            row[k] = dict(v)
    out["by_run"][name] = row

# instruction / schema audit
audit = {}
for h, v in out["instructions"].items():
    v["revisions"] = sorted(v["revisions"])
    audit[h] = {"revisions": v["revisions"], "chars": len(v["text"]), "lines": v["text"].count("\n"),
                "noun_hits": count_tokens(v["text"], NOUNS), "leak_hits": count_tokens(v["text"], LEAK)}
sa = {}
for h, v in out["schema"].items():
    v["revisions"] = sorted(v["revisions"])
    sa[h] = {"revisions": v["revisions"], "chars": len(v["text"]),
             "noun_hits": count_tokens(v["text"], NOUNS), "leak_hits": count_tokens(v["text"], LEAK)}
out["instructions_audit"] = audit
out["schema_audit"] = sa
with open(f"{SCR}/results/v3_arch_plan_wire.json", "w") as f:
    json.dump(out, f, indent=1, sort_keys=True, default=list)

print("INSTRUCTIONS variants:")
for h, a in audit.items():
    print(" ", h, a)
print("SCHEMA variants:")
for h, a in sa.items():
    print(" ", h, a)
print()


def rng(xs):
    xs = [x for x in xs if x is not None]
    return (min(xs), max(xs)) if xs else None


for name, r in out["by_run"].items():
    print(name, r["revision"], "n", r["n_requests"], "| instr", r["instr_sha"], "| schema", r["schema_sha"], "| model",
          r["models"], r["effort"], "| store", r["store"], "| timeout", r["timeout_s"])
    print("    history items", rng(r["history_items"]), "hist chars", rng(r["history_chars"]), "| text chars",
          rng(r["text_chars"]), "| ctx chars", rng(r["context_chars"]), "| geometry chars", rng(r["geometry_chars"]),
          "| images", rng(r["image_count"]), r["image_detail"])
    print("    seg_hist len", rng(r["segment_history_len"]), "| tool_results len", rng(r["tool_results_len"]),
          "| queue_remaining", rng(r["queue_remaining_len"]), "| input tok", rng(r["input_tokens"]), "sum",
          sum(x for x in r["input_tokens"] if x), "| output tok sum", sum(x for x in r["output_tokens"] if x),
          "| reasoning sum", sum(x for x in r["reasoning_tokens"] if x), "| cached sum",
          sum(x for x in r["cached_tokens"] if x))
    print("    leak user", r["leak_hits_user_text"], "| leak hist", r["leak_hits_history"], "| result", r["result_status"],
          "| billing", r["billing"], "retry", r["retry_flag"], "fallback", r["api_key_fallback_flag"])
    print("    fields keys", sorted(r["fields_keys"]), "| ctx keys", sorted(r["context_keys"]))
    print("    map source", r["obstacle_map_source"])
