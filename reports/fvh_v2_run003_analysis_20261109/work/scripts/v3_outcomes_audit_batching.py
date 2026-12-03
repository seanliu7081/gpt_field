"""How the batched protocol was actually used: segments per execute call, alternatives per segment, activated candidate index,
segments planned vs executed, measurement statuses."""
import json, collections, statistics
D = json.load(open("/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_runs.json"))
OUT = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_batching.json"
out = {}
tot_seg_planned = tot_seg_exec = 0; cand_hist = collections.Counter(); act_idx = collections.Counter(); batch_hist = collections.Counter()
print("%-9s %-3s exec_calls segs_planned segs_executed mean_batch max_batch | alt>1 segs | activated idx>0 | actions/exec_call | actions/call" % ("run", "rev"))
for n, r in D.items():
    ex = [c for c in r["calls"] if c.get("type") == "execute"]
    planned = sum(c["n_segments"] for c in ex); cands = sum(c["n_candidates"] for c in ex)
    executed = len(r["segments"])
    b = [c["n_segments"] for c in ex]
    for x in b: batch_hist[x] += 1
    multi = sum(1 for s in r["segments"] if (s["n_candidates"] or 1) > 1)
    idx_gt0 = sum(1 for s in r["segments"] if (s["candidate"] or 0) > 0)
    for s in r["segments"]:
        cand_hist[s["n_candidates"]] += 1; act_idx[s["candidate"]] += 1
    tot_seg_planned += planned; tot_seg_exec += executed
    out[n] = {"execute_calls": len(ex), "segments_planned": planned, "candidates_planned": cands, "segments_executed_or_refused": executed,
              "batch_mean": statistics.mean(b), "batch_max": max(b), "segments_with_alternatives": multi, "activated_candidate_index_gt0": idx_gt0,
              "actions_per_execute_call": r["actions_trace"] / len(ex), "actions_per_call": r["actions_trace"] / r["calls_total"]}
    S = n.replace("_can_obstacle", "").replace("_bottle_obstacle", "").replace("_original", "")
    print("%-9s %-3s %5d %8d %8d %10.2f %6d | %5d | %5d | %8.1f | %6.1f" % (S, r["revision"].split("_")[2], len(ex), planned, executed, statistics.mean(b), max(b), multi, idx_gt0,
          r["actions_trace"] / len(ex), r["actions_trace"] / r["calls_total"]))
out["_totals"] = {"segments_planned": tot_seg_planned, "segments_executed_or_refused": tot_seg_exec, "candidates_per_executed_segment_hist": dict(cand_hist),
                  "activated_candidate_index_hist": {str(k): v for k, v in act_idx.items()}, "batch_size_hist": dict(sorted(batch_hist.items()))}
print(out["_totals"])
json.dump(out, open(OUT, "w"), indent=1)
