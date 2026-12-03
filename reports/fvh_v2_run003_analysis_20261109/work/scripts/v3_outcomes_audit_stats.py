"""Run-to-run variation, between-revision contrasts, sample-size arithmetic and the service-speed confound check."""
import json, math, itertools, statistics
import numpy as np
P = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_runs.json"
OUT = "/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/v3_outcomes_audit_stats.json"
D = json.load(open(P))
S = lambda n: n.replace("_can_obstacle", "").replace("_bottle_obstacle", "").replace("_original", "")
CELLS = {
    "T04 r1": ["t04_can_obstacle_001", "t04_can_obstacle_006", "t04_can_obstacle_008"],
    "T04 r2": ["t04_can_obstacle_002", "t04_can_obstacle_009"],
    "T04 r3": ["t04_can_obstacle_003", "t04_can_obstacle_005", "t04_can_obstacle_007"],
    "T04 r4": ["t04_can_obstacle_004"],
    "T08 r1": ["t08_bottle_obstacle_001", "t08_bottle_obstacle_004"],
    "T08 r2": ["t08_bottle_obstacle_005"],
    "T08 r3": ["t08_bottle_obstacle_002", "t08_bottle_obstacle_003"],
    "T07 r1": ["t07_original_001"],
}
out = {"cells": {}}
def sd(x):
    return statistics.stdev(x) if len(x) > 1 else None
METRICS = {"online_s": lambda r: r["online_wall_s_result"], "calls": lambda r: r["calls_total"], "actions": lambda r: r["actions_trace"],
           "model_s": lambda r: r["model_s_sum_events"], "non_model_s": lambda r: r["online_wall_s_result"] - r["model_s_sum_events"],
           "latency_mean_s": lambda r: r["latency_mean_s"], "reasoning_tokens": lambda r: r["reasoning_tokens_sum"],
           "output_tokens": lambda r: r["output_tokens_sum"], "contact_actions": lambda r: r["actions_by_profile"].get("contact_motion", 0),
           "transit_actions": lambda r: r["actions_by_profile"].get("transit_motion", 0)}
print("=== WITHIN-CELL SPREAD")
for cell, names in CELLS.items():
    rec = {"runs": names, "n": len(names), "status": [D[n]["status"] for n in names],
           "raw_at_terminal": [D[n]["flags_recomputed"]["raw_at_terminal"] for n in names],
           "combined": [D[n]["flags_recomputed"]["combined"] for n in names],
           "first_raw_s": [(D[n]["first_raw_trace_row"] or {}).get("online_wall_s") for n in names]}
    for m, f in METRICS.items():
        v = [f(D[n]) for n in names]
        rec[m] = {"values": v, "min": min(v), "max": max(v), "range": max(v) - min(v), "mean": sum(v) / len(v), "sd": sd(v),
                  "cv": (sd(v) / (sum(v) / len(v))) if len(v) > 1 else None}
    out["cells"][cell] = rec
    o = rec["online_s"]
    print("%-7s n=%d status %s raw %s combined %s" % (cell, len(names), rec["status"], rec["raw_at_terminal"], rec["combined"]))
    for m in ("online_s", "model_s", "non_model_s", "calls", "actions", "latency_mean_s", "reasoning_tokens", "contact_actions", "transit_actions"):
        x = rec[m]
        print("        %-16s %s  range %.1f mean %.1f sd %s cv %s" % (m, [round(v, 1) for v in x["values"]], x["range"], x["mean"],
              "-" if x["sd"] is None else "%.1f" % x["sd"], "-" if x["cv"] is None else "%.1f%%" % (100 * x["cv"])))

# ---- pooled within-cell CV of online time (finish runs only; user-stopped cell reported separately)
def pooled_cv(cells, metric="online_s", log=False):
    num = 0.0; df = 0
    for c in cells:
        v = out["cells"][c][metric]["values"]
        if len(v) < 2:
            continue
        if log:
            lv = [math.log(x) for x in v]; m = sum(lv) / len(lv)
            num += sum((x - m) ** 2 for x in lv)
        else:
            m = sum(v) / len(v)
            num += sum(((x - m) / m) ** 2 for x in v)
        df += len(v) - 1
    return math.sqrt(num / df), df
fin_cells = ["T04 r1", "T04 r2", "T04 r3", "T08 r1"]
cv_rel, df = pooled_cv(fin_cells)
cv_log, _ = pooled_cv(fin_cells, log=True)
cv_all, df_all = pooled_cv(fin_cells + ["T08 r3"])
out["pooled_cv_online_finish_cells"] = {"cv_relative": cv_rel, "cv_log": cv_log, "df": df, "cells": fin_cells}
out["pooled_cv_online_incl_user_stopped"] = {"cv_relative": cv_all, "df": df_all}
print("\npooled within-cell CV of online time (finish cells %s): relative %.3f, log-scale %.3f, df %d; incl. user-stopped T08 r3: %.3f (df %d)" % (fin_cells, cv_rel, cv_log, df, cv_all, df_all))
# sample size: two-sided alpha .05, power .8, detect delta = 20 % of the mean; difference of two independent runs has sd sqrt(2)*sigma
za, zb = 1.959964, 0.841621
def n_pairs(cv, delta=0.20, zb_=zb):
    return (za + zb_) ** 2 * 2 * cv ** 2 / delta ** 2
ss = {}
for label, cv in (("pooled_finish_cells", cv_rel), ("r1_T04_only", out["cells"]["T04 r1"]["online_s"]["cv"]), ("r3_T04_only", out["cells"]["T04 r3"]["online_s"]["cv"]),
                  ("r1_T08_only", out["cells"]["T08 r1"]["online_s"]["cv"]), ("pooled_incl_user_stopped", cv_all)):
    ss[label] = {"cv": cv, "n_pairs_power80": n_pairs(cv), "n_pairs_power90": n_pairs(cv, zb_=1.281552), "n_pairs_power50": n_pairs(cv, zb_=0.0)}
    print("  sample size for 20%% time difference: %-26s cv %.3f -> pairs (power .8) %.1f, (power .9) %.1f, (power .5) %.1f" % (label, cv, ss[label]["n_pairs_power80"], ss[label]["n_pairs_power90"], ss[label]["n_pairs_power50"]))
out["sample_size_20pct"] = ss
# minimum detectable difference with 1 pair, 2 pairs, 3 pairs at power .8
mdd = {k: (za + zb) * math.sqrt(2) * cv_rel / math.sqrt(k) for k in (1, 2, 3, 5, 10)}
out["min_detectable_rel_diff_power80_by_pairs"] = mdd
print("  minimum detectable relative difference (power .8) by number of pairs:", {k: round(v, 3) for k, v in mdd.items()})

# ---- between-revision contrasts
print("\n=== BETWEEN-REVISION CONTRASTS (online s)")
def welch(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    if len(a) < 2 or len(b) < 2:
        return None
    va, vb = statistics.variance(a), statistics.variance(b)
    se = math.sqrt(va / len(a) + vb / len(b))
    t = (mb - ma) / se
    dfw = (va / len(a) + vb / len(b)) ** 2 / ((va / len(a)) ** 2 / (len(a) - 1) + (vb / len(b)) ** 2 / (len(b) - 1))
    return {"t": t, "df": dfw, "se": se}
def tcdf(t, df):
    # Student t CDF via regularised incomplete beta (numerical integration; adequate for reporting)
    x = df / (df + t * t)
    # integrate t-density numerically
    from math import gamma
    c = gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * gamma(df / 2))
    xs = np.linspace(-60, t, 400001)
    return float(np.trapz(c * (1 + xs ** 2 / df) ** (-(df + 1) / 2), xs))
contr = {}
for task, pairs in (("T04", [("r1", "r2"), ("r2", "r3"), ("r1", "r3"), ("r3", "r4"), ("r1", "r4")]), ("T08", [("r1", "r2"), ("r1", "r3"), ("r2", "r3")])):
    for a, b in pairs:
        for metric in ("online_s", "model_s", "non_model_s", "actions", "calls"):
            va = out["cells"]["%s %s" % (task, a)][metric]["values"]; vb = out["cells"]["%s %s" % (task, b)][metric]["values"]
            ma, mb = sum(va) / len(va), sum(vb) / len(vb)
            overlap = not (min(vb) > max(va) or min(va) > max(vb))
            w = welch(va, vb)
            # spread reference: pooled sd of the two cells where available, else the sd of the cell that has replicates
            sds = [(statistics.variance(v), len(v) - 1) for v in (va, vb) if len(v) > 1]
            psd = math.sqrt(sum(v * d for v, d in sds) / sum(d for v, d in sds)) if sds else None
            rec = {"a": va, "b": vb, "mean_a": ma, "mean_b": mb, "diff": mb - ma, "rel_diff": (mb - ma) / ma, "ranges_overlap": overlap,
                   "pooled_within_sd": psd, "diff_over_pooled_sd": (mb - ma) / psd if psd else None, "welch": w}
            if w:
                p = 2 * (1 - tcdf(abs(w["t"]), w["df"]))
                rec["welch_p_two_sided"] = p
            contr["%s %s->%s %s" % (task, a, b, metric)] = rec
            if metric in ("online_s", "actions", "calls", "model_s"):
                print("%s %s->%s %-11s mean %.1f -> %.1f diff %+.1f (%+.0f%%) ranges_overlap=%s pooled within-sd %s diff/sd %s%s" % (
                    task, a, b, metric, ma, mb, mb - ma, 100 * (mb - ma) / ma, overlap, "-" if psd is None else "%.1f" % psd,
                    "-" if psd is None else "%.2f" % ((mb - ma) / psd), "" if not w else "  Welch t=%.2f df=%.1f p=%.3f" % (w["t"], w["df"], rec["welch_p_two_sided"])))
out["contrasts"] = contr

# success: Fisher exact for 2x2 tables
def fisher(a, b, c, d):
    from math import comb
    n = a + b + c + d; r1 = a + b; c1 = a + c
    def p(x):
        return comb(c1, x) * comb(n - c1, r1 - x) / comb(n, r1)
    p0 = p(a)
    lo, hi = max(0, r1 - (n - c1)), min(r1, c1)
    return sum(p(x) for x in range(lo, hi + 1) if p(x) <= p0 + 1e-12)
succ = {}
print("\n=== SUCCESS COUNTS")
for task in ("T04", "T08"):
    for flag in ("raw_at_terminal", "combined"):
        cells = [c for c in CELLS if c.startswith(task)]
        tab = {c: (sum(out["cells"][c][flag]), len(out["cells"][c][flag])) for c in cells}
        succ["%s %s" % (task, flag)] = tab
        print(task, flag, {c: "%d/%d" % v for c, v in tab.items()})
        for a, b in itertools.combinations(cells, 2):
            (sa, na), (sb, nb) = tab[a], tab[b]
            pf = fisher(sa, na - sa, sb, nb - sb)
            succ["%s %s fisher %s vs %s" % (task, flag, a, b)] = pf
            print("      Fisher exact %s vs %s: p = %.3f" % (a, b, pf))
out["success"] = succ
allr = list(D.values())
out["overall"] = {"runs": len(allr), "finish": sum(1 for r in allr if r["status"] == "finish"), "user_stop": sum(1 for r in allr if r["status"] == "user_stop"),
                  "raw_at_terminal": sum(1 for r in allr if r["flags_recomputed"]["raw_at_terminal"]),
                  "combined": sum(1 for r in allr if r["flags_recomputed"]["combined"]),
                  "strict_at_terminal": sum(1 for r in allr if r["flags_recomputed"]["strict_at_terminal"]),
                  "strict_after_hold": sum(1 for r in allr if r["flags_recomputed"]["strict_after_hold"])}
print("overall:", out["overall"])

# ---- service speed: per-call pooled regression
print("\n=== SERVICE SPEED")
rows = []
for n, r in D.items():
    for c in r["calls"]:
        if c.get("output_tokens") is None or c.get("st_completion_s") is None:
            continue
        vis = c["output_tokens"] - c["reasoning_tokens"]
        rows.append((n, c["latency_s"], c["reasoning_tokens"], vis, c["input_tokens"], c["st_headers_received_s"],
                     (c["st_first_visible_output_s"] - c["st_first_event_s"]) if c.get("st_first_visible_output_s") is not None else None,
                     (c["st_last_visible_output_s"] - c["st_first_visible_output_s"]) if c.get("st_first_visible_output_s") is not None else None,
                     c["type"], c["st_elapsed_s"]))
names = [x[0] for x in rows]
y = np.array([x[1] for x in rows]); reas = np.array([x[2] for x in rows], float); vis = np.array([x[3] for x in rows], float); inp = np.array([x[4] for x in rows], float)
X = np.c_[np.ones(len(y)), reas, vis]
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
pred = X @ beta; resid = y - pred
r2 = 1 - resid.var() / y.var()
out["latency_regression"] = {"n_calls": len(y), "intercept_s": float(beta[0]), "s_per_reasoning_token": float(beta[1]), "s_per_visible_token": float(beta[2]), "r2": float(r2),
                             "resid_sd_s": float(resid.std(ddof=3)), "max_abs_latency_minus_stream_elapsed_s": float(max(abs(x[1] - x[9]) for x in rows))}
print("pooled OLS over %d calls: latency = %.2f + %.4f*reasoning_tokens + %.4f*visible_tokens ; R2 = %.3f ; resid sd %.2f s" % (len(y), beta[0], beta[1], beta[2], r2, resid.std(ddof=3)))
print("max |event latency - stream elapsed| = %.3f s" % out["latency_regression"]["max_abs_latency_minus_stream_elapsed_s"])
per = {}
print("%-8s %-4s %5s %8s %8s %8s %9s %9s %9s %8s %8s %8s %7s" % ("run", "rev", "calls", "model_s", "pred_s", "excess_s", "excess/call", "reas/call", "vis/call", "vis_tps", "out_tps", "hdr/call", "UTC"))
for n, r in D.items():
    idx = [i for i, nm in enumerate(names) if nm == n]
    act = float(y[idx].sum()); pr = float(pred[idx].sum())
    s = r["stream"]
    per[n] = {"revision": r["revision"], "calls": len(idx), "model_s": act, "predicted_model_s_pooled_rates": pr, "excess_s": act - pr, "excess_per_call_s": (act - pr) / len(idx),
              "reasoning_per_call": float(reas[idx].mean()), "visible_per_call": float(vis[idx].mean()), "input_per_call": float(inp[idx].mean()),
              "visible_tps_window": s["visible_tokens_per_s_visible_window"], "output_tps_generation": s["output_tokens_per_s_generation"],
              "reasoning_tps_pre_visible": s["reasoning_tokens_per_s_pre_visible"],
              "headers_wait_per_call_s": s["sum_headers_wait_s"] / len(idx), "latency_mean_s": r["latency_mean_s"], "latency_median_s": r["latency_median_s"],
              "online_s": r["online_wall_s_result"], "started": r["first_call_started_at"]}
    print("%-8s %-4s %5d %8.1f %8.1f %+8.1f %+9.2f %9.1f %9.1f %8.1f %8.1f %8.2f %7s" % (S(n), r["revision"].split("_")[2], len(idx), act, pr, act - pr, (act - pr) / len(idx),
          reas[idx].mean(), vis[idx].mean(), s["visible_tokens_per_s_visible_window"], s["output_tokens_per_s_generation"], s["sum_headers_wait_s"] / len(idx), r["first_call_started_at"][5:16]))
out["service_speed_per_run"] = per
# correlations across the 15 runs
def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(a, b)[0, 1])
def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return corr(ra, rb)
keys = list(per)
lat = [per[k]["latency_mean_s"] for k in keys]; onl = [per[k]["online_s"] for k in keys]
cors = {}
for nm, v in (("reasoning_per_call", [per[k]["reasoning_per_call"] for k in keys]), ("visible_per_call", [per[k]["visible_per_call"] for k in keys]),
              ("visible_tps_window", [per[k]["visible_tps_window"] for k in keys]), ("output_tps_generation", [per[k]["output_tps_generation"] for k in keys]),
              ("headers_wait_per_call_s", [per[k]["headers_wait_per_call_s"] for k in keys]), ("excess_per_call_s", [per[k]["excess_per_call_s"] for k in keys])):
    cors[nm] = {"pearson_vs_latency_mean": corr(lat, v), "spearman_vs_latency_mean": spearman(lat, v), "pearson_vs_online": corr(onl, v), "spearman_vs_online": spearman(onl, v)}
    print("corr(mean latency, %-24s) pearson %+.2f spearman %+.2f | corr(online, .) pearson %+.2f spearman %+.2f" % (nm, cors[nm]["pearson_vs_latency_mean"], cors[nm]["spearman_vs_latency_mean"], cors[nm]["pearson_vs_online"], cors[nm]["spearman_vs_online"]))
# same excluding the 1041 s user-stopped outlier
k2 = [k for k in keys if k != "t08_bottle_obstacle_002"]
for nm in ("reasoning_per_call", "visible_tps_window", "output_tps_generation"):
    v = [per[k][nm] for k in k2]; l2 = [per[k]["latency_mean_s"] for k in k2]
    cors[nm + "_excl_t08_002"] = {"pearson_vs_latency_mean": corr(l2, v), "spearman_vs_latency_mean": spearman(l2, v)}
    print("   excl. t08_002: corr(mean latency, %-22s) pearson %+.2f spearman %+.2f" % (nm, cors[nm + "_excl_t08_002"]["pearson_vs_latency_mean"], cors[nm + "_excl_t08_002"]["spearman_vs_latency_mean"]))
out["service_speed_correlations"] = cors
# decomposition of latency differences for the matched pairs: token effect at pooled rates vs residual (service/other)
print("\nmatched-pair decomposition of model seconds (pooled per-token rates):")
dec = {}
for a, b in (("t04_can_obstacle_008", "t04_can_obstacle_009"), ("t08_bottle_obstacle_004", "t08_bottle_obstacle_005"),
             ("t04_can_obstacle_008", "t04_can_obstacle_007"), ("t04_can_obstacle_009", "t04_can_obstacle_007"), ("t08_bottle_obstacle_004", "t08_bottle_obstacle_003")):
    A, B = per[a], per[b]
    d_model = B["model_s"] - A["model_s"]
    d_calls = beta[0] * (B["calls"] - A["calls"])
    d_reas = beta[1] * (B["reasoning_per_call"] * B["calls"] - A["reasoning_per_call"] * A["calls"])
    d_vis = beta[2] * (B["visible_per_call"] * B["calls"] - A["visible_per_call"] * A["calls"])
    d_res = B["excess_s"] - A["excess_s"]
    dec["%s->%s" % (S(a), S(b))] = {"delta_model_s": d_model, "from_call_count": float(d_calls), "from_reasoning_tokens": float(d_reas), "from_visible_tokens": float(d_vis), "residual_service_or_other": d_res}
    print("  %s -> %s: d(model s) %+.1f = calls %+.1f + reasoning tokens %+.1f + visible tokens %+.1f + residual %+.1f" % (S(a), S(b), d_model, d_calls, d_reas, d_vis, d_res))
out["matched_pair_latency_decomposition"] = dec
json.dump(out, open(OUT, "w"), indent=1)
print("wrote", OUT)
