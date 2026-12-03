"""H1 latency model vs actual: pred = base + 0.051*reasoning + 0.007*visible + 0.019*(input/1000); base in [6.6,6.9]. Visible tokens/s from stream."""
import json
recs=json.load(open("model_protocol_requests.json"))
print(f"{'req':>3} {'in_tok':>6} {'reas':>5} {'vis':>4} | {'transport_s':>11} {'latency_s(evt)':>14} | {'pred6.6':>7} {'pred6.9':>7} {'resid(6.75)':>11} | {'hdr_s':>6} {'first_vis_s':>11} {'gen_s':>6} {'vis_tok/s':>9} {'vis_char/s':>10} {'char/tok':>8}")
tot_pred=0; tot_act=0
evt=json.load(open("/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003/result.json"))["agent_stats"]["model_requests"]
for r in recs:
    u=r["usage"]; s=r["stream"]
    pred_lo=6.6+0.051*u["reasoning_tokens"]+0.007*u["visible_tokens"]+0.019*u["input_tokens"]/1000
    pred_hi=6.9+0.051*u["reasoning_tokens"]+0.007*u["visible_tokens"]+0.019*u["input_tokens"]/1000
    act=s["elapsed_s"]; gen=s["last_visible_output_s"]-s["first_visible_output_s"]
    lat=[e["latency_s"] for e in evt if e["ordinal"]==r["n"]][0]
    tot_pred+=(pred_lo+pred_hi)/2; tot_act+=act
    print(f"{r['n']:>3} {u['input_tokens']:>6} {u['reasoning_tokens']:>5} {u['visible_tokens']:>4} | {act:>11.2f} {lat:>14.2f} | {pred_lo:>7.2f} {pred_hi:>7.2f} {act-(pred_lo+pred_hi)/2:>11.2f} | {s['headers_received_s']:>6.2f} {s['first_visible_output_s']:>11.2f} {gen:>6.2f} {u['visible_tokens']/gen if gen>0 else float('nan'):>9.1f} {s['visible_characters']/gen if gen>0 else float('nan'):>10.1f} {s['visible_characters']/u['visible_tokens']:>8.2f}")
print(f"sum transport {tot_act:.2f}s, sum predicted(mid) {tot_pred:.2f}s, ratio {tot_act/tot_pred:.2f}")
# time to first visible token vs reasoning tokens: fit
import numpy as np
x=np.array([r["usage"]["reasoning_tokens"] for r in recs],float); y=np.array([r["stream"]["first_visible_output_s"]-r["stream"]["headers_received_s"] for r in recs])
A=np.vstack([x,np.ones_like(x)]).T; coef=np.linalg.lstsq(A,y,rcond=None)[0]
print("fit (first_visible - headers) = a*reasoning + b :", coef, " residuals:", np.round(y-A@coef,2))
# wall-clock accounting: sum model latency vs online wall
online=208.38732438883744
print("sum event latency_s:",round(sum(e["latency_s"] for e in evt),2),"=",round(100*sum(e["latency_s"] for e in evt)/online,1),"% of online wall",online)
