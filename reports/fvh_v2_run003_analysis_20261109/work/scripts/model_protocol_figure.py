"""Figure: (a) per-request latency actual vs H1-model prediction with components; (b) input-token composition per request."""
import json, glob, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
recs=json.load(open("/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/scripts/model_protocol_requests.json"))
R="/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003/trial/requests"
ns=[r["n"] for r in recs]
act=[r["stream"]["elapsed_s"] for r in recs]
base=[6.75]*6; reas=[0.051*r["usage"]["reasoning_tokens"] for r in recs]; vis=[0.007*r["usage"]["visible_tokens"] for r in recs]; inp=[0.019*r["usage"]["input_tokens"]/1000 for r in recs]
comp={"instructions":[],"schema":[],"images+labels":[],"current context text":[],"history summaries":[]}
for n in ns:
    resp=json.load(open(sorted(glob.glob(f"{R}/{n:06d}-*.response.json"))[0])); att=resp["usage"]["attribution"]
    comp["instructions"].append(att["request_fields"]["instructions"]["input_tokens"]); comp["schema"].append(att["request_fields"]["text.format"]["input_tokens"])
    img=ctx=hist=0
    for k,v in att["items"].items():
        c=v.get("content")
        if v["input_tokens"]==0: continue
        if isinstance(c,list) and len(c)==5: ctx+=c[0]["input_tokens"]; img+=sum(p["input_tokens"] for p in c[1:])
        elif k.startswith("msg_"): hist+=v["input_tokens"]
    comp["images+labels"].append(img); comp["current context text"].append(ctx); comp["history summaries"].append(hist)
fig,ax=plt.subplots(1,2,figsize=(12,4.6))
x=np.arange(6); w=0.38
bottom=np.zeros(6)
for lab,vals,col in (("base 6.75 s",base,"#bbbbbb"),("0.051 s x reasoning tok",reas,"#4c72b0"),("0.007 s x visible tok",vis,"#dd8452"),("0.019 s/1k input tok",inp,"#55a868")):
    ax[0].bar(x-w/2,vals,w,bottom=bottom,label=lab,color=col); bottom+=np.array(vals)
ax[0].bar(x+w/2,act,w,color="#333333",label="actual transport elapsed_s")
for i,(a,p) in enumerate(zip(act,bottom)): ax[0].text(i+w/2,a+0.3,f"{a:.1f}",ha="center",fontsize=8); ax[0].text(i-w/2,p+0.3,f"{p:.1f}",ha="center",fontsize=8)
ax[0].set_xticks(x); ax[0].set_xticklabels([f"req {n}\nstep {r['request_meta']['step']}" for n,r in zip(ns,recs)]); ax[0].set_ylabel("seconds"); ax[0].set_title("Latency: H1 model prediction (stacked) vs actual"); ax[0].legend(fontsize=7,loc="upper center")
bottom=np.zeros(6)
for lab,col in zip(comp,["#bbbbbb","#999999","#8172b2","#dd8452","#4c72b0"]):
    ax[1].bar(x,comp[lab],0.6,bottom=bottom,label=lab,color=col); bottom+=np.array(comp[lab])
for i,t in enumerate(bottom): ax[1].text(i,t+60,str(int(t)),ha="center",fontsize=8)
ax[1].set_xticks(x); ax[1].set_xticklabels([f"req {n}" for n in ns]); ax[1].set_ylabel("input tokens"); ax[1].set_title("Input token composition (usage.attribution)"); ax[1].legend(fontsize=7)
plt.tight_layout(); out="/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/figures/model_protocol_latency_tokens.png"; plt.savefig(out,dpi=130); print("saved",out); print(comp)
