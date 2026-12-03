"""Per-request input token attribution from response.json usage.attribution (instructions / schema / each message)."""
import json, glob
R="/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003/trial/requests"
for n in range(1,7):
    resp=json.load(open(sorted(glob.glob(f"{R}/{n:06d}-*.response.json"))[0]))
    u=resp["usage"]; att=u.get("attribution",{})
    print(f"=== request {n}: input_tokens={u['input_tokens']} output={u['output_tokens']} reasoning={u['output_tokens_details']['reasoning_tokens']}")
    for k,v in att.get("request_fields",{}).items(): print(f"   request_field {k}: in={v['input_tokens']} cached={v['cached_tokens']}")
    for k,v in att.get("items",{}).items():
        c=v.get("content")
        cdesc=None
        if isinstance(c,list):
            cdesc=[{kk:vv for kk,vv in part.items() if kk in ("type","input_tokens","output_tokens","cached_tokens","detail","width","height")} for part in c]
        print(f"   item {k[:8]}..: in={v['input_tokens']} out={v['output_tokens']} content={cdesc}")
