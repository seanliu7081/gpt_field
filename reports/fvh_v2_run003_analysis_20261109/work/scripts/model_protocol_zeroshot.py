"""Zero-shot / leakage hygiene: grep instructions and context for task/benchmark words; check sources of each word."""
import json, re
recs=json.load(open("model_protocol_requests.json"))
RUN="/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003"
task="put the white mug on the left plate and put the yellow and white mug on the right plate"
words=["mug","plate","can","handle","libero","LIBERO","porcelain","white_yellow","red_coffee","chocolate","pudding","living_room","kitchen","scene","bddl","obstacle","t4","t04","yellow","white","left","right","table","agentview","eye_in_hand","robosuite","mujoco","panda","contact","evaluator","truth","success"]
inst=recs[0]["input"][0]["parts"][0]["text"]  # not the instructions; fetch from request file
req1=json.load(open(sorted(__import__('glob').glob(RUN+"/trial/requests/000001-*.request.json"))[0]))
instructions=req1["payload"]["instructions"]
schema=json.dumps(req1["payload"]["text"]["format"]["schema"])
print("INSTRUCTIONS word hits:")
for w in words:
    n=len(re.findall(r"\b"+re.escape(w)+r"\b",instructions,flags=re.I))
    if n: print(f"  {w}: {n}")
print("SCHEMA word hits:")
for w in words:
    n=len(re.findall(re.escape(w),schema,flags=re.I))
    if n: print(f"  {w}: {n}")
print("\nCONTEXT (user text) word hits per request, excluding the task sentence occurrences and model-originated target ids/queries:")
model_terms=set()
for r in recs:
    for m in r["input"]:
        if m["role"]=="user":
            txt=[p["text"] for p in m["parts"] if p["type"]=="input_text"][0]
            d=json.loads(txt)
            ctx=d["context"]
            # collect strings not originating from model: remove scene objects ids/queries (they come from model targets), feedback.segment etc.
            # approach: flatten all string values with their key paths
            hits={}
            def walk(o,path):
                if isinstance(o,dict):
                    for k,v in o.items(): walk(v,path+"."+k)
                elif isinstance(o,list):
                    for i,v in enumerate(o): walk(v,path+f"[{i}]")
                elif isinstance(o,str):
                    for w in ("mug","plate","can","handle","libero","porcelain","red","yellow","white","obstacle"):
                        if re.search(r"\b"+w+r"\b",o,flags=re.I):
                            hits.setdefault(w,[]).append((path,o[:80]))
            walk(d,"")
            print(f"--- request {r['n']} (step {d['step']}):")
            for w,lst in hits.items():
                paths=sorted(set(p for p,_ in lst))
                print(f"   {w}: {len(lst)} hits; paths: {paths[:12]}")
# sanity: do ANY context strings contain BDDL object names from inputs?
bddl=open(RUN+"/inputs/task_bddl_override_custom_task.bddl").read()
names=sorted(set(re.findall(r"[a-z_]+_\d+",bddl)))
print("\nBDDL instance names:",names)
alltext=" ".join(json.dumps(m) for r in recs for m in r["input"])+instructions
for nme in names:
    print(f"  '{nme}' in any request text: {nme in alltext}")
for w in ("porcelain","akita","red_coffee","chocolate","living_room","LIVING_ROOM","libero","LIBERO","bddl","truth","evaluator","contact monitor","forbidden"):
    print(f"  '{w}' in any request text or instructions: {w.lower() in alltext.lower()}")
