"""T00 collision-benchmark baseline (V3 r1, 10 episodes): what triggers each model call, and where online time goes."""
import json, os, collections, statistics as st
ROOT = '/workspace/gpt_field/runs'
RUNS = ['ep000_001','ep001_001','ep002_001','ep003_001','ep004_001','ep005_001','ep006_001','ep007_001','ep008_002','ep009_001']
tot = collections.Counter(); tot_s = collections.Counter(); allcalls = 0; allmodel = 0.0; allonline = 0.0; alltool = 0.0
segs_per_exec = []; executed_before_handoff = []; remaining_at_handoff = []
per = []
for r in RUNS:
    d = f'{ROOT}/foundation_vision_harness_V3_r1_libero10_collision_t00_{r}'
    res = json.load(open(d + '/result.json'))
    ev = [json.loads(l) for l in open(d + '/trial/foundation_vision_harness_V3/events.jsonl')]
    pending = 'initial'; calls = []; cur = None; done_since = 0
    tool_s = 0.0; prev_online = None
    for i, e in enumerate(ev):
        k = e['event']
        if k == 'model_request':
            cur = {'trigger': pending, 'latency': e['latency_s'], 'step': e['step'], 'status': e['status'], 'answer': None}
            calls.append(cur)
        elif k == 'model_plan':
            a = e['answer']; cur['answer'] = a['status']; cur['nseg'] = len(a['segments']); cur['nmeas'] = len(a['measurements'])
            if a['status'] == 'execute':
                segs_per_exec.append(len(a['segments'])); done_since = 0; pending = 'executing(no handoff?)'
            elif a['status'] == 'measure':
                pending = 'measure follow-up'
        elif k == 'tool_result':
            # tool elapsed = online_s(tool_result) - online_s(model_plan before it)
            j = i - 1
            while j >= 0 and ev[j]['event'] != 'model_plan': j -= 1
            tool_s += e['online_s'] - ev[j]['online_s']
        elif k == 'segment_result':
            done_since += 1
        elif k == 'handoff':
            reason = e['reason']; evd = e.get('evidence') or {}
            if reason == 'visual_checkpoint': pending = 'checkpoint:' + str(evd.get('state'))
            elif reason == 'segment_budget_exhausted':
                mr = evd.get('measured_result') or evd
                gc = ((mr.get('evidence') or {}).get('gripper_command')) if isinstance(mr, dict) else None
                pending = 'budget exhausted'
            else: pending = reason
            executed_before_handoff.append(done_since)
            remaining_at_handoff.append(len(e.get('remaining_segment_ids') or []))
    model_s = sum(c['latency'] for c in calls)
    c2 = collections.Counter(c['trigger'] for c in calls)
    for c in calls:
        tot[c['trigger']] += 1; tot_s[c['trigger']] += c['latency']
    allcalls += len(calls); allmodel += model_s; allonline += res['online_wall_s']; alltool += tool_s
    per.append((r, res['online_wall_s'], len(calls), model_s, tool_s, res['steps'], dict(c2), [c['answer'] for c in calls]))
    print(f"{r}: online {res['online_wall_s']:.0f}s calls {len(calls)} model {model_s:.0f}s ({100*model_s/res['online_wall_s']:.0f}%) tool {tool_s:.0f}s steps {res['steps']} sim+exec {res['online_wall_s']-model_s-tool_s:.0f}s")
    print('    ', dict(c2))
    print('    answers:', [f"{c['answer']}:{c.get('nseg')}" for c in calls])
print()
print(f'ALL: online {allonline:.0f}s  calls {allcalls} (mean {allcalls/10:.1f})  model {allmodel:.0f}s ({100*allmodel/allonline:.0f}%)  measure tool {alltool:.0f}s ({100*alltool/allonline:.0f}%)  rest {allonline-allmodel-alltool:.0f}s ({100*(allonline-allmodel-alltool)/allonline:.0f}%)')
print(f'mean latency per call {allmodel/allcalls:.1f}s')
print('trigger                         calls   share   model_s  share_of_model_s  mean_s')
for k, v in sorted(tot.items(), key=lambda kv: -tot_s[kv[0]]):
    print(f'{k:30s} {v:5d}  {100*v/allcalls:5.1f}%  {tot_s[k]:7.0f}  {100*tot_s[k]/allmodel:5.1f}%  {tot_s[k]/v:6.1f}')
print('segments per execute answer: n', len(segs_per_exec), 'median', st.median(segs_per_exec), 'mean %.1f' % st.mean(segs_per_exec), 'min', min(segs_per_exec), 'max', max(segs_per_exec))
print('segments completed before each handoff: median', st.median(executed_before_handoff), 'mean %.1f' % st.mean(executed_before_handoff))
print('segments still queued at handoff: median', st.median(remaining_at_handoff), 'mean %.1f' % st.mean(remaining_at_handoff), 'nonzero', sum(1 for x in remaining_at_handoff if x), 'of', len(remaining_at_handoff))
