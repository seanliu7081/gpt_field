"""T00 baseline (V3 r1, 10 episodes): what the near-contact phase looks like today.
Window = from the end of the last transit move before a gripper event (close/open) to the end of that gripper event.
Reports lateral correction, descent, steps, wall time, model calls inside the window; and the share of the episode
spent outside transit moves."""
import json, math, statistics as st, collections
ROOT = '/workspace/gpt_field/runs'
RUNS = ['ep000_001','ep001_001','ep002_001','ep003_001','ep004_001','ep005_001','ep006_001','ep007_001','ep008_002','ep009_001']
def q(v, p):
    v = sorted(v); 
    if not v: return float('nan')
    i = (len(v)-1)*p; lo = int(math.floor(i)); hi = int(math.ceil(i)); return v[lo] + (v[hi]-v[lo])*(i-lo)
W = {'close': [], 'open': []}
tot_online = 0.0; t_transit_exec = 0.0; t_contact_exec = 0.0; t_model_before_transit = 0.0; t_model_before_contact = 0.0; t_tool = 0.0
n_model_tr = n_model_ct = 0
for r in RUNS:
    d = f'{ROOT}/foundation_vision_harness_V3_r1_libero10_collision_t00_{r}'
    res = json.load(open(d + '/result.json')); tot_online += res['online_wall_s']
    ev = [json.loads(l) for l in open(d + '/trial/foundation_vision_harness_V3/events.jsonl')]
    segs = []; cur = None; calls = []
    for i, e in enumerate(ev):
        k = e['event']
        if k == 'candidate_activated':
            c = e['resolved']
            cur = {'i0': i, 't0': e['online_s'], 's0': e['step'], 'skill': c['skill'], 'profile': c['profile'], 'gripper': c['gripper'], 'target': c['xyz_m']}
        elif k in ('segment_result', 'candidate_failed') and cur is not None:
            o = e['outcome']; evd = o.get('evidence') or {}
            pose = evd.get('measured_pose_wxyz')
            cur.update(i1=i, t1=e['online_s'], s1=e['step'], status=o.get('status'), reason=o.get('reason'), xyz=pose[:3] if pose else None, gap=evd.get('measured_gap_mm'))
            segs.append(cur); cur = None
        elif k == 'model_request':
            calls.append({'i': i, 't': e['online_s'], 'lat': e['latency_s']})
        elif k == 'tool_result':
            j = i-1
            while j >= 0 and ev[j]['event'] != 'model_plan': j -= 1
            t_tool += e['online_s'] - ev[j]['online_s']
    for s in segs:
        dt = s['t1'] - s['t0']
        is_transit = (s['skill'] != 'set_gripper' and s['profile'] == 'transit')
        if is_transit: t_transit_exec += dt
        else: t_contact_exec += dt
    # attribute each model call to the kind of the next executed segment
    for c in calls:
        nxt = next((s for s in segs if s['i0'] > c['i']), None)
        if nxt is None: continue
        if nxt['skill'] != 'set_gripper' and nxt['profile'] == 'transit': t_model_before_transit += c['lat']; n_model_tr += 1
        else: t_model_before_contact += c['lat']; n_model_ct += 1
    # windows
    for idx, s in enumerate(segs):
        if s['skill'] == 'set_gripper' and s['gripper'] in ('close', 'open') and s.get('xyz'):
            j = idx-1
            while j >= 0 and not (segs[j]['skill'] != 'set_gripper' and segs[j]['profile'] == 'transit'): j -= 1
            if j < 0 or not segs[j].get('xyz'): continue
            # skip if another gripper event lies between the transit and this one (not the first event after the transit)
            if any(x['skill'] == 'set_gripper' for x in segs[j+1:idx]): continue
            a = segs[j]; lat = math.dist(a['xyz'][:2], s['xyz'][:2]); dz = a['xyz'][2] - s['xyz'][2]
            ncall = sum(1 for c in calls if a['i1'] < c['i'] < s['i1']); mlat = sum(c['lat'] for c in calls if a['i1'] < c['i'] < s['i1'])
            W[s['gripper']].append({'run': r, 'lat_mm': lat*1e3, 'dz_mm': dz*1e3, 'steps': s['s1'] - a['s1'], 'wall_s': s['t1'] - a['t1'], 'calls': ncall, 'model_s': mlat,
                                    'transit_err_mm': math.dist(a['xyz'], a['target'])*1e3})
for g in ('close', 'open'):
    w = W[g]; print(f'--- windows ending in {g}: n={len(w)}')
    for key, unit in (('lat_mm', 'mm lateral move after the transit ended'), ('dz_mm', 'mm descent'), ('steps', 'control steps'), ('wall_s', 's wall'), ('calls', 'model calls inside'), ('model_s', 's model time inside')):
        v = [x[key] for x in w]
        print(f'   {key:9s} p50 {q(v,.5):7.1f}  p90 {q(v,.9):7.1f}  max {max(v):7.1f}  mean {st.mean(v):7.1f}   ({unit})')
print()
print(f'online total {tot_online:.0f}s; executor time in transit moves {t_transit_exec:.0f}s ({100*t_transit_exec/tot_online:.0f}%), in contact moves + gripper {t_contact_exec:.0f}s ({100*t_contact_exec/tot_online:.0f}%)')
print(f'model calls whose next executed segment is a transit move: {n_model_tr} calls {t_model_before_transit:.0f}s ({100*t_model_before_transit/tot_online:.0f}%); next is contact/gripper: {n_model_ct} calls {t_model_before_contact:.0f}s ({100*t_model_before_contact/tot_online:.0f}%); measure tool {t_tool:.0f}s')
allw = W['close'] + W['open']
print(f'all windows: n={len(allw)}  wall p50 {q([x["wall_s"] for x in allw],.5):.1f}s  sum {sum(x["wall_s"] for x in allw):.0f}s = {100*sum(x["wall_s"] for x in allw)/tot_online:.0f}% of online; calls inside sum {sum(x["calls"] for x in allw)}')
print('lateral > 20 mm:', sum(1 for x in allw if x['lat_mm'] > 20), 'of', len(allw), '; > 40 mm:', sum(1 for x in allw if x['lat_mm'] > 40))
json.dump(W, open('/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/results/t00_nearcontact_windows.json', 'w'), indent=1)
