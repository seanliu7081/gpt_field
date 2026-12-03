#!/usr/bin/env python
"""code_trace: recompute the V2 command filter's slow-mode limit for every dispatched step.

motion.py:306-310:  limit = min(1, unknown_command_m/length, unknown_rotation_rad/angle) when
age > stale_slow_s (5 s) or _response_needs_slow;  length = |a[:3]|*TRANSLATION_SCALE_M,
angle = |a[3:6]|*ROTATION_SCALE_RAD.  Scales: TRANSLATION_SCALE_M = max(.05, USER_CHECK_TRANSIT_ACTION_M)
(action.py:20-24); configuration.json osc_translation_scale_m = 0.1 for this run.
Ladder (motion.py:313-340): (limit[,'nominal' iff limit==1 else 'scaled'], limit*.5 'scaled', limit*.25 'scaled'),
then rotation_first/translation_first (if both parts nonzero), local_tangent +/- (limit*.5), uncertainty_slowdown.
"""
import json
import numpy as np
from collections import Counter

RUN = '/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003'
cfg = json.load(open(f'{RUN}/configuration.json'))
TS = float(cfg['osc_translation_scale_m']); RS = 0.5
UNK_M, UNK_RAD, STALE_S, EXPIRE_S = .005, .03, 5., 20.
A, B = .711, .0732          # V1 MotionConfig translation_a/b (motion.py:48-49)
print(f'TRANSLATION_SCALE_M={TS} (configuration.json osc_translation_scale_m; task brief said 0.05 -> corrected), ROTATION_SCALE_RAD={RS}')

TR = [json.loads(l) for l in open(f'{RUN}/trial/trace.jsonl')]
acts = [r for r in TR if r['event'] == 'action' and r['decision']['primitive'] == 'measured_v2_fragment']
print(f'fragment control steps: {len(acts)}; observation holds: {sum(1 for r in TR if r["event"]=="action" and r["decision"]["primitive"]=="observation_hold")}')

variants = Counter(); matches = 0; mismatch = []
ages, cmd_mm, moved_mm, slow_flags = [], [], [], []
nominal_detail = []
for r in acts:
    me = r['decision']['motion_evidence']
    cand = np.asarray(me['candidate_action'], float); acc = np.asarray(me['accepted_action'], float)
    age = me['scene_age_s']; ages.append(age); slow_flags.append(me['response_model_slowdown'])
    length = np.linalg.norm(cand[:3]) * TS; angle = np.linalg.norm(cand[3:6]) * RS
    limit = 1.
    if age > STALE_S or me['response_model_slowdown']:
        limit = min(1., UNK_M / max(length, 1e-12), UNK_RAD / max(angle, 1e-12))
    v = me['variant']; variants[v] += 1
    expected = {'nominal': 1., 'scaled': None, 'rotation_first': limit, 'translation_first': limit,
                'local_tangent': limit * .5, 'uncertainty_slowdown': None}[v]
    s = me['scale']
    if v == 'scaled':
        ok = any(abs(s - limit * f) < 1e-9 for f in (1., .5, .25))
        which = [f for f in (1., .5, .25) if abs(s - limit * f) < 1e-9]
    else:
        ok = expected is not None and abs(s - expected) < 1e-9
        which = [expected]
    matches += ok
    if not ok:
        mismatch.append((r['step'], v, s, limit))
    cmd_mm.append(np.linalg.norm(acc[:3]) * TS * 1000)
    b, a = np.asarray(r['before_state']), np.asarray(r['after_state'])
    moved_mm.append(np.linalg.norm((a - b)[:3]) * 1000)
    if v == 'nominal':
        nominal_detail.append((r['step'], length * 1000, angle, age))

print(f'\nvariant counts: {dict(variants)}')
print(f'recomputed limit reproduces logged scale for {matches}/{len(acts)} steps; mismatches: {mismatch}')
print(f'scene_age_s over fragment steps: min {min(ages):.3f} max {max(ages):.3f} median {np.median(ages):.3f}; '
      f'steps with age>5 s: {sum(a > 5 for a in ages)}/{len(acts)}; response_model_slowdown True on {sum(slow_flags)} steps')
print(f'accepted translation command |acc_xyz|*TS: max {max(cmd_mm):.3f} mm (cap unknown_command_m = 5 mm); '
      f'steps commanding exactly 5.000 mm (+-0.01): {sum(abs(c-5.) < .01 for c in cmd_mm)}')
print(f'measured per-step translation: median {np.median(moved_mm):.3f} mm; '
      f'OSC first-order model steady-state gain b/(1-a) = {B/(1-A):.4f} -> 5 mm command -> {5*B/(1-A):.3f} mm/step')
print(f"'nominal' steps (trace step, candidate length mm, candidate angle rad, age): {nominal_detail}  "
      f"-> nominal only because the candidate itself was already <= 5 mm / <= .03 rad, not because age <= 5 s")

near = [r['decision']['motion_evidence'].get('unknown_nearby_points', 0) for r in acts]
print(f"steps with unknown_nearby_points > 0: {sum(n > 0 for n in near)}/{len(acts)} (range {min(near)}..{max(near)}); on these the independent "
      f"unresolved_nearby_slowdown rule (motion.py:253-257) caps any accepted option at 5 mm / .03 rad regardless of scene age")

# worked example trace step 31 (policy step 30)
r = [x for x in acts if x['step'] == 31][0]; me = r['decision']['motion_evidence']
cand = np.asarray(me['candidate_action']); acc = np.asarray(me['accepted_action'])
length = np.linalg.norm(cand[:3]) * TS
print(f"\nworked example trace step 31: candidate xyz {cand[:3].round(5).tolist()} -> length {length*1000:.3f} mm; "
      f"limit = 0.005/{length:.6f} = {UNK_M/length:.6f} (logged scale {me['scale']:.6f}); accepted xyz {acc[:3].round(5).tolist()} "
      f"= {np.linalg.norm(acc[:3])*TS*1000:.3f} mm commanded; measured {moved_mm[acts.index(r)]:.3f} mm")

# how long did the 50 mm segment take and how many steps at <= 5 mm commands
seg = [x for x in acts if 7 <= x['step'] <= 45]
print(f"\nsegment_01 (-Y 50 mm): {len(seg)} fragment steps, trace steps 7-45; sum of measured translation {sum(moved_mm[acts.index(x)] for x in seg):.2f} mm")

# publish latency statistics of fresh (non-cache) frames vs the 5 s stale threshold
SN = [json.loads(l) for l in open(f'{RUN}/trial/foundation_vision_harness_V2/vision/snapshots.jsonl')]
fresh = [s for s in SN if not s['evidence']['inference_cache']['depth_hit']]
lat = [s['generated_at_s'] - s['captured_at_s'] for s in fresh]
print(f"\nfresh perception jobs: {len(fresh)}; generated-captured latency min {min(lat):.3f} s, median {np.median(lat):.3f} s "
      f"(includes model latency for post-model forced submits); minimum over all jobs {min(s['generated_at_s']-s['captured_at_s'] for s in SN):.3f} s "
      f"vs stale_slow_s = {STALE_S} s -> no frame was ever usable at age <= 5 s")
