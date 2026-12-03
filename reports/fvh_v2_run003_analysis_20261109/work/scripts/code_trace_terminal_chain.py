#!/usr/bin/env python
"""code_trace: reconstruct the stop/terminate chain of V2 run 003 from saved logs only.

Reads events.jsonl, trace.jsonl, snapshots.jsonl. No simulator, no model, no GPU.
Every printed number is derived here; line citations refer to source_at_launch.
Convention: events.jsonl 'step' = policy.step_index at decision time;
trace.jsonl 'step' for an action line = that policy step + 1 (runner increments
`steps` before appending, runner.py:211,230).
"""
import json
import numpy as np

RUN = '/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003'
EV = [json.loads(l) for l in open(f'{RUN}/trial/foundation_vision_harness_V2/events.jsonl')]
TR = [json.loads(l) for l in open(f'{RUN}/trial/trace.jsonl')]
SN = [json.loads(l) for l in open(f'{RUN}/trial/foundation_vision_harness_V2/vision/snapshots.jsonl')]

term = [e for e in EV if e['event'] == 'terminal'][0]
T0 = term['at_s'] - term['wall_s']          # policy.started_at on the monotonic clock
print(f'policy started_at (monotonic) = {T0:.3f}; terminal at online {term["wall_s"]:.3f} s, step {term["step"]}, '
      f'kind={term["kind"]} reason={term["reason"]} feedback.reason={term["evidence"]["reason"]} '
      f'scene_age_s={term["evidence"]["evidence"]["scene_age_s"]:.3f}')

# ---------------------------------------------------------------- snapshots
by_rev = {s['evidence']['revision']: s for s in SN}
print('\n== perception jobs (snapshots.jsonl): frame, revision, captured_at (online s), generated_at (online s), latency, cache')
for s in SN:
    e = s['evidence']
    print(f"  frame {s['frame_id']:3d} rev {e['revision']:2d} cap {s['captured_at_s']-T0:8.3f} gen {s['generated_at_s']-T0:8.3f} "
          f"lat {s['generated_at_s']-s['captured_at_s']:6.3f}  cache={e['inference_cache']['depth_hit']},{e['inference_cache']['segmentation_hit']} "
          f"counts={e['identity_counts']}")

# capture time = first submit() of that observation object (V1 scene.py:296-304); the forced
# post-model submit reuses it (scene.py:302,325-326).  Decompose age-at-bind into model latency
# (model_request.at_s - captured) and perception latency (generated - model_request.at_s).
print('\n== source bindings (executor.py:261-275): frame bound, age at bind, model latency share, perception share')
model_events = [e for e in EV if e['event'] == 'model_request']
for b in [e for e in EV if e['event'] == 'source_binding']:
    frame = b['source_frame_id']
    snap = [s for s in SN if s['frame_id'] == frame][-1]   # latest revision of that frame
    # the model_request that preceded this binding (same or earlier step)
    req = [m for m in model_events if m['step'] <= b['step']][-1]
    age = b['at_s'] - snap['captured_at_s']
    print(f"  step {b['step']:2d}: frame {frame:2d} rev {snap['evidence']['revision']:2d} bound at online {b['at_s']-T0:8.3f}; "
          f"age_at_bind={age:6.3f} s = model {req['at_s']-snap['captured_at_s']:6.3f} s (request #{req['ordinal']} latency {req['latency_s']:.2f}) "
          f"+ perception {snap['generated_at_s']-req['at_s']:5.3f} s + wait/overhead {b['at_s']-snap['generated_at_s']:5.3f} s; waited={b['waited']}")

# ------------------------------------------------- scene_expired occurrences
print('\n== scene_expired occurrences (motion.py:302-304, unavailable_scene_s=20 from V1 motion.py:54)')
def snap_for(frame):
    return [s for s in SN if s['frame_id'] == frame][-1]
# step 6: scene in use = frame 5 (bound at step 6); filter ran right after candidate_selected
cs6 = [e for e in EV if e['event'] == 'candidate_selected' and e['step'] == 6][0]
print(f"  step  6: scene=frame 5; age at filter ~= {cs6['at_s']-snap_for(5)['captured_at_s']:.3f} s (candidate_selected.at_s - frame5.captured_at_s)")
# step 49: scene in use = frame 47 (bound at step 48); filter ran at act() start ~ frame 49 capture time
print(f"  step 49: scene=frame 47; age at filter ~= {snap_for(49)['captured_at_s']-snap_for(47)['captured_at_s']:.3f} s (frame49 capture = step-49 act() start, minus frame47 capture)")
for st in (59, 61):
    cu = [e for e in EV if e['event'] == 'candidate_unavailable' and e['step'] == st][0]
    print(f"  step {st}: logged scene_age_s={cu['evidence']['scene_age_s']:.3f} s, filter_wall_s={cu['evidence']['filter_wall_s']:.4f} s, "
          f"scene_identity_counts={cu['evidence']['scene_identity_counts']}")
cu61 = [e for e in EV if e['event'] == 'candidate_unavailable' and e['step'] == 61][0]
print(f"  check: step-61 at_s - frame60.captured_at_s = {cu61['at_s']-snap_for(60)['captured_at_s']:.3f} s (frame 60 is the bound source frame)")
print(f"  frame 59 (the fresh frame that was in flight at step 59) published at online {snap_for(59)['generated_at_s']-T0:.3f} s; "
      f"step-59 recovery_handoff at online {[e for e in EV if e['event']=='recovery_handoff' and e['step']==59][0]['at_s']-T0:.3f} s")

# ------------------------------------------------- fingerprint identity (executor.py:61-135)
print('\n== fingerprint sameness test (executor.py:105-123 thresholds: |dpos|<=.01 m, angle<=.1 rad, |dfingers|<=.01 m, |djoints|<=.05 rad)')
fb = {e['step']: np.asarray(e['state'], float) for e in EV if e['event'] == 'feedback'}

def rotmat(rv):
    rv = np.asarray(rv, float); a = np.linalg.norm(rv)
    if a < 1e-12:
        return np.eye(3)
    k = rv / a; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K

def same_local(a, b):
    Ra, Rb = rotmat(a[3:6]), rotmat(b[3:6])
    ang = np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))
    return (np.linalg.norm(a[:3] - b[:3]), ang, np.max(np.abs(a[6:8] - b[6:8])))

for (i, j) in ((49, 59), (49, 61), (59, 61), (6, 49), (6, 61)):
    dp, da, df = same_local(fb[i], fb[j])
    verdict = 'SAME' if (dp <= .01 and da <= .1 and df <= .01) else 'DIFFERENT'
    print(f"  states step {i:2d} vs {j:2d}: |dpos|={dp*1000:7.3f} mm, angle={da:.5f} rad, |dfingers|={df*1000:.3f} mm -> {verdict} (joints not logged; see note)")
print('  note: joint positions are not in trace/events; the identical fingerprint string 42435e... logged at steps 49/59/61 is the executor\'s own evidence that same() returned True (including the joint test, executor.py:111-114).')

# blocker dict that enters the scene_expired fingerprint (executor.py:97-103): no 'part' in evidence
cu59 = [e for e in EV if e['event'] == 'candidate_unavailable' and e['step'] == 59][0]
def has_part(v):
    if isinstance(v, dict):
        return (v.get('part') is not None) or any(has_part(x) for x in v.values())
    if isinstance(v, list):
        return any(has_part(x) for x in v)
    return False
print(f"  scene_expired evidence contains a 'part' key: {has_part(cu59['evidence'])} -> blockers list empty -> fallback blocker "
      f"{{reason:'scene_expired', causes:['scene_expired'], object:None, contact_region:None, view:None, pixel_patch:None}} (executor.py:97-103); "
      f"scene_age_s/frame id are NOT part of the fingerprint.")

# ------------------------------------------------- replay recoveries / failed_segments sets
print('\n== replay of executor sets (recoveries: executor.py:496-497; failed_segments: executor.py:484-487)')
recoveries, failed = set(), set()
for e in EV:
    if e['event'] == 'local_reobserve':
        k = set(e['blocker_fingerprints'])
        new = not (k <= recoveries)
        recoveries |= k
        print(f"  step {e['step']:2d} local_reobserve reason={e['reason']:26s} keys={[x[:8] for x in sorted(k)]} new={new} -> refresh(force,wait) ran")
    elif e['event'] == 'candidate_unavailable' and e['reason'] in ('scene_expired', 'local_observation_needed', 'local_candidate_blocked'):
        print(f"  step {e['step']:2d} candidate_unavailable reason={e['reason']:26s} candidate={e['candidate']} (keys already in recoveries -> no refresh, executor.py:516-518)")
    elif e['event'] == 'recovery_handoff':
        k = set(e['blocker_fingerprints'])
        hit = k & failed
        print(f"  step {e['step']:2d} recovery_handoff reason={e['reason']:26s} keys={[x[:8] for x in sorted(k)]} "
              f"intersect(failed_segments)={[x[:8] for x in sorted(hit)]} -> {'TERMINAL blocked' if hit else 'need_model=True'}")
        failed |= k

# ------------------------------------------------- the rotation_first null-action stretch
print('\n== trace steps 52-59 (policy 51-58): rotation_first variant content (motion.py:317-319)')
for r in TR:
    if r['event'] == 'action' and 50 <= r['step'] <= 59:
        me = r['decision']['motion_evidence']
        acc = np.asarray(me['accepted_action']); cand = np.asarray(me['candidate_action'])
        b, a = np.asarray(r['before_state']), np.asarray(r['after_state'])
        print(f"  trace step {r['step']}: variant={me['variant']:14s} |acc_xyz|*0.1={np.linalg.norm(acc[:3])*0.1*1000:6.3f} mm, "
              f"|acc_rot|*0.5={np.linalg.norm(acc[3:6])*0.5:.5f} rad, |cand_xyz|*0.1={np.linalg.norm(cand[:3])*0.1*1000:6.2f} mm, "
              f"measured |dxyz|={np.linalg.norm((a-b)[:3])*1000:.3f} mm, age={me['scene_age_s']:.2f}, "
              f"rejected={[(f['option'], f['reason']) for f in me['rejected_options']]}")
seg_actions = [r for r in TR if r['event'] == 'action' and r['decision'].get('phase') == 'segment_01' and 49 <= r['step'] <= 59]
print(f"  fragment actions in segment_01 (policy steps 48-58): {len(seg_actions)} < STALL_MIN_STEPS=16 (fragments.py:44) -> stall detector could not fire")
