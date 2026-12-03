"""Grasp reliability: closures, empty closes, slips during carry, re-grasps (per run, task, revision).

Definitions (evaluator contacts = physical record; gap = robot proprioception):
  closure        : an executed set_gripper close segment (>=1 action).
  closed period  : from the first step of a closure to the step before the next gripper-open command (or run end).
                   Consecutive closures without an open in between belong to one period (re-squeeze).
  grasped        : at the last step of the closure an object has contact samples on BOTH finger sides.
  empty close    : no object has two-sided finger contact at the end of the closure.
  lifted         : during the closed period there is a step where the object has two-sided finger contact and
                   zero support/scene contact samples for the manipulated object class (object off its support).
  slip (lost)    : object grasped, and two-sided contact disappears for the rest of the closed period while the command is
                   still close (>=3 remaining steps), i.e. the object left the gripper before any open command.
  gap creep      : change of finger gap between closure end and the last held step (mm; negative = fingers closing further).
"""
import json, os, sys, math, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v3_failures_contacts_common import *
from v3_failures_contacts_phases import load_build, label

def analyse(key):
    b = label(load_build(key))
    steps = b['steps']; segs = b['segments']
    by_step = {s['step']: s for s in steps}
    closures = [(i, sg) for i, sg in enumerate(segs) if sg['skill'] == 'set_gripper' and sg['gripper'] == 'close' and sg['n_actions'] > 0]
    periods = []
    n = len(steps)
    idx = 0
    # find closed periods from command signal
    i = 0
    while i < n:
        if steps[i]['cmd'] == 'close':
            j = i
            while j + 1 < n and steps[j + 1]['cmd'] == 'close':
                j += 1
            periods.append((steps[i]['step'], steps[j]['step']))
            i = j + 1
        else:
            i += 1
    out = []
    obj_seen = collections.Counter()
    for (lo, hi) in periods:
        cl = [(i, sg) for i, sg in closures if lo <= sg['first_step'] <= hi]
        if not cl:
            continue
        first_cl = cl[0][1]
        close_end = first_cl['last_step']
        se = by_step[close_end]
        grasped_objs = se['held_objs']
        # allow grasp to be established by a later re-squeeze in same period
        resqueeze = len(cl) - 1
        if not grasped_objs and len(cl) > 1:
            se = by_step[cl[-1][1]['last_step']]; grasped_objs = se['held_objs']; close_end = cl[-1][1]['last_step']
        obj = grasped_objs[0] if grasped_objs else None
        held_steps = [st for st in range(close_end, hi + 1) if obj and obj in by_step[st]['held_objs']]
        touch_any = [st for st in range(lo, hi + 1) if by_step[st]['touch_objs']]
        last_held = held_steps[-1] if held_steps else None
        lost = bool(obj) and last_held is not None and (hi - last_held) >= 3
        lifted = False; lift_steps = 0
        for st in range(close_end, hi + 1):
            s = by_step[st]
            if obj and obj in s['held_objs'] and s['d']['points_manipulated_object_support'] == 0 and s['d']['points_manipulated_object_scene'] == 0:
                lift_steps += 1
        lifted = lift_steps >= 3
        gaps = [by_step[st]['gap1'] for st in range(close_end, hi + 1)]
        gap_close_end = by_step[close_end]['gap1']
        gap_last_held = by_step[last_held]['gap1'] if last_held else None
        speeds = [math.dist(by_step[st]['pos0'], by_step[st]['pos1']) * 1e3 for st in range(close_end, hi + 1)]
        # speed profile around loss
        loss_info = None
        if lost:
            w = range(max(lo, last_held - 3), min(hi, last_held + 3) + 1)
            loss_info = {'last_held_step': last_held, 'phase': by_step[last_held]['phase'], 'kind': by_step[last_held]['kind'],
                         'speed_mm_per_step': [round(math.dist(by_step[st]['pos0'], by_step[st]['pos1']) * 1e3, 1) for st in w],
                         'gap_mm': [round(by_step[st]['gap1'], 2) for st in w], 'steps': [w.start, w.stop - 1],
                         'steps_closed_after_loss': hi - last_held}
        model_obj = first_cl.get('object')
        okey = obj or ('model:' + str(model_obj))
        obj_seen[okey] += 1
        # phases with max speed while held
        peak_speed_held = max([math.dist(by_step[st]['pos0'], by_step[st]['pos1']) * 1e3 for st in held_steps] or [0])
        rec = {'run': key, 'rev': b['rev'], 'task': b['task'], 'closed_steps': [lo, hi], 'closure_segments': [i for i, _ in cl], 'n_closures_in_period': len(cl),
               'model_object': model_obj, 'grasped_object': obj, 'empty_close': not bool(obj),
               'close_end_step': close_end, 'gap_close_end_mm': round(gap_close_end, 2), 'gap_min_mm': round(min(gaps), 2), 'gap_end_mm': round(gaps[-1], 2),
               'gap_last_held_mm': None if gap_last_held is None else round(gap_last_held, 2),
               'gap_creep_mm': None if gap_last_held is None else round(gap_last_held - gap_close_end, 2),
               'held_steps': len(held_steps), 'lifted': lifted, 'lift_steps': lift_steps, 'slip_lost': lost, 'loss': loss_info,
               'peak_speed_held_mm_per_step': round(peak_speed_held, 1), 'peak_speed_mm_per_step': round(max(speeds), 1),
               'close_status': [sg['status'] + '/' + str(sg['reason']) for _, sg in cl],
               'attempt_index_for_object': obj_seen[okey],
               'finger_sides_at_close_end': se['finger_sides']}
        out.append(rec)
    # re-grasp: attempt index > 1 for same physical object (evaluator) or, for empty closes, same model label
    return out, b

if __name__ == '__main__':
    allr = {}; summary = {}
    for key in RUNS:
        recs, b = analyse(key)
        allr[key] = recs
        n_closure_segs = sum(r['n_closures_in_period'] for r in recs)
        summ = {'rev': b['rev'], 'task': b['task'], 'closed_periods': len(recs), 'closure_segments': n_closure_segs,
                'grasped': sum(1 for r in recs if not r['empty_close']), 'empty_closes': sum(1 for r in recs if r['empty_close']),
                'lifted': sum(1 for r in recs if r['lifted']), 'slips_lost_before_open': sum(1 for r in recs if r['slip_lost']),
                'regrasp_periods': sum(1 for r in recs if r['attempt_index_for_object'] > 1),
                're_squeeze_closures': sum(r['n_closures_in_period'] - 1 for r in recs)}
        summary[key] = summ
        print('=====', key, summ)
        for r in recs:
            print('   closed %4d-%-4d obj=%-20s (model: %-22s) empty=%-5s gap close_end %5.2f min %5.2f end %5.2f creep %s held_steps %3d lifted=%s slip=%s peak_v_held %.1f mm/step closures=%d %s %s' % (
                r['closed_steps'][0], r['closed_steps'][1], r['grasped_object'], r['model_object'], r['empty_close'], r['gap_close_end_mm'], r['gap_min_mm'], r['gap_end_mm'],
                r['gap_creep_mm'], r['held_steps'], r['lifted'], r['slip_lost'], r['peak_speed_held_mm_per_step'], r['n_closures_in_period'], r['close_status'],
                '' if not r['loss'] else 'LOSS ' + json.dumps(r['loss'])))
    json.dump({'periods': allr, 'summary': summary}, open(os.path.join(RES, 'v3_failures_contacts_grasps.json'), 'w'), indent=1)
