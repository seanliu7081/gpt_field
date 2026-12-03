"""Closure drag: steps where one finger touches the object before both do; estimated drag = half the gap travelled meanwhile.
Compared with the along-jaw component of (release offset - grasp offset) from the placement decomposition (T04)."""
import json, os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v3_failures_contacts_common import *
from v3_failures_contacts_phases import load_build, label
place = {(r['run'], r['object']): r for r in jload(os.path.join(RES, 'v3_failures_contacts_placement.json'))}
grasps = jload(os.path.join(RES, 'v3_failures_contacts_grasps.json'))['periods']
rows = []
for key in RUNS:
    b = label(load_build(key))
    by_step = {s['step']: s for s in b['steps']}; segs = b['segments']
    for g in grasps[key]:
        obj = g['grasped_object']
        if obj is None:
            continue
        first = segs[g['closure_segments'][0]]['first_step']; ce = g['close_end_step']
        single = []; both_at = None
        for st in range(first, ce + 1):
            fs = by_step[st]['finger_sides'].get(obj, {})
            n = (1 if fs.get('f1') else 0) + (1 if fs.get('f2') else 0)
            if n == 1 and both_at is None:
                single.append(st)
            if n == 2 and both_at is None:
                both_at = st
        gap_first_single = by_step[single[0]]['gap0'] if single else None
        gap_both = by_step[both_at]['gap0'] if both_at else None
        drag = (gap_first_single - gap_both) / 2 if (single and both_at) else 0.0
        side = None
        if single:
            fs = by_step[single[0]]['finger_sides'].get(obj, {})
            side = 'f1' if fs.get('f1') else 'f2'
        sup_during = sum(by_step[st]['d']['points_manipulated_object_support'] for st in single)
        pr = place.get((key, obj))
        rows.append({'run': key, 'rev': b['rev'], 'task': b['task'], 'object': obj, 'closure_first_step': first, 'single_finger_steps': len(single), 'first_finger': side,
                     'gap_at_first_single_mm': None if gap_first_single is None else round(gap_first_single, 1), 'gap_at_both_mm': None if gap_both is None else round(gap_both, 1),
                     'estimated_drag_mm': round(drag, 1), 'support_samples_while_single_finger': sup_during,
                     'shift_along_jaw_mm': None if pr is None else pr['shift_along_jaw_axis_mm'], 'shift_perp_mm': None if pr is None else pr['shift_perp_to_jaw_mm'],
                     'shift_norm_mm': None if pr is None else pr['object_shift_norm_mm']})
json.dump(rows, open(os.path.join(RES, 'v3_failures_contacts_closure_drag.json'), 'w'), indent=1)
for r in rows:
    print('%s %-19s single-finger steps %2d (%s) gap %s -> %s  est. drag %5.1f mm | shift along jaw %s perp %s' % (r['run'], r['object'], r['single_finger_steps'], r['first_finger'], r['gap_at_first_single_mm'], r['gap_at_both_mm'], r['estimated_drag_mm'], r['shift_along_jaw_mm'], r['shift_perp_mm']))
t = [r for r in rows if r['shift_along_jaw_mm'] is not None]
x = np.array([r['estimated_drag_mm'] for r in t]); y = np.array([abs(r['shift_along_jaw_mm']) for r in t])
print('T04 n', len(t), 'corr(est drag, |shift along jaw|) = %.2f' % np.corrcoef(x, y)[0, 1], 'median drag %.1f' % np.median(x), 'median |along| %.1f' % np.median(y), 'mean abs diff %.1f' % np.mean(np.abs(x - y)))
allx = np.array([r['estimated_drag_mm'] for r in rows])
print('all grasps n', len(rows), 'drag >5 mm:', int((allx > 5).sum()), 'drag >10 mm:', int((allx > 10).sum()), 'median %.1f max %.1f' % (np.median(allx), allx.max()))
