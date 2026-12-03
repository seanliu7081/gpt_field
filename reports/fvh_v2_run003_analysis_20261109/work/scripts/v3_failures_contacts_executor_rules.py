"""Executor-rule evidence: (1) OSC plant fit, (2) open-gripper settle time vs 16-step budget, (3) transit stall statistics."""
import json, os, sys, math, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v3_failures_contacts_common import *
from v3_failures_contacts_phases import load_build, label

out = {}
# ---------- (1) plant fit: s_t = a*s_{t-1} + b*c_t per axis, transit and contact motion steps without contact
X = []; Y = []; Xc = []; Yc = []
per_run = {}
for key in RUNS:
    b = label(load_build(key))
    steps = b['steps']
    xs = []; ys = []
    for i in range(1, len(steps)):
        s0, s1 = steps[i - 1], steps[i]
        if s1['kind'] not in ('transit', 'contact_motion') or s0['kind'] not in ('transit', 'contact_motion'):
            continue
        if s1['seg'] != s0['seg']:
            continue
        # skip steps with any contact of robot/held object with environment (blocked motion)
        if s1['d']['forbidden_contact_points'] or s1['d']['points_manipulated_object_support'] or (s1['d']['points_finger_object'] and not s1['held_objs']):
            continue
        scale = 0.1
        for ax in range(3):
            c = s1['action'][ax] * scale
            st = s1['pos1'][ax] - s1['pos0'][ax]
            sp = s0['pos1'][ax] - s0['pos0'][ax]
            xs.append([sp, c]); ys.append(st)
            (X if s1['kind'] == 'transit' else Xc).append([sp, c]); (Y if s1['kind'] == 'transit' else Yc).append(st)
    if xs:
        A = np.array(xs); yv = np.array(ys)
        coef, *_ = np.linalg.lstsq(A, yv, rcond=None)
        per_run[key] = {'a': float(coef[0]), 'b': float(coef[1]), 'rho': float(coef[1] / (1 - coef[0])), 'n': len(ys)}
def fit(Xl, Yl):
    A = np.array(Xl); yv = np.array(Yl)
    coef, *_ = np.linalg.lstsq(A, yv, rcond=None)
    pred = A @ coef
    r2 = 1 - float(((yv - pred) ** 2).sum() / ((yv - yv.mean()) ** 2).sum())
    return {'a': float(coef[0]), 'b': float(coef[1]), 'rho_steady_state': float(coef[1] / (1 - coef[0])), 'coast_factor_a_over_1_minus_a': float(coef[0] / (1 - coef[0])), 'r2': r2, 'n': len(Yl)}
out['plant_transit'] = fit(X, Y); out['plant_contact'] = fit(Xc, Yc); out['plant_per_run'] = per_run
print('plant transit', out['plant_transit']); print('plant contact', out['plant_contact'])
print('per-run rho range', min(v['rho'] for v in per_run.values()), max(v['rho'] for v in per_run.values()))

# ---------- (2) open-gripper settle
opens = []
for key in RUNS:
    b = label(load_build(key))
    steps = b['steps']; by_step = {s['step']: s for s in steps}
    for i, sg in enumerate(b['segments']):
        if sg['skill'] == 'set_gripper' and sg['n_actions'] > 0:
            f = sg['first_step']
            gaps = []
            st = f
            while st in by_step and by_step[st]['cmd'] == sg['gripper'] and len(gaps) < 60:
                gaps.append(by_step[st]['gap1']); st += 1
            need = None
            minsteps = 8 if sg['gripper'] == 'open' else 12
            for n in range(max(5, minsteps), len(gaps) + 1):
                w = gaps[n - 5:n]
                if max(w) - min(w) <= 0.6:
                    need = n; break
            ser = (sg.get('series') or {})
            pe = ser.get('pos_err_mm') or []
            opens.append({'run': key, 'rev': b['rev'], 'seg': i, 'command': sg['gripper'], 'first_step': f, 'actions': sg['n_actions'], 'budget': sg.get('max_steps'),
                          'status': sg['status'], 'reason': sg['reason'], 'entry_gap_mm': round(sg['gap_start'], 2), 'end_gap_mm': round(sg['gap_end'], 2),
                          'steps_until_gap_stable_rule': need, 'gap_series_available': len(gaps),
                          'last5_range_at_end_mm': round(max(gaps[sg['n_actions'] - 5:sg['n_actions']]) - min(gaps[sg['n_actions'] - 5:sg['n_actions']]), 2) if sg['n_actions'] >= 5 else None,
                          'max_pos_err_mm': round(max(pe), 2) if pe else None, 'final_pos_err_mm': round(pe[-1], 2) if pe else None,
                          'gap_after_30_steps': round(gaps[29], 2) if len(gaps) >= 30 else None, 'gap_max_seen': round(max(gaps), 2)})
out['gripper_segments'] = opens
op = [o for o in opens if o['command'] == 'open']
cl = [o for o in opens if o['command'] == 'close']
print('open segments', len(op), 'budget exhausted', sum(1 for o in op if o['reason'] == 'segment_budget_exhausted'),
      'of which entry gap < 70:', sum(1 for o in op if o['reason'] == 'segment_budget_exhausted' and o['entry_gap_mm'] < 70))
print(' opens from a closed state (entry<70):', sum(1 for o in op if o['entry_gap_mm'] < 70), 'exhausted', sum(1 for o in op if o['entry_gap_mm'] < 70 and o['reason'] == 'segment_budget_exhausted'))
for o in op:
    print('   ', o['run'], o['first_step'], 'entry', o['entry_gap_mm'], 'end', o['end_gap_mm'], o['reason'], 'last5range', o['last5_range_at_end_mm'], 'steps needed for gap rule', o['steps_until_gap_stable_rule'], 'of series', o['gap_series_available'], 'gap max', o['gap_max_seen'])
print('close segments', len(cl), 'budget exhausted', sum(1 for o in cl if o['reason'] == 'segment_budget_exhausted'))
for o in cl:
    print('   ', o['run'], o['first_step'], 'entry', o['entry_gap_mm'], 'end', o['end_gap_mm'], o['reason'], 'actions', o['actions'], 'last5range', o['last5_range_at_end_mm'], 'maxposerr', o['max_pos_err_mm'], 'final poserr', o['final_pos_err_mm'])

# ---------- (3) transit segment outcomes by path length / holding
rows = []
for key in RUNS:
    b = label(load_build(key))
    by_step = {s['step']: s for s in b['steps']}
    for i, sg in enumerate(b['segments']):
        if sg['skill'] == 'set_gripper' or sg['skill'] == 'wait' or sg['n_actions'] == 0:
            continue
        holding = any(by_step[st]['held_objs'] for st in range(sg['first_step'], sg['last_step'] + 1))
        path = math.dist(sg['start_pos'], sg['end_pos'])
        ser = (sg.get('series') or {}).get('pos_err_mm') or []
        peak_speed = max(math.dist(by_step[st]['pos0'], by_step[st]['pos1']) * 1e3 for st in range(sg['first_step'], sg['last_step'] + 1))
        rows.append({'run': key, 'rev': b['rev'], 'seg': i, 'profile': sg['profile'], 'phase': sg.get('phase'), 'holding': holding, 'path_mm': round(path * 1e3, 1),
                     'reason': sg['reason'], 'actions': sg['n_actions'], 'final_err_mm': round(ser[-1], 2) if ser else None, 'peak_speed_mm_per_step': round(peak_speed, 1)})
out['motion_segments'] = rows
def tab(sel, name):
    n = len(sel); st = sum(1 for r in sel if r['reason'] == 'segment_stall')
    print('  %-50s n=%3d stalled=%3d (%.0f%%)' % (name, n, st, 100.0 * st / n if n else 0))
    return {'n': n, 'stalled': st}
tr = [r for r in rows if r['profile'] == 'transit']
out['transit_stall_table'] = {
    'transit, path>=100mm, holding': tab([r for r in tr if r['path_mm'] >= 100 and r['holding']], 'transit path>=100 mm, holding object'),
    'transit, path>=100mm, empty': tab([r for r in tr if r['path_mm'] >= 100 and not r['holding']], 'transit path>=100 mm, empty hand'),
    'transit, path<100mm, holding': tab([r for r in tr if r['path_mm'] < 100 and r['holding']], 'transit path<100 mm, holding object'),
    'transit, path<100mm, empty': tab([r for r in tr if r['path_mm'] < 100 and not r['holding']], 'transit path<100 mm, empty hand'),
    'contact profile': tab([r for r in rows if r['profile'] == 'contact'], 'contact-profile motion'),
}
# horizontal carries
car = [r for r in tr if r['phase'] == 'carry']
print('  carries (phase carry, transit):', len(car), 'stalled', sum(1 for r in car if r['reason'] == 'segment_stall'), 'peak speed median', np.median([r['peak_speed_mm_per_step'] for r in car]))
json.dump(out, open(os.path.join(RES, 'v3_failures_contacts_executor_rules.json'), 'w'), indent=1)
