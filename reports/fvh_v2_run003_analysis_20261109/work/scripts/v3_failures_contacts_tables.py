"""Emit markdown table fragments (results/v3_failures_contacts_tables.json) from the result JSONs."""
import json, os, sys, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v3_failures_contacts_common import *
ep = jload(RES + '/v3_failures_contacts_episodes.json')
calls = jload(RES + '/v3_failures_contacts_calls.json')
csum = jload(RES + '/v3_failures_contacts_calls_summary.json')
grasps = jload(RES + '/v3_failures_contacts_grasps.json')
place = jload(RES + '/v3_failures_contacts_placement.json')
carries = jload(RES + '/v3_failures_contacts_carries.json')
summ = jload(RES + '/v3_failures_contacts_summary.json')
inv = jload(RES + '/v3_failures_contacts_inventory.json')
T = {}
KIND = {'contact_motion': 'contact-profile motion', 'gripper': 'gripper action', 'transit': 'transit', 'hold': 'hold (model call)', 'wait': 'wait'}
def short(lbl):
    return (lbl.replace('porcelain_mug_1', 'white mug').replace('white_yellow_mug_1', 'yellow mug').replace('tomato_sauce_obstacle_1', 'can (obstacle)')
            .replace('moka_pot_1', 'pot 1').replace('moka_pot_2', 'pot 2').replace('flat_stove_1', 'stove').replace('basket_1', 'basket').replace('alphabet_soup_1', 'soup can')
            .replace('plate_2', 'right plate').replace('plate_1', 'left plate').replace('finger_body on arena', 'fingers on table').replace('cream_cheese_1', 'cream cheese'))
# 1. episode table
L = ['| Run (rev) | Pair | Actions first–last (span) | Active steps | Samples | Phases (samples) | Gripper at onset | Step kind (samples) | Boxes in map at onset |', '|---|---|---|---:|---:|---|---|---|---:|']
for k in ep:
    for e in ep[k]['episodes']:
        ph = ', '.join('%s %d' % (p, n) for p, n in sorted(e['phase_samples'].items(), key=lambda x: -x[1]))
        kd = ', '.join('%s %d' % (KIND.get(p, p), n) for p, n in sorted(e['kind_samples'].items(), key=lambda x: -x[1]))
        held = (' holding ' + short(e['onset_held'][0])) if e['onset_held'] else ''
        L.append('| %s (%s) | %s | %d–%d (%d) | %d | %d | %s | %s, gap %.1f mm%s | %s | %s |' % (
            k, e['rev'], short(e['label']), e['first_step'], e['last_step'], e['span_steps'], e['active_steps'], e['samples'], ph, e['onset_cmd'], e['onset_gap_mm'], held, kd,
            '–' if e['onset_map_boxes'] is None else e['onset_map_boxes']))
T['episodes'] = '\n'.join(L)
# 2. per-run by class
CL = ['palm on manipulated/goal object', 'robot (fingers) on table/scene', 'held object vs added obstacle', 'held object vs support/fixture (side, rim or off-region)']
L = ['| Run (rev) | Forbidden samples | Episodes | Palm on object | Fingers on table | Held object vs added obstacle | Held/touched object vs support or fixture |', '|---|---:|---:|---|---|---|---|']
tot = collections.defaultdict(lambda: [0, 0])
for k in RUNS:
    es = ep[k]['episodes']
    d = collections.defaultdict(lambda: [0, 0])
    for e in es:
        d[e['generic']][0] += 1; d[e['generic']][1] += e['samples']; tot[e['generic']][0] += 1; tot[e['generic']][1] += e['samples']
    L.append('| %s (%s) | %d | %d | %s |' % (k, RUNS[k][1], inv[k]['forbidden_contact_points'], len(es), ' | '.join(('%d ep / %d' % tuple(d[c])) if d[c][0] else '–' for c in CL)))
L.append('| **All 15 runs** | **%d** | **%d** | %s |' % (sum(inv[k]['forbidden_contact_points'] for k in RUNS), sum(len(ep[k]['episodes']) for k in RUNS), ' | '.join('**%d ep / %d**' % tuple(tot[c]) for c in CL)))
T['per_run_class'] = '\n'.join(L)
# 3. placements
L = ['| Run (rev) | Mug | Origin to plate centre, truth (mm) | Raw `on` | Tilt (deg) | Aim error (mm) | Grip-site error at release, xy (mm) | Object shift vs grip site, closure start to rest (mm) | Finger gap at closure end → release (mm) |', '|---|---|---:|---|---:|---:|---:|---:|---|']
for r in place:
    L.append('| %s (%s) | %s | %.1f | %s | %.1f | %.1f (x %+.1f, y %+.1f) | %.1f | %.1f (along jaw %+.1f) | %.1f → %.1f |' % (
        r['run'], r['rev'], 'white' if 'porcelain' in r['object'] else 'yellow', r['truth_xy_dist_mm'], 'pass' if r['raw'] else '**fail**', r['tilt_deg'], r['model_aim_error_norm_mm'], r['model_aim_error_mm'][0], r['model_aim_error_mm'][1],
        r['grip_site_error_norm_mm'], r['object_shift_norm_mm'], r['shift_along_jaw_axis_mm'], r['gap_close_end_mm'], r['gap_at_release_mm']))
T['placements'] = '\n'.join(L)
# 4. calls per run
def g(d, k):
    v = d['groups'].get(k, {'n': 0, 's': 0.0}); return '%d / %.0f' % (v['n'], v['s'])
L = ['| Run (rev) | Calls | Model s | Initial | After a measure | Checkpoint (observe / held / released) | Stall, no contact | Stall, contact | Gripper budget | Route refusal | Stall + budget + refusal: calls / s (share of model s) |', '|---|---:|---:|---|---|---|---|---|---|---|---|']
for k in RUNS:
    d = csum['per_run'][k]
    bc = d['by_class']
    cp = '%d / %d / %d' % (bc.get('checkpoint:observe', {'n': 0})['n'], bc.get('checkpoint:held', {'n': 0})['n'], bc.get('checkpoint:released', {'n': 0})['n'])
    L.append('| %s (%s) | %d | %.0f | %s | %s | %s | %s | %s | %s | %s | %d / %.0f (%.0f%%) |' % (k, d['rev'], d['calls'], d['model_s'], g(d, 'initial'), g(d, 'measure_followup'), cp,
             g(d, 'stall_no_contact'), g(d, 'stall_contact'), g(d, 'gripper_budget'), g(d, 'route_refusal'), d['stall_grip_route']['n'], d['stall_grip_route']['s'], 100 * d['stall_grip_route']['share_model_s']))
T['calls_per_run'] = '\n'.join(L)
L = ['| Revision | Runs | Calls | Model s | Stall, no contact | Stall, contact | Gripper budget | Route refusal | Sum: calls / s | Share of calls / of model s | Per run |', '|---|---:|---:|---:|---|---|---|---|---|---|---|']
for rev, d in csum['per_revision'].items():
    L.append('| %s | %d | %d | %.0f | %s | %s | %s | %s | %d / %.0f | %.0f%% / %.0f%% | %.1f calls, %.0f s |' % (rev, d['runs'], d['calls'], d['model_s'], g(d, 'stall_no_contact'), g(d, 'stall_contact'), g(d, 'gripper_budget'), g(d, 'route_refusal'),
             d['stall_grip_route']['n'], d['stall_grip_route']['s'], 100 * d['stall_grip_route']['share_calls'], 100 * d['stall_grip_route']['share_model_s'], d['stall_grip_route']['n'] / d['runs'], d['stall_grip_route']['s'] / d['runs']))
a = csum['all']
sg_n = sum(a[k]['n'] for k in ('stall_no_contact', 'stall_contact', 'gripper_budget', 'route_refusal')); sg_s = sum(a[k]['s'] for k in ('stall_no_contact', 'stall_contact', 'gripper_budget', 'route_refusal'))
L.append('| **All** | 15 | %d | %.0f | %d / %.0f | %d / %.0f | %d / %.0f | %d / %.0f | **%d / %.0f** | **%.0f%% / %.0f%%** | %.1f calls, %.0f s |' % (a['_calls']['n'], a['_calls']['s'], a['stall_no_contact']['n'], a['stall_no_contact']['s'], a['stall_contact']['n'], a['stall_contact']['s'],
         a['gripper_budget']['n'], a['gripper_budget']['s'], a['route_refusal']['n'], a['route_refusal']['s'], sg_n, sg_s, 100 * sg_n / a['_calls']['n'], 100 * sg_s / a['_calls']['s'], sg_n / 15, sg_s / 15))
T['calls_per_rev'] = '\n'.join(L)
T['calls_all'] = {'calls': a['_calls']['n'], 'model_s': a['_calls']['s'], 'sgr_n': sg_n, 'sgr_s': sg_s, 'chained': a['_chained'], 'recovery': a['_recovery'], 'measure_followup': a['measure_followup'], 'checkpoint': a['checkpoint'], 'initial': a['initial']}
# 5. grasps
L = ['| Run (rev) | Closures | Grasped (two-finger contact) | Empty closes | Lost before any open command | Re-grasp attempts | Largest gap creep while held (mm) |', '|---|---:|---:|---:|---:|---:|---:|']
for k in RUNS:
    r = summ['grasp_per_run'][k]
    L.append('| %s (%s) | %d | %d | %d | %d | %d | %.2f |' % (k, RUNS[k][1], r['closure_segments'], r['grasped'], r['empty_closes'], r['lost_before_open'], r['regrasp_attempts'], r['max_creep_mm']))
T['grasps_per_run'] = '\n'.join(L)
L = ['| Group | Runs | Closures | Grasped | Empty closes | Lost before open | Re-grasp attempts |', '|---|---:|---:|---:|---:|---:|---:|']
for key in ('task:T04', 'task:T07', 'task:T08', 'rev:r1', 'rev:r2', 'rev:r3', 'rev:r4', 'all:all'):
    r = summ['grasp_agg'][key]
    L.append('| %s | %d | %d | %d | %d | %d | %d |' % (key.replace('task:', '').replace('rev:', '').replace('all:all', '**All**'), r['runs'], r['closure_segments'], r['grasped'], r.get('empty_closes', 0), r.get('lost_before_open', 0), r.get('regrasp_attempts', 0)))
T['grasps_agg'] = '\n'.join(L)
# 6. T08 carries
L = ['| Run (rev) | Pot | Carry actions | Path (mm) | Peak speed (mm/step) | Peak decel (mm/step²) | Gap: closure end / carry start / carry end (mm) | Two-finger contact steps / carry steps | Lost |', '|---|---|---|---:|---:|---:|---|---|---|']
for r in carries:
    if 'moka' not in r['object']:
        continue
    L.append('| %s (%s) | %s | %d–%d | %.0f | %.1f | %.1f | %.2f / %.2f / %.2f | %d / %d | %s |' % (r['run'], r['rev'], 'pot 2 (near)' if r['object'].endswith('2') else 'pot 1 (far)', r['carry_steps'][0], r['carry_steps'][1], r['path_mm'], r['peak_speed_mm_per_step'], r['peak_decel_mm_per_step2'],
             r['gap_close_end'], r['gap_carry_start'], r['gap_carry_end'], r['held_steps_in_carry'], r['n_steps'], '**yes** (last held action %d)' % r['last_held_step'] if r['lost_in_carry'] else 'no'))
T['t08_carries'] = '\n'.join(L)
cs = [r for r in carries]
T['carry_stats'] = {'n': len(cs), 'stalled': sum(1 for r in cs if r['outcome'] == 'segment_stall'), 'peak_speed_min': min(r['peak_speed_mm_per_step'] for r in cs), 'peak_speed_max': max(r['peak_speed_mm_per_step'] for r in cs),
                    'decel_min': min(r['peak_decel_mm_per_step2'] for r in cs), 'decel_max': max(r['peak_decel_mm_per_step2'] for r in cs)}
# 7. stall detail table (no-contact)
S = summ['stalls']
L = ['| Stall class | n | Residual at stall (mm): min / median / max | Profile | Phases |', '|---|---:|---|---|---|']
for cls in ('overshoot (arm still returning, no contact)', 'rotation-coupled drift (still rotating)', 'contact'):
    ss = [s for s in S if s['class'] == cls]
    res = [s['residual_mm'] for s in ss]
    L.append('| %s | %d | %.1f / %.1f / %.1f | %s | %s |' % (cls, len(ss), min(res), float(np.median(res)), max(res), ', '.join('%s %d' % x for x in collections.Counter(s['profile'] for s in ss).items()), ', '.join('%s %d' % x for x in collections.Counter(s['phase'] for s in ss).most_common())))
T['stalls'] = '\n'.join(L)
ov = [s for s in S if s['class'].startswith('overshoot')]
T['overshoot_stats'] = {'n': len(ov), 'window_first_min': min(s['window_first_mm'] for s in ov), 'window_first_median': float(np.median([s['window_first_mm'] for s in ov])), 'window_first_max': max(s['window_first_mm'] for s in ov),
                        'n_first_le_4': sum(1 for s in ov if s['window_first_mm'] <= 4.0), 'peak_min': min(s['window_peak_mm'] for s in ov), 'peak_median': float(np.median([s['window_peak_mm'] for s in ov])), 'peak_max': max(s['window_peak_mm'] for s in ov),
                        'speed_min': min(s['speed_last3_mm_per_step'][-1] for s in ov), 'speed_max': max(s['speed_last3_mm_per_step'][-1] for s in ov), 'holding': sum(1 for s in ov if s['holding']),
                        'resid_4_8': sum(1 for s in ov if 4 <= s['residual_mm'] <= 8), 'resid_lt4': sum(1 for s in ov if s['residual_mm'] < 4), 'resid_gt8': sum(1 for s in ov if s['residual_mm'] > 8)}
json.dump(T, open(RES + '/v3_failures_contacts_tables.json', 'w'), indent=1)
for k, v in T.items():
    print('=====', k); print(v if isinstance(v, str) else json.dumps(v))
