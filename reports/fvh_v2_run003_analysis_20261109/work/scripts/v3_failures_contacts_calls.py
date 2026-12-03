"""Classify every model call by trigger; classify stalls, gripper-budget exhaustions and route refusals."""
import json, os, sys, math, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v3_failures_contacts_common import *
from v3_failures_contacts_phases import load_build, label

TOL = {'transit': (4.0, 0.06), 'contact': (2.0, 0.04)}

def box_depth(p, box):
    """Signed distance of point p inside an expanded box: >0 = inside (min distance to a face), <0 = outside."""
    lo, hi = box['lower_xyz_m'], box['upper_xyz_m']
    d = [min(p[i] - lo[i], hi[i] - p[i]) for i in range(3)]
    return min(d)

def classify_stall(b, sg, by_step):
    ser = sg.get('series') or {}
    pe = ser.get('pos_err_mm') or []
    oe = ser.get('ori_err_rad') or []
    tol_p, tol_o = TOL[sg['profile']]
    win = pe[-12:]; wino = oe[-12:]
    last_steps = list(range(sg['last_step'] - len(win) + 1, sg['last_step'] + 1))
    contact = collections.Counter(); holding = False
    for st in last_steps:
        s = by_step[st]
        if s['held_objs']:
            holding = True
        if s['d']['points_manipulated_object_support']:
            contact['held_object_on_support'] += s['d']['points_manipulated_object_support']
        if s['d']['points_manipulated_object_scene']:
            contact['held_object_vs_scene(forbidden)'] += s['d']['points_manipulated_object_scene']
        if s['d']['points_robot_nonfinger_manipulated_object']:
            contact['palm_on_object(forbidden)'] += s['d']['points_robot_nonfinger_manipulated_object']
        if s['d']['points_robot_scene']:
            contact['robot_on_scene(forbidden)'] += s['d']['points_robot_scene']
        if s['d']['points_finger_object'] and not s['held_objs']:
            contact['open_or_single_finger_on_object'] += s['d']['points_finger_object']
    speed_last = [math.dist(by_step[st]['pos0'], by_step[st]['pos1']) * 1e3 for st in last_steps[-3:]]
    min_before_end = min(win[:-1]) if len(win) > 1 else None
    entered_tol = any(p <= tol_p for p in pe)
    dipped_in_window = any(p <= tol_p for p in win)
    ori_gain = (wino[0] - wino[-1]) if wino else 0.0
    peak_in_window = max(win) if win else None
    if contact:
        cls = 'contact'
    elif ori_gain > 0.05 and win and win[-1] > win[0]:
        cls = 'rotation-coupled drift (still rotating)'
    elif dipped_in_window or (entered_tol and win and win[-1] > tol_p) or (win and peak_in_window > win[0] + 0.5 and win[-1] < peak_in_window - 0.5):
        cls = 'overshoot (arm still returning, no contact)'
    else:
        cls = 'steady residual, no recorded contact'
    return {'class': cls, 'residual_mm': round(pe[-1], 2) if pe else None, 'tolerance_mm': tol_p, 'ori_err_rad': round(oe[-1], 4) if oe else None,
            'window_pos_err_mm': [round(x, 1) for x in win], 'min_pos_err_mm_all': round(min(pe), 2) if pe else None,
            'window_first_mm': round(win[0], 2) if win else None, 'window_peak_mm': round(peak_in_window, 2) if win else None, 'entered_tolerance': bool(entered_tol),
            'ori_gain_in_window_rad': round(ori_gain, 3), 'speed_last3_mm_per_step': [round(x, 2) for x in speed_last],
            'contact_samples_in_window': dict(contact), 'holding': holding, 'steps': sg['n_actions'], 'profile': sg['profile'],
            'phase': sg.get('phase')}

def analyse(key):
    b = label(load_build(key))
    steps = b['steps']; segs = b['segments']; by_step = {s['step']: s for s in steps}
    rows = []
    prev_empty_close_pending = False
    for c in b['calls']:
        trig = c['trigger']; ans = c['answer'] or {}
        row = {'ordinal': c['ordinal'], 'step': c['step'], 'latency_s': c['latency_s'], 'answer': ans.get('status'), 'n_segments': ans.get('n_segments'),
               'n_measurements': ans.get('n_measurements'), 'why': ans.get('why'), 'tool_s': (c.get('tool') or {}).get('elapsed_s')}
        kind = trig.get('kind'); reason = trig.get('reason')
        seg = segs[c['prev_segment_index']] if c.get('prev_segment_index') is not None else None
        if kind == 'initial':
            row['trigger'] = 'initial'
        elif kind == 'measurement_result':
            row['trigger'] = 'measure follow-up'
        elif kind == 'execution_feedback':
            if reason == 'visual_checkpoint':
                row['trigger'] = 'checkpoint:' + str(trig.get('state'))
            elif reason == 'batch_complete':
                row['trigger'] = 'batch complete'
            elif reason == 'segment_stall':
                row['trigger'] = 'segment_stall'
                row['stall'] = classify_stall(b, seg, by_step)
            elif reason == 'segment_budget_exhausted':
                if seg['skill'] == 'set_gripper':
                    row['trigger'] = 'gripper budget exhausted (%s)' % seg['gripper']
                    ser = (seg.get('series') or {}).get('gap_mm') or []
                    row['gripper'] = {'command': seg['gripper'], 'entry_gap_mm': round(seg.get('entry_gap_mm') or -1, 2), 'end_gap_mm': round(seg.get('gap_end_mm') or -1, 2),
                                      'budget_steps': seg.get('max_steps'), 'last5_gap_mm': [round(x, 2) for x in ser[-5:]],
                                      'last5_range_mm': round(max(ser[-5:]) - min(ser[-5:]), 2) if len(ser) >= 5 else None,
                                      'position_error_mm': None if seg.get('position_error_m') is None else round(seg['position_error_m'] * 1e3, 2)}
                else:
                    row['trigger'] = 'motion budget exhausted'
                    row['motion_budget'] = {'profile': seg['profile'], 'residual_mm': None if seg.get('position_error_m') is None else round(seg['position_error_m'] * 1e3, 2), 'steps': seg['n_actions']}
            elif reason == 'route_unavailable':
                rt = seg.get('routing') or {}; trk = seg.get('route_tracking') or {}
                sub = rt.get('reason') or trk.get('reason') or trk.get('status')
                row['trigger'] = 'route refusal'
                info = {'sub_reason': sub, 'actions_before_refusal': seg['n_actions'], 'obstacle_count': rt.get('obstacle_count'), 'clearance_m': rt.get('clearance_m'),
                        'detail': seg.get('detail'), 'route_status': rt.get('status'), 'tracking_status': trk.get('status')}
                # depth of the start / goal inside the expanded boxes
                ep = seg.get('entry_pose'); boxes = rt.get('expanded_boxes') or []
                if ep and boxes:
                    start = ep[:3]; goal = seg.get('resolved_target_xyz') or seg.get('target_xyz')
                    info['start_depth_in_box_mm'] = [round(box_depth(start, bx) * 1e3, 1) for bx in boxes]
                    info['goal_depth_in_box_mm'] = [round(box_depth(goal, bx) * 1e3, 1) for bx in boxes] if goal else None
                    cl = rt.get('clearance_m') or 0.0
                    info['start_depth_in_raw_box_mm'] = [round((box_depth(start, bx) - cl) * 1e3, 1) for bx in boxes]
                row['route'] = info
            else:
                row['trigger'] = 'other:' + str(reason)
        else:
            row['trigger'] = 'other:' + str(kind)
        row['trigger_segment'] = None if seg is None else {'skill': seg['skill'], 'profile': seg['profile'], 'phase': seg.get('phase'), 'steps': [seg.get('first_step'), seg.get('last_step')], 'status': seg.get('status'), 'reason': seg.get('reason')}
        rows.append(row)
    return rows, b

if __name__ == '__main__':
    allr = {}
    for key in RUNS:
        rows, b = analyse(key)
        allr[key] = {'rev': b['rev'], 'task': b['task'], 'calls': rows}
        print('=====', key, b['rev'], 'calls', len(rows), 'model_s %.1f' % sum(r['latency_s'] for r in rows))
        for r in rows:
            extra = ''
            if 'stall' in r:
                s = r['stall']
                extra = ' STALL[%s | resid %.1f mm tol %.0f | %s | %s | hold=%s | win %s | v %s | contact %s]' % (s['class'], s['residual_mm'], s['tolerance_mm'], s['profile'], s['phase'], s['holding'], s['window_pos_err_mm'], s['speed_last3_mm_per_step'], s['contact_samples_in_window'])
            if 'gripper' in r:
                g = r['gripper']
                extra = ' GRIP[%s entry %.1f end %.1f mm last5 %s range %s poserr %s]' % (g['command'], g['entry_gap_mm'], g['end_gap_mm'], g['last5_gap_mm'], g['last5_range_mm'], g['position_error_mm'])
            if 'route' in r:
                extra = ' ROUTE' + json.dumps(r['route'])
            if 'motion_budget' in r:
                extra = ' MBUDGET' + json.dumps(r['motion_budget'])
            print('  #%2d step %4d %5.1fs %-34s -> %-7s%s' % (r['ordinal'], r['step'], r['latency_s'], r['trigger'], r['answer'], extra))
    json.dump(allr, open(os.path.join(RES, 'v3_failures_contacts_calls.json'), 'w'), indent=1)
