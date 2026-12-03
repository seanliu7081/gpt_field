"""Build per-run processed tables (steps, segments, calls) from trace.jsonl + harness events.jsonl.

Conventions
  step      : 1-based action count = trace row 'step' (contact monitor action_index = step-1).
  segment   : one activated candidate (candidate_activated .. segment_result/candidate_failed).
              Covers trace steps act_step+1 .. end_step.
Outputs results/v3_failures_contacts_build_<run>.json
"""
import json, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v3_failures_contacts_common import *

FORB = ('robot_scene', 'robot_nonfinger_manipulated_object', 'robot_object', 'manipulated_object_scene')

def owner_of(s):
    return s.split(':', 1)[0]

def geom_of(s):
    return s.split(':', 1)[1]

def robot_part(geom):
    g = geom
    if 'hand_collision' in g:
        return 'palm'
    if 'pad' in g:
        return 'finger_pad'
    if 'finger' in g:
        return 'finger_body'
    return 'arm:' + g

def pair_key(cls, pair):
    """Body-level key: (class, A, B) with robot part naming."""
    a, b = pair
    oa, ob = owner_of(a), owner_of(b)
    ra, rb = oa.startswith('robot'), ob.startswith('robot')
    if ra and not rb:
        return (cls, robot_part(geom_of(a)), ob)
    if rb and not ra:
        return (cls, robot_part(geom_of(b)), oa)
    return (cls,) + tuple(sorted((oa, ob)))

def build(key):
    rows = load_trace(key)
    ev = load_events(key)
    # ---- segments from events
    segs = []; cur = None; calls = []; pending_feedback = {'kind': 'initial', 'reason': 'initial_observation'}
    map_boxes = 0; map_rev = 0; map_clear = None; map_hist = []
    last_req = None; last_done_seg = None
    for e in ev:
        k = e['event']
        if k == 'model_request':
            last_req = {'ordinal': e['ordinal'], 'step': e['step'], 'online_s_end': e['online_s'], 'latency_s': e['latency_s'],
                        'status': e['status'], 'trigger': dict(pending_feedback), 'answer': None,
                        'prev_segment_index': last_done_seg}
            calls.append(last_req)
        elif k == 'model_plan':
            a = e['answer']
            last_req['answer'] = {'status': a['status'], 'why': a['why'], 'n_segments': len(a['segments']),
                                  'n_measurements': len(a['measurements']),
                                  'obstacle_map': a.get('obstacle_map'),
                                  'segments': [{'id': s['id'], 'object': s['object'], 'checkpoint': s['checkpoint'],
                                                'checkpoint_object': s.get('checkpoint_object'),
                                                'candidates': [{kk: c.get(kk) for kk in ('skill', 'xyz_m', 'quaternion_wxyz', 'profile', 'gripper', 'max_steps')} for c in s['candidates']]}
                                               for s in a['segments']],
                                  'measurements': [{kk: m.get(kk) for kk in ('id', 'kind', 'query', 'view', 'region', 'pixel')} for m in a['measurements']]}
            if a['status'] == 'execute':
                if a.get('obstacle_map') is not None:
                    map_boxes = len(a['obstacle_map']['avoid_boxes']); map_rev += 1; map_clear = a['obstacle_map']['clearance_m']
                    map_hist.append({'step': e['step'], 'revision': map_rev, 'boxes': a['obstacle_map']['avoid_boxes'], 'clearance_m': map_clear})
                pending_feedback = {'kind': 'executing', 'reason': None}
            elif a['status'] == 'measure':
                pending_feedback = {'kind': 'measurement_result', 'reason': 'requested_measurements_returned'}
        elif k == 'tool_result':
            r = e['result']
            last_req['tool'] = {'elapsed_s': r.get('elapsed_s'), 'status': r.get('status'),
                                'results': [{'id': x.get('id'), 'kind': x.get('kind'), 'status': x.get('status'), 'source': x.get('source')} for x in r.get('results', [])]}
        elif k == 'candidate_activated':
            c = e['resolved']
            cur = {'seg_id': e['segment_id'], 'candidate': e['candidate'], 'act_step': e['step'], 'call_ordinal': last_req['ordinal'] if last_req else None,
                   'skill': c['skill'], 'profile': c['profile'], 'gripper': c['gripper'], 'target_xyz': c['xyz_m'], 'target_quat': c['quaternion_wxyz'],
                   'max_steps': c.get('max_steps'), 'map_revision': e.get('obstacle_map_revision'), 'map_boxes': map_boxes, 'map_clearance_m': map_clear,
                   'end_step': None, 'status': None, 'reason': None}
            segs.append(cur)
        elif k in ('segment_result', 'candidate_failed'):
            o = e['outcome']; evd = o.get('evidence') or {}
            seg_meta = e.get('segment') or {}
            tgt = cur if cur is not None and cur['end_step'] is None else None
            if tgt is None:
                # failure without activation record (should not happen)
                tgt = {'seg_id': seg_meta.get('id'), 'act_step': e['step'], 'orphan': True}
                segs.append(tgt)
            tgt.update(end_step=e['step'], status=o.get('status'), reason=o.get('reason'), event=k,
                       object=seg_meta.get('object'), checkpoint=seg_meta.get('checkpoint'), checkpoint_object=seg_meta.get('checkpoint_object'),
                       executed_steps=evd.get('executed_steps'), position_error_m=evd.get('position_error_m'),
                       orientation_error_rad=evd.get('orientation_error_rad'), gap_end_mm=evd.get('measured_gap_mm'),
                       detail=evd.get('detail') or o.get('detail'))
            recs = evd.get('segment_trace') or evd.get('segments') or []
            if recs:
                rec = recs[-1]
                tgt['entry_gap_mm'] = rec.get('entry_gap_mm')
                tgt['entry_pose'] = rec.get('entry_pose_wxyz')
                tgt['resolved_target_xyz'] = rec.get('target_xyz_m')
                rt = rec.get('routing')
                if rt:
                    tgt['routing'] = {kk: rt.get(kk) for kk in ('status', 'reason', 'obstacle_count', 'intersecting_box_count', 'straight_path_valid', 'path_length_m', 'clearance_m', 'map_revision', 'map_source')}
                    tgt['routing']['methods'] = (rt.get('planner') or {}).get('methods')
                    tgt['routing']['grid'] = rt.get('grid')
                    tgt['routing']['expanded_boxes'] = rt.get('expanded_boxes')
                    tgt['routing']['n_path_points'] = None if rt.get('path_xyz_m') is None else len(rt['path_xyz_m'])
                if rec.get('route_tracking'):
                    trk = rec['route_tracking']
                    tgt['route_tracking'] = {kk: trk.get(kk) for kk in ('status', 'reason', 'endpoint_distance_m', 'endpoint_reached', 'command_norm_m', 'endpoint_tolerance_m')}
                if rec.get('stall_evidence'):
                    tgt['stall_evidence'] = rec['stall_evidence']
                if rec.get('gap_change_evidence'):
                    tgt['gap_change_evidence'] = rec['gap_change_evidence']
                ms = rec.get('measurements')
                if ms:
                    tgt['series'] = {'pos_err_mm': [round(m['position_error_m'] * 1e3, 3) for m in ms],
                                     'ori_err_rad': [round(m['orientation_error_rad'], 5) for m in ms],
                                     'gap_mm': [round(m['gap_mm'], 3) for m in ms],
                                     'route_rem_mm': [None if 'route_remaining_m' not in m else round(m['route_remaining_m'] * 1e3, 3) for m in ms],
                                     'xyz': [[round(x, 5) for x in m['xyz_m']] for m in ms]}
                tgt['gap_stable'] = rec.get('gap_stable')
            last_done_seg = segs.index(tgt)
            cur = None
        elif k == 'handoff':
            evd = e.get('evidence') or {}
            pending_feedback = {'kind': 'execution_feedback', 'reason': e['reason'], 'state': evd.get('state'), 'object': evd.get('object'),
                                'remaining': e.get('remaining_segment_ids'), 'step': e['step']}
            # compact evidence for classification
            mr = evd.get('measured_result') or evd
            if isinstance(mr, dict):
                pending_feedback['seg_status'] = mr.get('status'); pending_feedback['seg_reason'] = mr.get('reason')
                ee = mr.get('evidence') or {}
                pending_feedback['position_error_m'] = ee.get('position_error_m'); pending_feedback['gap_mm'] = ee.get('measured_gap_mm')
                sg = (ee.get('segments') or [{}])[-1]
                rt = sg.get('routing') or {}
                pending_feedback['route_status'] = rt.get('status'); pending_feedback['route_reason'] = rt.get('reason')
        elif k == 'terminal':
            pass
    # link calls to triggering segment (last finished segment before the call)
    # ---- steps
    steps = []
    prev_counts = None; prev_pairs = {}
    seg_by_step = {}
    for i, s in enumerate(segs):
        if s.get('end_step') is None:
            # unfinished at stop: extends to last trace step
            s['end_step_open'] = rows[-1]['step'] if rows else None
            hi = s['end_step_open']
        else:
            hi = s['end_step']
        for st in range(s['act_step'] + 1, (hi or s['act_step']) + 1):
            seg_by_step[st] = i
    for r in rows:
        c = r['_counts']
        d = {}
        for kk in ('points_finger_object', 'points_manipulated_object_support', 'points_robot_scene', 'points_robot_nonfinger_manipulated_object',
                   'points_robot_object', 'points_manipulated_object_scene', 'forbidden_contact_points', 'checks', 'points_finger_articulated_part'):
            d[kk] = c[kk] - (prev_counts[kk] if prev_counts else 0)
        pd = {}
        for (cls, pair), pts in r['_pairs'].items():
            dp = pts - prev_pairs.get((cls, pair), 0)
            if dp:
                pd.setdefault(cls, []).append([list(pair), dp])
        prev_counts = c; prev_pairs = dict(r['_pairs'])
        st = r['step']
        prim = r['decision']['primitive']
        si = seg_by_step.get(st) if prim == 'measured_v2_fragment' else None
        steps.append({'step': st, 't': r['online_wall_s'], 'prim': prim, 'seg': si, 'phase_id': r['decision'].get('phase'),
                      'action': r['action'], 'pos0': r['before_state'][:3], 'pos1': r['after_state'][:3],
                      'rot1': r['after_state'][3:6],
                      'gap0': gap_mm(r['before_state']), 'gap1': gap_mm(r['after_state']),
                      'q1': r['after_state'][6:8],
                      'api': [(a['ordinal'], a['latency_s']) for a in r['decision'].get('api_calls', [])],
                      'd': d, 'pairs': pd, 'raw': r['_raw'], 'goal': r['decision'].get('goal_xyz_m'),
                      'decision_latency_s': r.get('decision_latency_s')})
    out = {'run': key, 'folder': RUNS[key][0], 'rev': RUNS[key][1], 'task': RUNS[key][2], 'n_steps': len(steps),
           'segments': segs, 'calls': calls, 'steps': steps, 'map_history': map_hist}
    return out

if __name__ == '__main__':
    keys = sys.argv[1:] or list(RUNS)
    for key in keys:
        out = build(key)
        json.dump(out, open(os.path.join(RES, 'v3_failures_contacts_build_%s.json' % key), 'w'))
        segs = out['segments']
        nfrag = sum(1 for s in out['steps'] if s['prim'] == 'measured_v2_fragment')
        nseg_steps = sum(1 for s in out['steps'] if s['seg'] is not None)
        print(key, 'steps', out['n_steps'], 'segments', len(segs), 'calls', len(out['calls']), 'fragment steps', nfrag, 'mapped', nseg_steps,
              'holds', out['n_steps'] - nfrag, 'unfinished segs', sum(1 for s in segs if s.get('end_step') is None), 'map revs', len(out['map_history']))
