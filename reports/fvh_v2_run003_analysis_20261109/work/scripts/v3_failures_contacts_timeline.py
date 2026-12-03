"""Compact harness event timeline for one run (text only)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v3_failures_contacts_common import *

def fmt_xyz(v):
    return None if v is None else '[' + ','.join('%.3f' % x for x in v) + ']'

def timeline(key, why_len=160):
    ev = load_events(key)
    lines = []
    for e in ev:
        k = e['event']; s = e['step']; t = e['online_s']
        if k == 'model_request':
            lines.append('%4d %7.1fs REQ #%d %s latency %.1fs' % (s, t, e['ordinal'], e['status'], e['latency_s']))
        elif k == 'model_plan':
            a = e['answer']
            om = a.get('obstacle_map')
            oms = 'null' if om is None else 'boxes=%d clr=%.3f' % (len(om['avoid_boxes']), om['clearance_m'])
            lines.append('%4d %7.1fs PLAN %s segs=%d meas=%d map=%s | %s' % (s, t, a['status'], len(a['segments']), len(a['measurements']), oms, a['why'][:why_len]))
            for sg in a['segments']:
                cs = []
                for c in sg['candidates']:
                    cs.append('%s/%s/%s %s' % (c['skill'], c['profile'], c['gripper'], fmt_xyz(c['xyz_m'])))
                lines.append('          . %s obj=%s chk=%s(%s) : %s' % (sg['id'], sg['object'], sg['checkpoint'], sg['checkpoint_object'], ' || '.join(cs)))
            for m in a['measurements']:
                lines.append('          . measure %s %s %s q=%s' % (m['id'], m['kind'], m['view'], m['query']))
        elif k == 'tool_result':
            r = e['result']
            lines.append('%4d %7.1fs TOOL status=%s elapsed=%.1fs results=%s' % (s, t, r.get('status'), r.get('elapsed_s') or -1, [(x.get('id'), x.get('status')) for x in r.get('results', [])]))
        elif k == 'candidate_activated':
            c = e['resolved']
            lines.append('%4d %7.1fs ACT  %s cand%d %s/%s/%s -> %s maprev=%s' % (s, t, e['segment_id'], e['candidate'], c['skill'], c['profile'], c['gripper'], fmt_xyz(c['xyz_m']), e['obstacle_map_revision']))
        elif k in ('segment_result', 'candidate_failed'):
            o = e['outcome']; evd = o.get('evidence', {})
            seg = (evd.get('segments') or [{}])[-1]
            rt = seg.get('routing') or {}
            extra = ''
            if rt:
                extra += ' route[obst=%s inter=%s straight=%s methods=%s len=%.3f st=%s]' % (rt.get('obstacle_count'), rt.get('intersecting_box_count'), rt.get('straight_path_valid'), (rt.get('planner') or {}).get('methods'), rt.get('path_length_m') or -1, rt.get('status'))
            if 'stall_evidence' in seg:
                se = seg['stall_evidence']
                extra += ' stall[pos %.1f->%.1f mm ori %.3f->%.3f]' % (se['position_error_start_m'] * 1e3, se['position_error_end_m'] * 1e3, se['orientation_error_start_rad'], se['orientation_error_end_rad'])
            if 'gap_change_evidence' in seg:
                extra += ' gaprise%s' % json.dumps(seg['gap_change_evidence'])
            pe = evd.get('position_error_m'); oe = evd.get('orientation_error_rad')
            lines.append('%4d %7.1fs %s %s %s/%s steps=%s poserr=%s orierr=%s gap=%s %s detail=%s' % (
                s, t, 'RES ' if k == 'segment_result' else 'CFAIL', (e.get('segment') or {}).get('id'), o.get('status'), o.get('reason'), evd.get('executed_steps'),
                None if pe is None else '%.1fmm' % (pe * 1e3), None if oe is None else '%.3f' % oe,
                None if evd.get('measured_gap_mm') is None else '%.1f' % evd['measured_gap_mm'], extra, (evd.get('detail') or o.get('detail') or '')[:80] if isinstance(evd, dict) else ''))
        elif k == 'handoff':
            evd = e.get('evidence') or {}
            lines.append('%4d %7.1fs HAND reason=%s state=%s obj=%s remaining=%s' % (s, t, e['reason'], evd.get('state'), evd.get('object'), e.get('remaining_segment_ids')))
        elif k == 'terminal':
            lines.append('%4d %7.1fs TERM %s | %s' % (s, t, e['kind'], e['reason'][:300]))
        else:
            lines.append('%4d %7.1fs %s %s' % (s, t, k, json.dumps({kk: vv for kk, vv in e.items() if kk not in ('event', 'step', 'online_s')})[:200]))
    return lines

if __name__ == '__main__':
    key = sys.argv[1]
    lo = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    hi = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
    show = False
    for l in timeline(key):
        try:
            s = int(l[:4]); show = lo <= s <= hi
        except ValueError:
            pass
        if show:
            print(l)
