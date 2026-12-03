"""Print per-step measurement series for the segment_result that ends at a given step."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v3_failures_contacts_common import *
key = sys.argv[1]; end_step = int(sys.argv[2]); last_n = int(sys.argv[3]) if len(sys.argv) > 3 else 40
for e in load_events(key):
    if e['event'] == 'segment_result' and e['step'] == end_step:
        o = e['outcome']; ev = o['evidence']
        print('outcome', o['status'], o['reason'], 'executed', ev.get('executed_steps'))
        for rec in ev['segment_trace']:
            print(' skill', rec['skill'], 'profile', rec['request']['profile'], 'target', rec['target_xyz_m'], 'entry_gap', rec['entry_gap_mm'], 'status', rec['status'], rec['reason'])
            if 'route_tracking' in rec:
                print(' route_tracking', {k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec['route_tracking'].items() if k not in ('reference_xyz', 'command_target_xyz')})
            if 'stall_evidence' in rec:
                print(' stall_evidence', rec['stall_evidence'])
            for m in rec['measurements'][-last_n:]:
                print('   fs %3d pos_err %.2f mm ori_err %.4f gap %.2f cmd %s route_rem %s xyz %s' % (
                    m['at_fragment_step'], m['position_error_m'] * 1e3, m['orientation_error_rad'], m['gap_mm'], m['gripper_command'],
                    None if 'route_remaining_m' not in m else '%.2f mm' % (m['route_remaining_m'] * 1e3), [round(x, 4) for x in m['xyz_m']]))
