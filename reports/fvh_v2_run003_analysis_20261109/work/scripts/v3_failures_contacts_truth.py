"""Compact dump of truth_terminal / truth_after_same_gripper_hold atoms for all runs."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v3_failures_contacts_common import *
out = {}
for key in RUNS:
    out[key] = {}
    for tag, fn in (('terminal', 'truth_terminal.json'), ('after_hold', 'truth_after_same_gripper_hold.json')):
        p = os.path.join(run_dir(key), 'trial', fn)
        if not os.path.exists(p):
            out[key][tag] = None; continue
        t = jload(p)
        atoms = []
        for a in t.get('atoms', []):
            n = a.get('numbers', {})
            atoms.append({'atom': a['atom'], 'kind': a.get('kind'), 'raw': a.get('raw'), 'strict': a.get('strict'),
                          'why_not': a.get('why_not'), 'checks': a.get('checks'), 'libero': a.get('libero'),
                          'origin': n.get('origin'), 'com': n.get('com'), 'tilt_deg': n.get('tilt_deg'),
                          'tilt_change_from_reset_deg': n.get('tilt_change_from_reset_deg'),
                          'com_margin_target_mm': n.get('com_margin_target_mm'),
                          'com_margin_support_polygon_mm': n.get('com_margin_support_polygon_mm'),
                          'env_contacts': n.get('env_contacts'), 'robot_contacts': n.get('robot_contacts'),
                          'other_supports': n.get('other_supports'), 'target_supports': n.get('target_supports'),
                          'speed_mps': n.get('speed_mps'), 'window_disp_mm': n.get('window_disp_mm'),
                          'low_z': n.get('low_z'), 'high_z': n.get('high_z'), 'numbers_keys': sorted(n.keys())})
        out[key][tag] = {'steps': t.get('steps'), 'state': t.get('state'), 'raw_conjunction': t.get('raw_conjunction'),
                         'strict_conjunction': t.get('strict_conjunction'), 'libero_success_status': t.get('libero_success_status'),
                         'atoms': atoms, 'top_keys': sorted(t.keys())}
json.dump(out, open(os.path.join(RES, 'v3_failures_contacts_truth.json'), 'w'), indent=1)
for key in RUNS:
    for tag in ('terminal', 'after_hold'):
        t = out[key][tag]
        if t is None:
            print(key, tag, 'MISSING'); continue
        print('==', key, tag, 'steps', t['steps'], 'raw', t['raw_conjunction'], 'strict', t['strict_conjunction'])
        for a in t['atoms']:
            lib = a['libero'] or {}
            print('    ', a['atom'], 'raw', a['raw'], 'strict', a['strict'], 'xy_mm', lib.get('xy_dist_mm'), 'xy_ok', lib.get('xy_ok'), 'z_ok', lib.get('z_ok'), 'contact', lib.get('contact'),
                  'tilt', a['tilt_deg'], 'origin', a['origin'], 'why_not', a['why_not'], 'robot_contacts', a['robot_contacts'], 'other_supports', a['other_supports'], 'env', a['env_contacts'])
