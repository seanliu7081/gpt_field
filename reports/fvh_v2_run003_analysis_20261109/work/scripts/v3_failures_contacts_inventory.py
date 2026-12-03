"""Re-derive headline numbers per run from result.json / analysis.json / terminal status / truth."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v3_failures_contacts_common import *

out = {}
for key in RUNS:
    d = run_dir(key)
    res = jload(os.path.join(d, 'result.json'))
    ana = jload(os.path.join(d, 'analysis.json'))
    term = jload(os.path.join(d, 'trial', 'terminal_evaluator_status.json'))
    cfg = jload(os.path.join(d, 'configuration.json'))
    counts = term['collision']['counts']
    row = {
        'folder': RUNS[key][0], 'rev_expected': RUNS[key][1],
        'revision': ana.get('revision'), 'cfg_revision': cfg.get('revision'),
        'status': res.get('status'), 'steps': res.get('steps'),
        'online_wall_s': res.get('online_wall_s'),
        'model_decisions': res['agent_stats'].get('model_decisions'),
        'model_s': res['agent_stats']['timing'].get('model_s'),
        'vision_tool_s': res['agent_stats']['timing'].get('vision_tool_s'),
        'grasp_attempts_harness': res['agent_stats'].get('grasp_attempts'),
        'raw_at_terminal': res.get('raw_success_at_terminal'),
        'raw_after_hold': res.get('raw_success_after_same_gripper_hold'),
        'strict_at_terminal': res.get('strict_success_at_terminal'),
        'strict_after_hold': res.get('strict_success_after_same_gripper_hold'),
        'terminal_kind': (res.get('terminal_claim') or {}).get('kind'),
        'terminal_reason': (res.get('terminal_claim') or {}).get('reason'),
        'error': res.get('error'),
        'forbidden_contact_points': counts.get('forbidden_contact_points'),
        'points_robot_scene': counts.get('points_robot_scene'),
        'points_robot_object': counts.get('points_robot_object'),
        'points_robot_nonfinger_manipulated_object': counts.get('points_robot_nonfinger_manipulated_object'),
        'points_manipulated_object_scene': counts.get('points_manipulated_object_scene'),
        'points_finger_object': counts.get('points_finger_object'),
        'points_manipulated_object_support': counts.get('points_manipulated_object_support'),
        'task': res.get('task'), 'task_prompt': cfg.get('task_prompt'),
        'osc_translation_scale_m': cfg.get('osc_translation_scale_m'),
        'transit_command_cap_m': cfg.get('transit_command_cap_m'),
        'model_plan_types': ana.get('model_plan_types'),
    }
    out[key] = row
json.dump(out, open(os.path.join(RES, 'v3_failures_contacts_inventory.json'), 'w'), indent=1)
hdr = ['run', 'rev', 'status', 'steps', 'online_s', 'calls', 'model_s', 'raw_T', 'raw_H', 'strict_T', 'strict_H', 'forbid', 'rob_scene', 'rob_obj', 'palm_manip', 'manip_scene']
print('\t'.join(hdr))
for k, r in out.items():
    print('\t'.join(str(x) for x in [k, r['revision'], r['status'], r['steps'], round(r['online_wall_s'], 1), r['model_decisions'], round(r['model_s'], 1), r['raw_at_terminal'], r['raw_after_hold'], r['strict_at_terminal'], r['strict_after_hold'], r['forbidden_contact_points'], r['points_robot_scene'], r['points_robot_object'], r['points_robot_nonfinger_manipulated_object'], r['points_manipulated_object_scene']]))
for k, r in out.items():
    print(k, '|', r['task'], '|', r['terminal_kind'], '|', (r['terminal_reason'] or '')[:160], '| err:', r['error'], '| plans:', r['model_plan_types'], '| cap', r['transit_command_cap_m'])
