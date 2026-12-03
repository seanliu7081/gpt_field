"""Survey forbidden contact pairs at terminal for all runs; check trace cumulative consistency and index alignment."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v3_failures_contacts_common import *
FORB = ('robot_scene', 'robot_nonfinger_manipulated_object', 'robot_object', 'manipulated_object_scene')
for key in RUNS:
    term = jload(os.path.join(run_dir(key), 'trial', 'terminal_evaluator_status.json'))
    col = term['collision']
    tot = col['counts']['forbidden_contact_points']
    print('=====', key, 'forbidden', tot, 'held', col.get('held_objects'), 'manip', col.get('manipulated_objects'), 'goal_objects', col.get('goal_objects'))
    for cls in FORB:
        for p in col['pairs_by_class'].get(cls, []):
            print('   ', cls, p['pair'], 'points', p['points'], 'first_action', p['first_action_index'], p['first_phase'])
    if tot == 0:
        continue
    rows = load_trace(key)
    # consistency: per-step delta of forbidden counter vs per-pair deltas
    prev_pairs = {}; prev_forb = 0; bad = 0; first_step = {}
    phases = set()
    for r in rows:
        forb = r['_counts']['forbidden_contact_points']
        dsum = 0
        for (cls, pair), pts in r['_pairs'].items():
            if cls in FORB:
                dp = pts - prev_pairs.get((cls, pair), 0)
                if dp < 0:
                    bad += 1
                if dp > 0 and (cls, pair) not in first_step:
                    first_step[(cls, pair)] = r['step']
                dsum += dp
        if dsum != forb - prev_forb:
            bad += 1
        prev_forb = forb
        prev_pairs = dict(r['_pairs'])
    print('   trace rows', len(rows), 'last step', rows[-1]['step'], 'final forbidden in trace', prev_forb, 'inconsistencies', bad)
    for cls in FORB:
        for p in col['pairs_by_class'].get(cls, []):
            k = (cls, tuple(p['pair']))
            print('      first step in trace', first_step.get(k), 'vs first_action_index', p['first_action_index'])
