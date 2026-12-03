"""Shared loaders for the V3 failure/contact analysis (read-only on /workspace/gpt_field)."""
import json, os, glob
from collections import OrderedDict

ROOT = '/workspace/gpt_field/runs'
SCR = '/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003'
RES = SCR + '/results'
FIG = SCR + '/figures'
RUNS = OrderedDict([
    ('t04_001', ('V3_t04_can_obstacle_001', 'r1', 'T04')),
    ('t04_006', ('V3_t04_can_obstacle_006', 'r1', 'T04')),
    ('t04_008', ('V3_t04_can_obstacle_008', 'r1', 'T04')),
    ('t08_001', ('V3_t08_bottle_obstacle_001', 'r1', 'T08')),
    ('t08_004', ('V3_t08_bottle_obstacle_004', 'r1', 'T08')),
    ('t07_001', ('V3_t07_original_001', 'r1', 'T07')),
    ('t04_002', ('V3_t04_can_obstacle_002', 'r2', 'T04')),
    ('t04_009', ('V3_t04_can_obstacle_009', 'r2', 'T04')),
    ('t08_005', ('V3_t08_bottle_obstacle_005', 'r2', 'T08')),
    ('t04_003', ('V3_t04_can_obstacle_003', 'r3', 'T04')),
    ('t04_005', ('V3_t04_can_obstacle_005', 'r3', 'T04')),
    ('t04_007', ('V3_t04_can_obstacle_007', 'r3', 'T04')),
    ('t08_002', ('V3_t08_bottle_obstacle_002', 'r3', 'T08')),
    ('t08_003', ('V3_t08_bottle_obstacle_003', 'r3', 'T08')),
    ('t04_004', ('V3_t04_can_obstacle_004', 'r4', 'T04')),
])

def run_dir(key):
    return os.path.join(ROOT, 'foundation_vision_harness_' + RUNS[key][0])

def jload(path):
    with open(path) as f:
        return json.load(f)

def load_trace(key, slim=True):
    """Return list of action rows (dicts). slim drops bulky evaluator descriptors."""
    rows = []
    with open(os.path.join(run_dir(key), 'trial', 'trace.jsonl')) as f:
        for line in f:
            d = json.loads(line)
            if d.get('event') != 'action':
                continue
            if slim:
                col = d['evaluator']['collision']
                pairs = {}
                for cls, lst in col.get('pairs_by_class', {}).items():
                    for p in lst:
                        pairs[(cls, tuple(p['pair']))] = p['points']
                d['_pairs'] = pairs
                d['_counts'] = col['counts']
                d['_held'] = col.get('held_objects')
                d['_manip'] = col.get('manipulated_objects')
                d['_raw'] = d['evaluator'].get('raw_success')
                del d['evaluator']
            rows.append(d)
    return rows

def load_events(key):
    rows = []
    p = os.path.join(run_dir(key), 'trial', 'foundation_vision_harness_V3', 'events.jsonl')
    with open(p) as f:
        for line in f:
            rows.append(json.loads(line))
    return rows

def gap_mm(state8):
    return (state8[6] - state8[7]) * 1000.0
