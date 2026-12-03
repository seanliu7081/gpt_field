"""Counts of harness event kinds, outcome reasons, handoff reasons, routing statuses for all runs."""
import json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v3_failures_contacts_common import *
for key in RUNS:
    ev = load_events(key)
    kinds = collections.Counter(e['event'] for e in ev)
    res = collections.Counter(); hand = collections.Counter(); cf = collections.Counter(); route = collections.Counter(); plans = collections.Counter(); reqs = collections.Counter()
    for e in ev:
        if e['event'] == 'segment_result':
            res[(e['outcome']['status'], e['outcome']['reason'])] += 1
            for seg in e['outcome'].get('evidence', {}).get('segments', []):
                rt = seg.get('routing')
                if rt:
                    route[(rt.get('status'), rt.get('reason'), rt.get('obstacle_count'), rt.get('intersecting_box_count'), rt.get('straight_path_valid'), tuple((rt.get('planner') or {}).get('methods') or []))] += 1
        elif e['event'] == 'candidate_failed':
            o = e['outcome']
            sub = None
            for seg in (o.get('evidence') or {}).get('segments', []) or []:
                rt = seg.get('routing') or {}
                sub = (rt.get('status'), rt.get('reason'))
            cf[(o.get('status'), o.get('reason'), sub)] += 1
        elif e['event'] == 'handoff':
            hand[(e['reason'], (e.get('evidence') or {}).get('state'))] += 1
        elif e['event'] == 'model_plan':
            plans[e['answer']['status']] += 1
        elif e['event'] == 'model_request':
            reqs[e['status']] += 1
    print('=====', key, RUNS[key][1], dict(kinds))
    print('   requests', dict(reqs), 'plans', dict(plans))
    print('   seg results', dict(res))
    print('   candidate_failed', dict(cf))
    print('   handoffs', dict(hand))
    print('   routes (status,reason,obst,intersecting,straight,methods)', dict(route))
