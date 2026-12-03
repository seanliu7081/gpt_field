"""Consolidated summaries: episode totals by class / phase / routing coverage, stall statistics, route refusals, grasp table."""
import json, os, sys, math, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v3_failures_contacts_common import *
from v3_failures_contacts_phases import load_build, label
ep = jload(os.path.join(RES, 'v3_failures_contacts_episodes.json'))
calls = jload(os.path.join(RES, 'v3_failures_contacts_calls.json'))
grasps = jload(os.path.join(RES, 'v3_failures_contacts_grasps.json'))
out = {}
# ---- episodes
E = [e for k in ep for e in ep[k]['episodes']]
tot_s = sum(e['samples'] for e in E)
print('EPISODES: runs with forbidden samples', sum(1 for k in ep if ep[k]['episodes']), 'episodes(gap<=6)', len(E), 'strict-contiguous runs', sum(e['strict_runs'] for e in E), 'samples', tot_s)
byc = collections.defaultdict(lambda: [0, 0, 0, set()])
for e in E:
    c = byc[e['generic']]; c[0] += 1; c[1] += e['samples']; c[2] += e['active_steps']; c[3].add(e['run'])
out['by_generic_class'] = {k: {'episodes': v[0], 'samples': v[1], 'active_steps': v[2], 'runs': sorted(v[3])} for k, v in byc.items()}
for k, v in sorted(byc.items(), key=lambda x: -x[1][1]):
    print('   %-58s episodes %2d samples %6d (%.1f%%) steps %4d runs %s' % (k, v[0], v[1], 100 * v[1] / tot_s, v[2], sorted(v[3])))
# by pair label
byl = collections.defaultdict(lambda: [0, 0])
for e in E:
    byl[(e['task'], e['label'])][0] += 1; byl[(e['task'], e['label'])][1] += e['samples']
out['by_pair'] = {'%s | %s' % k: {'episodes': v[0], 'samples': v[1]} for k, v in byl.items()}
for k, v in sorted(byl.items(), key=lambda x: -x[1][1]):
    print('   pair %-4s %-44s episodes %2d samples %6d' % (k[0], k[1], v[0], v[1]))
# routing coverage: samples by step kind, episodes by onset kind
kind_s = collections.Counter(); kind_e = collections.Counter(); phase_s = collections.Counter(); phase_e = collections.Counter(); box_s = collections.Counter(); box_e = collections.Counter()
for k in ep:
    for kk, v in ep[k]['samples_by_kind'].items():
        kind_s[kk] += v
    for kk, v in ep[k]['samples_by_phase'].items():
        phase_s[kk] += v
    for kk, v in ep[k]['transit_samples_by_boxes'].items():
        box_s[kk] += v
for e in E:
    kind_e[e['onset_kind']] += 1; phase_e[e['onset_phase']] += 1
    if e['onset_kind'] == 'transit':
        box_e['transit, boxes>0' if (e['onset_map_boxes'] or 0) > 0 else 'transit, no boxes'] += 1
unrouted_s = tot_s - kind_s['transit']; unrouted_e = len(E) - kind_e['transit']
print('SAMPLES by step kind', dict(kind_s), '-> unrouted (not transit-profile motion): %d of %d = %.1f%%' % (unrouted_s, tot_s, 100 * unrouted_s / tot_s))
print('EPISODES by onset kind', dict(kind_e), '-> onset in unrouted step: %d of %d = %.1f%%' % (unrouted_e, len(E), 100 * unrouted_e / len(E)))
print('transit samples by boxes', dict(box_s), 'transit-onset episodes by boxes', dict(box_e))
print('SAMPLES by phase', dict(phase_s)); print('EPISODES by onset phase', dict(phase_e))
# excluding the two user-stopped recoveries
E2 = [e for e in E if e['run'] not in ('t08_002', 't08_003')]
t2 = sum(e['samples'] for e in E2)
ks2 = collections.Counter()
for k in ep:
    if k in ('t08_002', 't08_003'):
        continue
    for kk, v in ep[k]['samples_by_kind'].items():
        ks2[kk] += v
print('EXCL user-stopped runs: episodes', len(E2), 'samples', t2, 'by kind', dict(ks2), 'unrouted %.1f%%' % (100 * (t2 - ks2['transit']) / t2), 'onset unrouted', sum(1 for e in E2 if e['onset_kind'] != 'transit'), 'of', len(E2))
out['coverage'] = {'samples_by_kind': dict(kind_s), 'episodes_by_onset_kind': dict(kind_e), 'samples_total': tot_s, 'episodes_total': len(E),
                   'unrouted_samples': unrouted_s, 'unrouted_episodes': unrouted_e, 'transit_samples_by_boxes': dict(box_s), 'transit_onset_episodes_by_boxes': dict(box_e),
                   'samples_by_phase': dict(phase_s), 'episodes_by_onset_phase': dict(phase_e),
                   'excl_user_stopped': {'episodes': len(E2), 'samples': t2, 'by_kind': dict(ks2)}}
# per-run table
print('PER RUN: run rev | episodes | by generic class (episodes/samples)')
out['per_run'] = {}
for k in ep:
    es = ep[k]['episodes']
    d = collections.defaultdict(lambda: [0, 0])
    for e in es:
        d[e['label']][0] += 1; d[e['label']][1] += e['samples']
    out['per_run'][k] = {'episodes': len(es), 'samples': ep[k]['forbidden_total'], 'by_pair': {kk: {'episodes': v[0], 'samples': v[1]} for kk, v in d.items()}}
    print('   %s %s | %2d | %s' % (k, ep[k]['rev'], len(es), '; '.join('%s %d/%d' % (kk, v[0], v[1]) for kk, v in d.items())))
# ---- stalls
S = []
for k in calls:
    for r in calls[k]['calls']:
        if 'stall' in r:
            s = dict(r['stall']); s['run'] = k; s['rev'] = calls[k]['rev']; s['latency_s'] = r['latency_s']; S.append(s)
print('STALLS total', len(S))
for cls in sorted(set(s['class'] for s in S)):
    ss = [s for s in S if s['class'] == cls]
    res = [s['residual_mm'] for s in ss]
    print('   %-45s n=%2d residual mm min %.1f median %.1f max %.1f | profiles %s | phases %s' % (cls, len(ss), min(res), float(np.median(res)), max(res), dict(collections.Counter(s['profile'] for s in ss)), dict(collections.Counter(s['phase'] for s in ss))))
    if cls.startswith('overshoot'):
        print('        window-first mm', sorted(s['window_first_mm'] for s in ss), 'peak mm', sorted(s['window_peak_mm'] for s in ss), 'speed at stall mm/step', sorted(round(s['speed_last3_mm_per_step'][-1], 1) for s in ss), 'holding', sum(1 for s in ss if s['holding']))
    if cls == 'contact':
        cc = collections.Counter()
        for s in ss:
            for kk in s['contact_samples_in_window']:
                cc[kk] += 1
        print('        contact kinds (stalls with)', dict(cc))
out['stalls'] = S
# ---- grasps
print('GRASPS per run: closures / grasped / empty / lost-before-open / re-grasp attempts / re-squeeze')
G = grasps['periods']
agg = collections.defaultdict(lambda: collections.Counter())
out['grasp_per_run'] = {}
for k in G:
    recs = G[k]
    labels = collections.Counter(); regr = 0
    for r in recs:
        lab = r['model_object']
        # normalise label words
        if labels[lab] > 0:
            regr += 1
        labels[lab] += 1
    row = {'closure_segments': sum(r['n_closures_in_period'] for r in recs), 'closed_periods': len(recs), 'grasped': sum(1 for r in recs if not r['empty_close']),
           'empty_closes': sum(1 for r in recs if r['empty_close']), 'lost_before_open': sum(1 for r in recs if r['slip_lost']), 'regrasp_attempts': regr,
           're_squeeze': sum(r['n_closures_in_period'] - 1 for r in recs), 'max_creep_mm': min([r['gap_creep_mm'] for r in recs if r['gap_creep_mm'] is not None] or [0])}
    out['grasp_per_run'][k] = row
    task = RUNS[k][2]; rev = RUNS[k][1]
    for kk, v in row.items():
        if kk != 'max_creep_mm':
            agg[('task', task)][kk] += v; agg[('rev', rev)][kk] += v; agg[('all', 'all')][kk] += v
    agg[('task', task)]['runs'] += 1; agg[('rev', rev)]['runs'] += 1; agg[('all', 'all')]['runs'] += 1
    print('   %s %s %s' % (k, rev, row))
out['grasp_agg'] = {'%s:%s' % k: dict(v) for k, v in agg.items()}
for k, v in sorted(agg.items()):
    print('   AGG', k, dict(v))
creeps = [(k, r['grasped_object'], r['gap_close_end_mm'], r['gap_creep_mm'], r['slip_lost']) for k in G for r in G[k] if r['gap_creep_mm'] is not None]
print('   gap creep <= -1 mm:', [(a, b, c, d, e) for a, b, c, d, e in creeps if d <= -1.0])
json.dump(out, open(os.path.join(RES, 'v3_failures_contacts_summary.json'), 'w'), indent=1, default=list)
