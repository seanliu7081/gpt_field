"""Per-run and per-revision call/trigger summary (counts and model seconds)."""
import json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v3_failures_contacts_common import *
calls = jload(os.path.join(RES, 'v3_failures_contacts_calls.json'))
grasps = jload(os.path.join(RES, 'v3_failures_contacts_grasps.json'))['periods']
# recovery windows: (first call ordinal, last call ordinal) from physical events (see report)
RECOVERY = {'t04_007': (10, 13), 't08_002': (9, 28), 't08_003': (7, 18)}

def tclass(r):
    t = r['trigger']
    if t == 'segment_stall':
        c = r['stall']['class']
        if c == 'contact':
            return 'stall: contact (' + r['stall']['phase'] + ')'
        return 'stall: no contact (' + ('overshoot' if c.startswith('overshoot') else 'rotation drift' if c.startswith('rotation') else 'steady residual') + ')'
    return t

summary = {}; rev_tot = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0.0]))
all_tot = collections.defaultdict(lambda: [0, 0.0])
GROUPS = {'stall_no_contact': lambda c: c.startswith('stall: no contact'),
          'stall_contact': lambda c: c.startswith('stall: contact'),
          'gripper_budget': lambda c: c.startswith('gripper budget'),
          'route_refusal': lambda c: c == 'route refusal',
          'measure_followup': lambda c: c == 'measure follow-up',
          'checkpoint': lambda c: c.startswith('checkpoint'),
          'initial': lambda c: c == 'initial'}
print('run rev calls model_s | stall_nc n/s | stall_contact n/s | grip_budget n/s | route n/s | measure-followup n/s | checkpoint n/s | answered measure n | (stall+grip+route) n/s share')
for key, d in calls.items():
    rev = d['rev']; rows = d['calls']
    by = collections.defaultdict(lambda: [0, 0.0]); grp = collections.defaultdict(lambda: [0, 0.0])
    n_meas = 0; chained = [0, 0.0]; rec = [0, 0.0]
    prev_class = None
    for r in rows:
        c = tclass(r)
        by[c][0] += 1; by[c][1] += r['latency_s']
        for g, f in GROUPS.items():
            if f(c):
                grp[g][0] += 1; grp[g][1] += r['latency_s']
                rev_tot[rev][g][0] += 1; rev_tot[rev][g][1] += r['latency_s']
                all_tot[g][0] += 1; all_tot[g][1] += r['latency_s']
        if r['answer'] == 'measure':
            n_meas += 1
        # measure follow-up chained to a stall/budget/route trigger
        if c == 'measure follow-up' and prev_class is not None and (prev_class.startswith('stall') or prev_class.startswith('gripper budget') or prev_class == 'route refusal'):
            chained[0] += 1; chained[1] += r['latency_s']
        if c != 'measure follow-up':
            prev_class = c
        if key in RECOVERY and RECOVERY[key][0] <= r['ordinal'] <= RECOVERY[key][1]:
            rec[0] += 1; rec[1] += r['latency_s']
    tot_n = len(rows); tot_s = sum(r['latency_s'] for r in rows)
    sgr_n = sum(grp[g][0] for g in ('stall_no_contact', 'stall_contact', 'gripper_budget', 'route_refusal'))
    sgr_s = sum(grp[g][1] for g in ('stall_no_contact', 'stall_contact', 'gripper_budget', 'route_refusal'))
    rev_tot[rev]['_calls'][0] += tot_n; rev_tot[rev]['_calls'][1] += tot_s
    rev_tot[rev]['_chained'][0] += chained[0]; rev_tot[rev]['_chained'][1] += chained[1]
    rev_tot[rev]['_recovery'][0] += rec[0]; rev_tot[rev]['_recovery'][1] += rec[1]
    rev_tot[rev]['_answered_measure'][0] += n_meas
    rev_tot[rev]['_runs'][0] += 1
    all_tot['_calls'][0] += tot_n; all_tot['_calls'][1] += tot_s
    all_tot['_chained'][0] += chained[0]; all_tot['_chained'][1] += chained[1]
    all_tot['_recovery'][0] += rec[0]; all_tot['_recovery'][1] += rec[1]
    summary[key] = {'rev': rev, 'task': d['task'], 'calls': tot_n, 'model_s': tot_s, 'by_class': {k: {'n': v[0], 's': v[1]} for k, v in by.items()},
                    'groups': {k: {'n': v[0], 's': v[1]} for k, v in grp.items()}, 'answered_measure': n_meas,
                    'stall_grip_route': {'n': sgr_n, 's': sgr_s, 'share_calls': sgr_n / tot_n, 'share_model_s': sgr_s / tot_s},
                    'measure_followups_chained_to_stall_grip_route': {'n': chained[0], 's': chained[1]},
                    'recovery_window': {'n': rec[0], 's': rec[1]}}
    g = lambda k: '%d/%.0f' % (grp[k][0], grp[k][1])
    print('%s %s %2d %6.1f | %s | %s | %s | %s | %s | %s | %d | %d/%.0f %.0f%% calls %.0f%% s | chained meas %d/%.0f | recovery %d/%.0f' % (
        key, rev, tot_n, tot_s, g('stall_no_contact'), g('stall_contact'), g('gripper_budget'), g('route_refusal'), g('measure_followup'), g('checkpoint'), n_meas,
        sgr_n, sgr_s, 100 * sgr_n / tot_n, 100 * sgr_s / tot_s, chained[0], chained[1], rec[0], rec[1]))
print()
revs = {}
for rev, d in sorted(rev_tot.items()):
    n = d['_calls'][0]; s = d['_calls'][1]
    sgr_n = sum(d[g][0] for g in ('stall_no_contact', 'stall_contact', 'gripper_budget', 'route_refusal'))
    sgr_s = sum(d[g][1] for g in ('stall_no_contact', 'stall_contact', 'gripper_budget', 'route_refusal'))
    revs[rev] = {'runs': d['_runs'][0], 'calls': n, 'model_s': s, 'groups': {k: {'n': v[0], 's': v[1]} for k, v in d.items() if not k.startswith('_')},
                 'stall_grip_route': {'n': sgr_n, 's': sgr_s, 'share_calls': sgr_n / n, 'share_model_s': sgr_s / s},
                 'chained_measure_followups': {'n': d['_chained'][0], 's': d['_chained'][1]}, 'recovery_window': {'n': d['_recovery'][0], 's': d['_recovery'][1]},
                 'answered_measure': d['_answered_measure'][0]}
    print(rev, 'runs', d['_runs'][0], 'calls', n, 'model_s %.1f' % s, {k: '%d/%.0f' % (v[0], v[1]) for k, v in d.items() if not k.startswith('_')},
          '| stall+grip+route %d/%.0f = %.0f%% calls, %.0f%% s' % (sgr_n, sgr_s, 100 * sgr_n / n, 100 * sgr_s / s), '| chained', d['_chained'], '| recovery', d['_recovery'], '| per-run mean: %.1f calls %.0f s' % (sgr_n / d['_runs'][0], sgr_s / d['_runs'][0]))
n = all_tot['_calls'][0]; s = all_tot['_calls'][1]
sgr_n = sum(all_tot[g][0] for g in ('stall_no_contact', 'stall_contact', 'gripper_budget', 'route_refusal'))
sgr_s = sum(all_tot[g][1] for g in ('stall_no_contact', 'stall_contact', 'gripper_budget', 'route_refusal'))
print('ALL calls', n, 'model_s %.1f' % s, {k: '%d/%.0f' % (v[0], v[1]) for k, v in all_tot.items()}, '| stall+grip+route %d/%.0f = %.0f%% calls, %.0f%% s' % (sgr_n, sgr_s, 100 * sgr_n / n, 100 * sgr_s / s))
json.dump({'per_run': summary, 'per_revision': revs, 'all': {k: {'n': v[0], 's': v[1]} for k, v in all_tot.items()}, 'recovery_windows': RECOVERY},
          open(os.path.join(RES, 'v3_failures_contacts_calls_summary.json'), 'w'), indent=1)
