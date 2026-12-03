"""Contact episodes for every run (forbidden classes), by owner-pair/robot-part key.

Episode = maximal run of actions adding samples for the same key; gaps <= MERGE_GAP actions are merged
(plan definition: INTEGRATED_PLAN.md:1108, cross_eval_methodology.md §1b, merge gap 6). Strict-contiguous
(gap 0) run counts are reported alongside.
"""
import json, os, sys, math, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v3_failures_contacts_common import *
from v3_failures_contacts_phases import load_build, label
from v3_failures_contacts_build import pair_key, FORB, owner_of, geom_of, robot_part

MERGE_GAP = 6
OBSTACLES = ('tomato_sauce_obstacle_1', 'ketchup_obstacle_1')

def nice_label(key3):
    cls, a, b = key3
    if cls == 'robot_nonfinger_manipulated_object':
        return '%s on %s' % (a, b)
    if cls == 'robot_scene':
        return '%s on %s' % (a, b)
    if cls == 'robot_object':
        return '%s on %s (other object)' % (a, b)
    return '%s vs %s' % (a, b)

def generic_class(key3):
    cls, a, b = key3
    if cls == 'robot_nonfinger_manipulated_object':
        return 'palm on manipulated/goal object'
    if cls == 'robot_scene':
        return 'robot (fingers) on table/scene'
    if cls == 'robot_object':
        return 'robot on other object'
    if a in OBSTACLES or b in OBSTACLES:
        return 'held object vs added obstacle'
    return 'held object vs support/fixture (side, rim or off-region)'

def run_episodes(key):
    b = label(load_build(key))
    steps = b['steps']
    per_key = collections.defaultdict(dict)   # key -> step -> samples
    geoms = collections.defaultdict(collections.Counter)
    for s in steps:
        for cls in FORB:
            for pair, dp in s['pairs'].get(cls, []):
                k3 = pair_key(cls, pair)
                # order manipulated_object_scene so the finger-touched object is first
                if cls == 'manipulated_object_scene':
                    a, bb = k3[1], k3[2]
                    touched = set(s['touch_objs'])
                    if bb in touched and a not in touched:
                        k3 = (cls, bb, a)
                    elif a in OBSTACLES or a.startswith(('plate', 'flat_stove', 'basket', 'living_room', 'kitchen', 'arena', 'table')):
                        k3 = (cls, bb, a)
                per_key[k3][s['step']] = per_key[k3].get(s['step'], 0) + dp
                geoms[k3][tuple(pair)] += dp
    by_step = {s['step']: s for s in steps}
    episodes = []
    for k3, d in per_key.items():
        st = sorted(d)
        runs = []; strict = 0
        cur = [st[0]]
        prev = st[0]; strict = 1
        for x in st[1:]:
            if x - prev > 1:
                strict += 1
            if x - prev - 1 <= MERGE_GAP:
                cur.append(x)
            else:
                runs.append(cur); cur = [x]
            prev = x
        runs.append(cur)
        for r in runs:
            samples = sum(d[x] for x in r)
            ph = collections.Counter(); kd = collections.Counter(); cmd = collections.Counter(); boxes = collections.Counter(); held = collections.Counter(); segs = []
            strict_runs = 1 + sum(1 for i in range(1, len(r)) if r[i] - r[i - 1] > 1)
            for x in r:
                s = by_step[x]
                ph[s['phase']] += d[x]; kd[s['kind']] += d[x]; cmd[s['cmd']] += d[x]
                boxes['boxes>0' if (s['map_boxes'] or 0) > 0 else 'no boxes'] += d[x]
                held[','.join(s['held_objs']) or '-'] += d[x]
                if s['seg'] is not None and s['seg'] not in segs:
                    segs.append(s['seg'])
            s0 = by_step[r[0]]
            v0 = math.dist(s0['pos0'], s0['pos1']) / 0.05
            sg0 = b['segments'][s0['seg']] if s0['seg'] is not None else None
            episodes.append({'run': key, 'rev': b['rev'], 'task': b['task'], 'key': list(k3), 'label': nice_label(k3), 'generic': generic_class(k3),
                             'first_step': r[0], 'last_step': r[-1], 'span_steps': r[-1] - r[0] + 1, 'active_steps': len(r), 'strict_runs': strict_runs,
                             'samples': samples, 'onset_phase': s0['phase'], 'onset_kind': s0['kind'], 'onset_cmd': s0['cmd'],
                             'onset_gap_mm': round(s0['gap0'], 1), 'onset_speed_mm_s': round(v0 * 1e3, 1),
                             'onset_map_boxes': s0['map_boxes'], 'onset_route_obstacles': s0['route_obstacles'], 'onset_route_intersecting': s0['route_intersecting'],
                             'onset_held': s0['held_objs'], 'onset_touch': s0['touch_objs'],
                             'onset_segment': None if sg0 is None else {'index': s0['seg'], 'skill': sg0['skill'], 'profile': sg0['profile'], 'object': sg0.get('object'),
                                                                        'status': sg0.get('status'), 'reason': sg0.get('reason'), 'steps': [sg0['first_step'], sg0['last_step']]},
                             'phase_samples': dict(ph), 'kind_samples': dict(kd), 'cmd_samples': dict(cmd), 'boxes_samples': dict(boxes), 'held_samples': dict(held),
                             'segments': segs, 'gap_range_mm': [round(min(by_step[x]['gap1'] for x in r), 1), round(max(by_step[x]['gap1'] for x in r), 1)],
                             'top_geoms': [[list(p), n] for p, n in geoms[k3].most_common(4)]})
    episodes.sort(key=lambda e: e['first_step'])
    # per-step kind totals for unrouted fraction
    tot = collections.Counter(); totph = collections.Counter(); totbox = collections.Counter()
    for s in steps:
        f = s['d']['forbidden_contact_points']
        if f:
            tot[s['kind']] += f; totph[s['phase']] += f
            if s['kind'] == 'transit':
                totbox['transit, boxes>0' if (s['map_boxes'] or 0) > 0 else 'transit, no boxes'] += f
    return {'run': key, 'rev': b['rev'], 'task': b['task'], 'episodes': episodes, 'samples_by_kind': dict(tot), 'samples_by_phase': dict(totph),
            'transit_samples_by_boxes': dict(totbox), 'forbidden_total': sum(tot.values())}

if __name__ == '__main__':
    allr = {}
    for key in RUNS:
        r = run_episodes(key)
        allr[key] = r
        if not r['episodes']:
            print('=====', key, r['rev'], 'no forbidden samples'); continue
        print('=====', key, r['rev'], 'forbidden', r['forbidden_total'], 'episodes(gap<=6)', len(r['episodes']), 'strict runs', sum(e['strict_runs'] for e in r['episodes']),
              '| by kind', r['samples_by_kind'], '| transit by boxes', r['transit_samples_by_boxes'])
        for e in r['episodes']:
            print('   %-44s %4d-%-4d span %3d act %3d strict %2d samples %5d onset[%s|%s|%s gap %.1f v %.0f mm/s boxes %s held %s] phases %s kinds %s' % (
                e['label'], e['first_step'], e['last_step'], e['span_steps'], e['active_steps'], e['strict_runs'], e['samples'],
                e['onset_phase'], e['onset_kind'], e['onset_cmd'], e['onset_gap_mm'], e['onset_speed_mm_s'], e['onset_map_boxes'], e['onset_held'],
                e['phase_samples'], e['kind_samples']))
    json.dump(allr, open(os.path.join(RES, 'v3_failures_contacts_episodes.json'), 'w'), indent=1)
