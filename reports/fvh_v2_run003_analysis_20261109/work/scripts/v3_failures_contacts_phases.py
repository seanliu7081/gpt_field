"""Phase labels per segment/step + finger-contact holding flags. Library used by other scripts.

Phase rule (analysis convention, not harness code):
  A "gross move" is a transit-profile motion segment whose executed horizontal displacement exceeds H = 30 mm
  (contact-profile segments are limited to an 80 mm envelope and are treated as fine motion).
  closed period (after a close until next open): motion before the first gross move with dz>=0 -> lift;
      motion after the last gross move with dz<0 or contact profile -> placement descent; else carry.
  open period: motion after the last gross move of a period that ends in a close -> descent to grasp; any other
      vertical-dominant descent (dz<-5 mm, |dz|>horizontal) -> descent to grasp (aborted/retry attempts);
      everything else -> approach (includes back-off and repositioning between attempts).
  after a release: the leading motion segments that go up (dz>0, horizontal<=H) -> retreat.
  open period at the end of the run: leading upward segments after release -> retreat, others -> approach.
"""
import json, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v3_failures_contacts_common import *

H_GROSS_M = 0.030

def load_build(key):
    return jload(os.path.join(RES, 'v3_failures_contacts_build_%s.json' % key))

def finger_side(geom):
    if 'finger1' in geom:
        return 'f1'
    if 'finger2' in geom:
        return 'f2'
    return None

def label(b):
    steps = b['steps']; segs = b['segments']
    by_step = {s['step']: s for s in steps}
    # geometry of each segment from executed steps
    for i, sg in enumerate(segs):
        st = [s for s in steps if s['seg'] == i]
        sg['n_actions'] = len(st)
        if st:
            p0 = st[0]['pos0']; p1 = st[-1]['pos1']
            sg['first_step'] = st[0]['step']; sg['last_step'] = st[-1]['step']
            sg['disp'] = [p1[j] - p0[j] for j in range(3)]
            sg['horiz'] = math.hypot(sg['disp'][0], sg['disp'][1])
            sg['start_pos'] = p0; sg['end_pos'] = p1
            sg['gap_start'] = st[0]['gap0']; sg['gap_end'] = st[-1]['gap1']
        else:
            sg['first_step'] = sg['last_step'] = None
            sg['disp'] = [0, 0, 0]; sg['horiz'] = 0.0
    # periods
    state = 'open'; after_release = False
    periods = []; curp = {'state': 'open', 'segs': [], 'after_release': False}
    for i, sg in enumerate(segs):
        if sg['skill'] == 'set_gripper':
            if sg['gripper'] == 'close':
                sg['phase'] = 'close (grasp)'
                curp['ends_with'] = 'close'; periods.append(curp)
                curp = {'state': 'closed', 'segs': [], 'after_release': False}
            else:
                sg['phase'] = 'release' if curp['state'] == 'closed' else 'open (no-op)'
                was_closed = curp['state'] == 'closed'
                curp['ends_with'] = 'open'; periods.append(curp)
                curp = {'state': 'open', 'segs': [], 'after_release': was_closed}
        elif sg['skill'] == 'wait':
            sg['phase'] = 'wait'
        else:
            curp['segs'].append(i)
    curp['ends_with'] = 'end'; periods.append(curp)
    for p in periods:
        ids = [i for i in p['segs'] if segs[i]['n_actions'] > 0]
        for i in p['segs']:
            if segs[i]['n_actions'] == 0:
                segs[i]['phase'] = 'refused (no action)'
        if not ids:
            continue
        gross = [n for n, i in enumerate(ids) if segs[i]['horiz'] > H_GROSS_M and segs[i]['profile'] == 'transit']
        if p['state'] == 'closed':
            first_g = gross[0] if gross else None; last_g = gross[-1] if gross else None
            for n, i in enumerate(ids):
                dz = segs[i]['disp'][2]
                if first_g is None:
                    segs[i]['phase'] = 'lift' if dz >= 0 else 'placement descent'
                elif n < first_g:
                    segs[i]['phase'] = 'lift' if dz >= 0 else 'carry'
                elif n > last_g:
                    segs[i]['phase'] = 'placement descent' if (dz < 0 or segs[i]['profile'] == 'contact') else 'carry'
                else:
                    segs[i]['phase'] = 'carry'
        else:
            last_g = gross[-1] if gross else -1
            for n, i in enumerate(ids):
                dz = segs[i]['disp'][2]
                if p['ends_with'] == 'close' and n > last_g:
                    segs[i]['phase'] = 'descent to grasp'
                elif dz < -0.005 and abs(dz) > segs[i]['horiz']:
                    segs[i]['phase'] = 'descent to grasp'      # vertical-dominant descent with an open gripper (incl. aborted/retry attempts)
                else:
                    segs[i]['phase'] = 'approach'               # includes back-off and repositioning between attempts
            if p['after_release']:
                for n, i in enumerate(ids):
                    dz = segs[i]['disp'][2]
                    if segs[i]['horiz'] <= H_GROSS_M and (dz > 0 or segs[i]['n_actions'] <= 2):
                        segs[i]['phase'] = 'retreat'
                    else:
                        break
    # per-step labels
    last_phase = 'initial'
    for s in steps:
        cmd = 'close' if s['action'][6] > 0 else 'open'
        s['cmd'] = cmd
        if s['seg'] is not None:
            sg = segs[s['seg']]
            s['phase'] = sg.get('phase', '?')
            s['kind'] = ('transit' if (sg['skill'] in ('move_to_pose', 'move_relative', 'approach') and sg['profile'] == 'transit') else
                         'contact_motion' if sg['skill'] in ('move_to_pose', 'move_relative', 'approach') else
                         'gripper' if sg['skill'] == 'set_gripper' else 'wait')
            s['map_boxes'] = sg.get('map_boxes', 0)
            rt = sg.get('routing') or {}
            s['route_obstacles'] = rt.get('obstacle_count'); s['route_intersecting'] = rt.get('intersecting_box_count')
            last_phase = s['phase']
        else:
            s['phase'] = last_phase; s['kind'] = 'hold'
            s['map_boxes'] = None; s['route_obstacles'] = None; s['route_intersecting'] = None
        # finger contacts per object (pair-level; top-12 truncation checked separately)
        sides = {}
        for pair, dp in s['pairs'].get('finger_object', []):
            a, bb = pair
            rob, obj = (a, bb) if a.startswith('robot') else (bb, a)
            side = finger_side(rob.split(':', 1)[1])
            sides.setdefault(obj.split(':', 1)[0], {}).setdefault(side, 0)
            sides[obj.split(':', 1)[0]][side] += dp
        s['finger_sides'] = sides
        s['pair_sum_finger'] = sum(dp for _, dp in s['pairs'].get('finger_object', []))
        s['held_objs'] = sorted(o for o, d in sides.items() if d.get('f1') and d.get('f2'))
        s['touch_objs'] = sorted(sides)
    return b

if __name__ == '__main__':
    for key in (sys.argv[1:] or list(RUNS)):
        b = label(load_build(key))
        mism = sum(1 for s in b['steps'] if s['pair_sum_finger'] != s['d']['points_finger_object'])
        print('=====', key, 'finger pair-sum mismatches (top-12 truncation):', mism, 'of', len(b['steps']))
        for i, sg in enumerate(b['segments']):
            print('  %2d call#%s %-11s %4s-%-4s %-12s %-8s %-5s dxy %5.1f dz %6.1f mm gap %5.1f->%5.1f %-9s %-24s %-20s boxes %s obj=%s chk=%s' % (
                i, sg['call_ordinal'], sg['seg_id'], sg['first_step'], sg['last_step'], sg['skill'], sg['profile'], sg['gripper'],
                sg['horiz'] * 1e3, sg['disp'][2] * 1e3, sg.get('gap_start') or -1, sg.get('gap_end') or -1, sg['status'], sg['reason'], sg.get('phase'),
                sg.get('map_boxes'), sg.get('object'), sg.get('checkpoint')))
