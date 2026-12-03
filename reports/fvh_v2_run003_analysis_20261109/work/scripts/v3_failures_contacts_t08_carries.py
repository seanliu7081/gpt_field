"""T08 (and all tasks) carry kinematics per closed period: gap trace, finger-contact loss, speed, decel, carry direction vs jaw axis."""
import json, os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v3_failures_contacts_common import *
from v3_failures_contacts_phases import load_build, label
from v3_failures_contacts_placement import rotvec_to_R

def run(key):
    b = label(load_build(key))
    steps = b['steps']; by_step = {s['step']: s for s in steps}; segs = b['segments']
    grasps = jload(os.path.join(RES, 'v3_failures_contacts_grasps.json'))['periods'][key]
    rows = []
    for g in grasps:
        if g['empty_close']:
            continue
        lo, hi = g['close_end_step'], g['closed_steps'][1]
        car = [sg for sg in segs if sg.get('phase') == 'carry' and sg['n_actions'] > 0 and lo < sg['first_step'] <= hi]
        lifts = [sg for sg in segs if sg.get('phase') == 'lift' and sg['n_actions'] > 0 and lo < sg['first_step'] <= hi]
        for sg in car:
            st = list(range(sg['first_step'], sg['last_step'] + 1))
            v = [math.dist(by_step[x]['pos0'], by_step[x]['pos1']) * 1e3 for x in st]
            dv = [v[i] - v[i - 1] for i in range(1, len(v))]
            d = np.array(sg['end_pos']) - np.array(sg['start_pos'])
            R = rotvec_to_R(by_step[st[0]]['rot1']); jaw = R[:, 1]
            dh = d.copy(); dh[2] = 0
            ang = math.degrees(math.acos(min(1, abs(float(np.dot(dh / (np.linalg.norm(dh) + 1e-12), jaw / np.linalg.norm(jaw)))))))
            held = [x for x in st if g['grasped_object'] in by_step[x]['held_objs']]
            rows.append({'run': key, 'rev': b['rev'], 'object': g['grasped_object'], 'carry_steps': [st[0], st[-1]], 'path_mm': round(float(np.linalg.norm(d)) * 1e3, 1),
                         'profile': sg['profile'], 'peak_speed_mm_per_step': round(max(v), 1), 'peak_decel_mm_per_step2': round(-min(dv), 1) if dv else None,
                         'peak_accel_mm_per_step2': round(max(dv), 1) if dv else None,
                         'gap_close_end': g['gap_close_end_mm'], 'gap_carry_start': round(by_step[st[0]]['gap0'], 2), 'gap_carry_end': round(by_step[st[-1]]['gap1'], 2),
                         'gap_min_in_carry': round(min(by_step[x]['gap1'] for x in st), 2),
                         'held_steps_in_carry': len(held), 'n_steps': len(st), 'lost_in_carry': len(held) < len(st) - 1,
                         'last_held_step': held[-1] if held else None, 'carry_dir_vs_jaw_axis_deg': round(ang, 1),
                         'carry_z_m': round(float(sg['start_pos'][2]), 3), 'outcome': sg['reason'],
                         'lift_profiles': [l['profile'] for l in lifts], 'lift_gap_change': [round(l['gap_end'] - l['gap_start'], 2) for l in lifts]})
    return rows

if __name__ == '__main__':
    allr = []
    for key in RUNS:
        allr += run(key)
    json.dump(allr, open(os.path.join(RES, 'v3_failures_contacts_carries.json'), 'w'), indent=1)
    print('run obj carry_steps path peakv decel gap(close_end/carry_start/carry_end/min) held/n lost dir_vs_jaw outcome lifts')
    for r in allr:
        print('%s %-19s %4d-%-4d %6.1f %5.1f %5.1f  %5.2f/%5.2f/%5.2f/%5.2f  %3d/%-3d %-5s %5.1f deg %-18s %s %s' % (
            r['run'], r['object'], r['carry_steps'][0], r['carry_steps'][1], r['path_mm'], r['peak_speed_mm_per_step'], r['peak_decel_mm_per_step2'] or 0,
            r['gap_close_end'], r['gap_carry_start'], r['gap_carry_end'], r['gap_min_in_carry'], r['held_steps_in_carry'], r['n_steps'], r['lost_in_carry'],
            r['carry_dir_vs_jaw_axis_deg'], r['outcome'], r['lift_profiles'], r['lift_gap_change']))
