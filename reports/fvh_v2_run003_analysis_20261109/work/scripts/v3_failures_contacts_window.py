"""Per-step dump for a run and step range: phase, command, gap, speed, finger contacts, contact deltas."""
import json, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v3_failures_contacts_common import *
from v3_failures_contacts_phases import load_build, label

def dump(key, lo, hi, every=1):
    b = label(load_build(key))
    print('step kind phase cmd gap_mm  speed_mm/step  pos(x,y,z)  act_xyz(norm)  finger{obj:{side:n}}  support forb{class:n}')
    for s in b['steps']:
        if not (lo <= s['step'] <= hi) or (s['step'] - lo) % every:
            continue
        sp = math.dist(s['pos0'], s['pos1']) * 1e3
        forb = {k.replace('points_', ''): v for k, v in s['d'].items() if k in ('points_robot_scene', 'points_robot_nonfinger_manipulated_object', 'points_robot_object', 'points_manipulated_object_scene') and v}
        print('%4d %-14s %-18s %-5s %6.2f %6.2f [%.4f %.4f %.4f] a[%.2f %.2f %.2f] %s sup %d %s' % (
            s['step'], s['kind'], s['phase'][:18], s['cmd'], s['gap1'], sp, s['pos1'][0], s['pos1'][1], s['pos1'][2],
            s['action'][0], s['action'][1], s['action'][2], json.dumps(s['finger_sides']), s['d']['points_manipulated_object_support'], forb or ''))

if __name__ == '__main__':
    dump(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 1)
