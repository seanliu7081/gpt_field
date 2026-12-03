"""What metric information about the plates did the model receive? (tool results; text fields only)"""
import json, os, sys, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v3_failures_contacts_common import *
PL = {'left': (-0.0045, -0.3232), 'right': (0.0054, 0.3109)}
out = {}
for key in RUNS:
    if RUNS[key][2] != 'T04':
        continue
    rows = []
    for e in load_events(key):
        if e['event'] != 'tool_result':
            continue
        for r in e['result'].get('results', []):
            rid = r.get('id', '')
            if 'plate' not in rid.lower():
                continue
            side = 'left' if 'left' in rid.lower() else 'right' if 'right' in rid.lower() else None
            vb = r.get('visible_bounds_m')
            pt = r.get('point_world_m') or r.get('xyz_world_m') or r.get('world_xyz_m') or r.get('position_world_m')
            keys = sorted(k for k in r.keys())
            row = {'step': e['step'], 'id': rid, 'kind': r.get('kind'), 'view': r.get('view'), 'status': r.get('status'), 'verified': r.get('verified'),
                   'identity_verified': r.get('identity_verified'), 'complete_object_extent': r.get('complete_object_extent'),
                   'region': r.get('region'), 'pixel': r.get('pixel'), 'visible_bounds_m': vb, 'point': pt}
            if vb and side:
                c = [(vb[0][i] + vb[1][i]) / 2 for i in range(3)]
                row['bounds_centre'] = [round(x, 4) for x in c]
                row['bounds_centre_minus_true_plate_centre_mm'] = [round((c[0] - PL[side][0]) * 1e3, 1), round((c[1] - PL[side][1]) * 1e3, 1)]
                row['bounds_size_mm'] = [round((vb[1][i] - vb[0][i]) * 1e3, 1) for i in range(3)]
            if pt and side:
                row['point_minus_true_plate_centre_mm'] = [round((pt[0] - PL[side][0]) * 1e3, 1), round((pt[1] - PL[side][1]) * 1e3, 1)]
            row['_keys'] = keys
            rows.append(row)
    out[key] = rows
    print('=====', key)
    for r in rows:
        print('  step %4d %-28s %-7s %-8s status=%-9s region=%s pixel=%s' % (r['step'], r['id'], r['kind'], r['view'], r['status'], r['region'], r['pixel']))
        if r.get('visible_bounds_m'):
            print('        bounds centre %s size %s mm; centre - true plate centre = %s mm' % (r.get('bounds_centre'), r.get('bounds_size_mm'), r.get('bounds_centre_minus_true_plate_centre_mm')))
        if r.get('point'):
            print('        point %s ; minus true centre %s mm' % ([round(x, 4) for x in r['point']], r.get('point_minus_true_plate_centre_mm')))
        if not r.get('visible_bounds_m') and not r.get('point'):
            print('        keys:', r['_keys'])
json.dump(out, open(os.path.join(RES, 'v3_failures_contacts_plate_measurements.json'), 'w'), indent=1)
