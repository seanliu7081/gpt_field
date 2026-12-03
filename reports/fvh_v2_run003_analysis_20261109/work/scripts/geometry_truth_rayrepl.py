"""Task 5d: complete the replication of the harness self-filter count `ray_intersections` (scene.py:327) by adding the
wrist-view hull intersections to the external-view ones computed in geometry_truth_robot.py, and check the stored
unresolved/disputed/self ray residuals of wrist-sourced points against the replicated residuals."""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from geometry_truth_common import *  # noqa

REVS = {1: 0, 4: 4, 10: 46, 18: 60}
kin, vis_model, col_model = robot_model()
snaps = snapshots()
prev = json.loads((RES / 'geometry_truth_robot.json').read_text())
out = {}
for rev, frame in REVS.items():
    scene = load_scene(rev); sn = snaps[rev - 1]; ev = sn['evidence']
    state8 = np.array(ev['captured_state8']); joints = np.array(ev['captured_joints'])
    shapes, bound = robot_shapes(vis_model, kin, state8, joints)
    slices = ev['scene_point_view_slices']
    rec = {'logged_ray_intersections': ev['self_filter']['ray_intersections'],
           'external_view_replicated': prev['frames'][str(frame)]['ray_intersections_replicated_sum'], 'wrist_view_replicated': 0,
           'per_kind': {}}
    K, T = camera(scene, 1)
    origin = camera_center(T)
    for kind in ('scene', 'unresolved', 'disputed', 'self'):
        if kind == 'scene':
            pts = scene['scene_points'].astype(float); idx = scene['point_source_indices']; stored = None
        else:
            pts = scene[f'{kind}_points'].astype(float); idx = scene[f'{kind}_source_indices']; stored = scene[f'{kind}_ray_residual_m']
        has = idx >= 0
        view, rows, cols = source_pixels(scene, np.where(has, idx, 0), slices)
        sel = np.flatnonzero(has & (view == 1))
        entry = np.full(len(pts), np.inf)
        for s in shapes:
            if s.contains(origin[None], 1e-7)[0]:
                continue
            mask = hull_polygon_mask(s, K, T, (512, 512))
            if mask is None:
                continue
            cand = sel[mask[rows[sel], cols[sel]]]
            for b in range(0, len(cand), 2048):
                ch = cand[b:b + 2048]
                entry[ch] = np.minimum(entry[ch], s.ray_entry_distances(origin, pts[ch]))
        resid = np.linalg.norm(pts - origin, axis=1) - entry
        fin = np.isfinite(resid)
        k = {'n_wrist_source': int(len(sel)), 'n_ray_hits_hull': int(fin.sum())}
        if fin.any():
            r = resid[fin]
            k['residual_measured_minus_entry_m'] = {'median': float(np.median(r)), 'q25': float(np.quantile(r, .25)), 'q75': float(np.quantile(r, .75)),
                                                    'frac_within_pm_6mm': float((np.abs(r) <= .006).mean())}
        if stored is not None and fin.any():
            st = stored[fin]; ok = np.isfinite(st)
            k['replication_check_vs_stored_residual'] = {'n_compared': int(ok.sum()), 'max_abs_diff_m': float(np.max(np.abs(st[ok] - r[ok]))) if ok.any() else None}
            # stored finite residual among wrist-sourced points that we did not replicate
            k['n_stored_finite_not_replicated'] = int((np.isfinite(stored[sel]) & ~fin[sel]).sum())
        rec['per_kind'][kind] = k
        rec['wrist_view_replicated'] += k['n_ray_hits_hull']
    rec['replicated_total'] = rec['external_view_replicated'] + rec['wrist_view_replicated']
    rec['replicated_minus_logged'] = rec['replicated_total'] - rec['logged_ray_intersections']
    out[frame] = rec
    print(frame, json.dumps({k: v for k, v in rec.items() if k != 'per_kind'}), json.dumps(rec['per_kind'])[:600])
jdump(out, RES / 'geometry_truth_rayrepl.json')
print('done')
