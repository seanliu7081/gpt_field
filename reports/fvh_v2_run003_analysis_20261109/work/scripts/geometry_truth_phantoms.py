"""Task 5c: label every saved point (scene=external obstacle set, unresolved, disputed, self) by the TRUE surface at its
source pixel (robot / object / table / none) using the exact truth depth maps, and measure DA3-vs-truth per class.
Answers: how many 'external' obstacle points were phantoms generated from robot pixels, and where they are."""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from geometry_truth_common import *  # noqa

REVS = {1: 0, 4: 4, 10: 46, 18: 60}
layout = truth_layout()
snaps = snapshots()
out = {}
for rev, frame in REVS.items():
    scene = load_scene(rev); sn = snaps[rev - 1]; ev = sn['evidence']
    slices = ev['scene_point_view_slices']
    eef = np.array(ev['captured_state8'][:3])
    res = {'eef_xyz': eef.tolist()}
    for ci, cam_name in ((0, 'external'), (1, 'wrist')):
        K, T = camera(scene, ci); d = scene[f'camera_{ci}_depth_m'].astype(float)
        truth = np.load(RES / f'truth_depth_full_frame{frame}_cam{ci}.npy')
        robot = np.load(RES / f'robot_exact_depth_frame{frame}_cam{ci}.npy')
        zo = np.full((512, 512), np.inf)
        for obj in BDDL_OBJECTS:
            zo = rasterize_depth(layout[obj]['verts_world'], layout[obj]['faces'], K, T, (512, 512), zbuf=zo)
        label = np.full((512, 512), 'none', dtype='<U6')
        pd, world, hit = plane_depth(K, T, (512, 512), TABLE_TOP_Z)
        (x0, x1), (y0, y1), _ = table_region()
        on_table = hit & (world[..., 0] > x0) & (world[..., 0] < x1) & (world[..., 1] > y0) & (world[..., 1] < y1)
        label[on_table] = 'table'
        label[np.isfinite(zo) & (zo <= np.where(on_table, pd, np.inf))] = 'object'
        label[np.isfinite(robot) & (robot <= np.where(np.isfinite(truth), truth, np.inf) + 1e-9)] = 'robot'
        per_kind = {}
        for kind in ('scene', 'unresolved', 'disputed', 'self'):
            if kind == 'scene':
                pts = scene['scene_points'].astype(float); idx = scene['point_source_indices']
            else:
                pts = scene[f'{kind}_points'].astype(float); idx = scene[f'{kind}_source_indices']
            has = idx >= 0
            view, rows, cols = source_pixels(scene, np.where(has, idx, 0), slices)
            sel = has & (view == ci)
            rec = {'n_points_from_this_view': int(sel.sum())}
            for cls in ('robot', 'object', 'table', 'none'):
                m = sel & (label[rows.clip(0, 511), cols.clip(0, 511)] == cls)
                if not m.any():
                    rec[cls] = {'n': 0}; continue
                r, c = rows[m], cols[m]
                e = d[r, c] - truth[r, c]
                ok = np.isfinite(e)
                entry = {'n': int(m.sum())}
                if ok.any():
                    entry.update({'da3_minus_truth_mm': {'median': float(np.median(e[ok]) * 1000), 'q25': float(np.quantile(e[ok], .25) * 1000), 'q75': float(np.quantile(e[ok], .75) * 1000)},
                                  'frac_abs_err_gt_26mm': float((np.abs(e[ok]) > .026).mean()), 'frac_nearer_than_minus_50mm': float((e[ok] < -.05).mean()),
                                  'frac_farther_than_plus_50mm': float((e[ok] > .05).mean())})
                    if cls == 'robot':
                        P = pts[m]
                        dist_eef = np.linalg.norm(P - eef, axis=1)
                        entry['points_within_0.15m_of_eef'] = int((dist_eef < .15).sum())
                        entry['points_within_0.25m_of_eef'] = int((dist_eef < .25).sum())
                        entry['z_range_m'] = [float(P[:, 2].min()), float(P[:, 2].max())]
                        entry['xy_range_m'] = [P[:, :2].min(0).tolist(), P[:, :2].max(0).tolist()]
                        # phantom = measured point displaced by more than 5 cm from the true robot surface along the ray
                        entry['n_phantom_abs_err_gt_50mm'] = int((np.abs(e[ok]) > .05).sum())
                rec[cls] = entry
            per_kind[kind] = rec
        res[cam_name] = per_kind
        print(frame, cam_name, json.dumps({k: {c: (v[c]['n'], round(v[c].get('da3_minus_truth_mm', {}).get('median', float('nan')), 1)) for c in ('robot', 'object', 'table', 'none')} for k, v in per_kind.items()}))
    out[frame] = res
jdump(out, RES / 'geometry_truth_phantoms.json')
print('done')
