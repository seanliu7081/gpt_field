"""Task 3: per-target point clouds (object_k_points) vs ground-truth object geometry."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from geometry_truth_common import *  # noqa

TARGET_TO_TRUTH = {'white_mug': 'porcelain_mug_1', 'white_handle': 'porcelain_mug_1:handle', 'left_plate': 'plate_1',
                   'yellow_white_mug': 'white_yellow_mug_1', 'right_plate': 'plate_2', 'can': 'tomato_sauce_obstacle_1',
                   'red_mug': 'red_coffee_mug_1'}
REVS = [2, 4, 13, 18]        # frame 0 (first with objects), 4, 47, 60
layout = truth_layout()
snaps = snapshots()


def handle_vertices(L):
    """Porcelain mug handle = mesh vertices outside the body cylinder (body axis at x=+0.0157 in body frame)."""
    vb = L['verts_body']
    axis_xy = np.array([0.0157, 0.0])
    radial = np.linalg.norm(vb[:, :2] - axis_xy, axis=1)
    sel = (radial > 0.047) & (vb[:, 2] > 0.02)
    return (vb[sel] @ L['R'].T + L['pos']), sel


def truth_points(key):
    if key.endswith(':handle'):
        L = layout[key.split(':')[0]]
        pts, sel = handle_vertices(L)
        return pts, L['faces'], L
    L = layout[key]
    return L['verts_world'], L['faces'], L


def visible_surface_points(L, cams):
    """Truth visible-surface points of a mesh as seen from the given cameras (z-buffer unprojection)."""
    pts = []
    for K, T in cams:
        zb = rasterize_depth(L['verts_world'], L['faces'], K, T, (512, 512))
        rows, cols = np.nonzero(np.isfinite(zb))
        if len(rows):
            pts.append(unproject(np.column_stack((cols, rows)), zb[rows, cols], K, T))
    return np.concatenate(pts) if pts else np.zeros((0, 3))


out = {'target_to_truth': TARGET_TO_TRUTH, 'table_top_z': TABLE_TOP_Z, 'frames': {}}
fig_rows = []
for rev in REVS:
    scene = load_scene(rev); sn = snaps[rev - 1]; frame = sn['frame_id']
    cams = [camera(scene, 0), camera(scene, 1)]
    res = {}
    for k, obj in enumerate(sn['objects']):
        key = f'object_{k}_points'
        if key not in scene.files:
            continue
        P = scene[key]
        tid = obj['id']
        truth_key = TARGET_TO_TRUTH.get(tid)
        entry = {'target_id': tid, 'status': obj['status'], 'n_points': int(len(P)), 'truth': truth_key,
                 'position_error_m_claimed': obj['evidence'].get('position_error_m'),
                 'representation_radius_m': obj['evidence'].get('representation_radius_m'),
                 'accepted_points_by_view': obj['evidence'].get('accepted_points_by_view')}
        if len(P) == 0 or truth_key is None:
            res[tid] = entry; continue
        tv, faces, L = truth_points(truth_key)
        tree = cKDTree(tv if not truth_key.endswith(':handle') else L['verts_world'])   # distance to the whole mug surface for the handle too
        dist, _ = tree.query(P)
        tree_h = cKDTree(tv)
        dist_part, _ = tree_h.query(P)
        vis = visible_surface_points(L, cams)
        if truth_key.endswith(':handle'):
            hv, sel = handle_vertices(L)
            # visible surface restricted to handle: keep visible points within 4 mm of a handle vertex
            if len(vis):
                dh, _ = cKDTree(hv).query(vis); vis = vis[dh < 0.004]
        c = P.mean(0); cv = vis.mean(0) if len(vis) else np.full(3, np.nan)
        bb_lo, bb_hi = P.min(0), P.max(0); tb_lo, tb_hi = tv.min(0), tv.max(0)
        entry.update({
            'centroid_points': c.tolist(), 'centroid_truth_visible_surface': cv.tolist(), 'centroid_truth_full_mesh': tv.mean(0).tolist(),
            'centroid_err_vs_visible_xy_mm': float(np.linalg.norm((c - cv)[:2]) * 1000), 'centroid_err_vs_visible_z_mm': float((c - cv)[2] * 1000),
            'centroid_err_vs_visible_vec_mm': ((c - cv) * 1000).tolist(),
            'centroid_err_vs_full_xy_mm': float(np.linalg.norm((c - tv.mean(0))[:2]) * 1000), 'centroid_err_vs_full_z_mm': float((c - tv.mean(0))[2] * 1000),
            'bbox_points_min': bb_lo.tolist(), 'bbox_points_max': bb_hi.tolist(), 'bbox_truth_min': tb_lo.tolist(), 'bbox_truth_max': tb_hi.tolist(),
            'extent_points_m': (bb_hi - bb_lo).tolist(), 'extent_truth_m': (tb_hi - tb_lo).tolist(),
            'extent_err_mm': ((bb_hi - bb_lo) - (tb_hi - tb_lo)).tolist() if True else None,
            'top_z_err_mm': float((bb_hi[2] - tb_hi[2]) * 1000), 'bottom_z_minus_table_mm': float((bb_lo[2] - TABLE_TOP_Z) * 1000),
            'points_below_table_fraction': float((P[:, 2] < TABLE_TOP_Z - 0.005).mean()),
            'points_z_p05_minus_table_mm': float((np.quantile(P[:, 2], .05) - TABLE_TOP_Z) * 1000),
            'dist_to_true_surface_mm': {'median': float(np.median(dist) * 1000), 'p90': float(np.quantile(dist, .9) * 1000),
                                        'max': float(dist.max() * 1000), 'frac_within_10mm': float((dist < .01).mean()),
                                        'frac_within_20mm': float((dist < .02).mean()), 'frac_within_30mm': float((dist < .03).mean())},
            'dist_to_true_part_surface_mm': {'median': float(np.median(dist_part) * 1000), 'p90': float(np.quantile(dist_part, .9) * 1000)},
            'n_truth_visible_surface_points': int(len(vis)),
        })
        if len(vis):
            # coverage: fraction of visible truth surface that has a point within 10 mm (completeness)
            dcov, _ = cKDTree(P).query(vis)
            entry['truth_visible_surface_covered_within_10mm_fraction'] = float((dcov < .01).mean())
            entry['truth_visible_surface_covered_within_20mm_fraction'] = float((dcov < .02).mean())
        res[tid] = entry
        print(frame, tid, 'n', len(P), 'centroid err vs visible (mm)', np.round((c - cv) * 1000, 1), 'dist median/p90 mm',
              round(float(np.median(dist) * 1000), 1), round(float(np.quantile(dist, .9) * 1000), 1), 'bottom-table mm', round(float((bb_lo[2] - TABLE_TOP_Z) * 1000), 1))
    out['frames'][frame] = {'rev': rev, 'objects': res}
    fig_rows.append((frame, scene, sn))

jdump(out, RES / 'geometry_truth_objects.json')

# figure: top view (x,y) and side view (y,z) of harness object points vs truth meshes, frame 0 and 60
fig, axes = plt.subplots(2, 2, figsize=(15, 11))
colors = {'white_mug': 'tab:blue', 'white_handle': 'tab:cyan', 'left_plate': 'tab:green', 'yellow_white_mug': 'tab:olive',
          'right_plate': 'tab:orange', 'can': 'tab:red', 'red_mug': 'tab:purple'}
for row, (frame, scene, sn) in enumerate((fig_rows[0], fig_rows[-1])):
    for col, (ia, ib, lab) in enumerate(((0, 1, 'top view x-y'), (1, 2, 'side view y-z'))):
        ax = axes[row, col]
        for obj in BDDL_OBJECTS:
            tv = layout[obj]['verts_world'][::7]
            ax.plot(tv[:, ia], tv[:, ib], '.', color='0.75', ms=1)
        for k, o in enumerate(sn['objects']):
            key = f'object_{k}_points'
            if key in scene.files and len(scene[key]):
                P = scene[key]
                ax.plot(P[:, ia], P[:, ib], '.', color=colors.get(o['id'], 'k'), ms=2, label=f"{o['id']} ({len(P)})")
        if ib == 2:
            ax.axhline(TABLE_TOP_Z, color='k', lw=.8, ls='--')
        ax.set_aspect('equal'); ax.set_title(f'frame {frame}: {lab} (grey = truth meshes)'); ax.legend(fontsize=7, markerscale=4)
        ax.set_xlabel('xyz'[ia] + ' [m]'); ax.set_ylabel('xyz'[ib] + ' [m]')
fig.tight_layout(); fig.savefig(FIG / 'geometry_truth_fig3_object_points_vs_truth.png', dpi=110); plt.close(fig)
print('done')
