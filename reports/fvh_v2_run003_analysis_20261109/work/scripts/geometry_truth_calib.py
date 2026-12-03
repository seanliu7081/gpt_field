"""Task 6b: would a harness-side calibration of DA3 against known geometry (the table plane) make the metres usable?
For each camera/frame: fit DA3 = a*truth + b on true table pixels (the harness could do this from the known table
height), apply the inverse to the whole depth map, and re-measure the object / robot / table errors and the 3-D lift
error of object pixels.  Uses the exact truth depth maps saved by geometry_truth_robot_mesh.py (table + objects +
robot visual meshes)."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from geometry_truth_common import *  # noqa

REVS = {1: 0, 4: 4, 10: 46, 18: 60}
layout = truth_layout()
out = {}


def stats(e):
    return {'n': int(len(e)), 'median_mm': float(np.median(e) * 1000), 'q25_mm': float(np.quantile(e, .25) * 1000), 'q75_mm': float(np.quantile(e, .75) * 1000),
            'abs_p50_mm': float(np.median(np.abs(e)) * 1000), 'abs_p90_mm': float(np.quantile(np.abs(e), .9) * 1000), 'rms_mm': float(np.sqrt(np.mean(e ** 2)) * 1000),
            'frac_abs_le_20mm': float((np.abs(e) <= .02).mean()), 'frac_abs_le_26mm': float((np.abs(e) <= .026).mean())}


for rev, frame in REVS.items():
    scene = load_scene(rev)
    out[frame] = {}
    for ci, cam_name in ((0, 'external'), (1, 'wrist')):
        K, T = camera(scene, ci); d = scene[f'camera_{ci}_depth_m'].astype(float)
        truth = np.load(RES / f'truth_depth_full_frame{frame}_cam{ci}.npy')
        robot = np.load(RES / f'robot_exact_depth_frame{frame}_cam{ci}.npy')
        zo = np.full((512, 512), np.inf)
        for obj in BDDL_OBJECTS:
            zo = rasterize_depth(layout[obj]['verts_world'], layout[obj]['faces'], K, T, (512, 512), zbuf=zo)
        pd, world, hit = plane_depth(K, T, (512, 512), TABLE_TOP_Z)
        (x0, x1), (y0, y1), _ = table_region()
        on_table = hit & (world[..., 0] > x0) & (world[..., 0] < x1) & (world[..., 1] > y0) & (world[..., 1] < y1)
        label = np.full((512, 512), 'none', dtype='<U6')
        label[on_table] = 'table'
        label[np.isfinite(zo) & (zo <= np.where(on_table, pd, np.inf))] = 'object'
        label[np.isfinite(robot) & (robot <= np.where(np.isfinite(truth), truth, np.inf) + 1e-9)] = 'robot'
        valid = np.isfinite(d) & np.isfinite(truth)
        table = valid & (label == 'table')
        # fit on table pixels (what a harness could do knowing the table height and its own extrinsics)
        A = np.column_stack((truth[table], np.ones(table.sum())))
        a, b = np.linalg.lstsq(A, d[table], rcond=None)[0]
        corrected_affine = (d - b) / a
        ratio = np.median(d[table] / truth[table])
        corrected_scale = d / ratio
        res = {'table_fit': {'a': float(a), 'b_m': float(b), 'ratio_median': float(ratio), 'n_table_px': int(table.sum())}}
        for name, dep in (('raw', d), ('affine_table_calibrated', corrected_affine), ('scale_table_calibrated', corrected_scale)):
            r = {}
            for cls in ('table', 'object', 'robot'):
                m = valid & (label == cls)
                if m.sum() >= 20:
                    r[cls] = stats(dep[m] - truth[m])
            # 3-D lift error on object pixels
            m = valid & (label == 'object')
            rows, cols = np.nonzero(m)
            P1 = unproject(np.column_stack((cols, rows)), dep[rows, cols], K, T); P0 = unproject(np.column_stack((cols, rows)), truth[rows, cols], K, T)
            e3 = np.linalg.norm(P1 - P0, axis=1)
            r['object_lift_3d_error_mm'] = {'p50': float(np.median(e3) * 1000), 'p90': float(np.quantile(e3, .9) * 1000), 'frac_le_10mm': float((e3 <= .01).mean()),
                                            'frac_le_20mm': float((e3 <= .02).mean()), 'frac_le_30mm': float((e3 <= .03).mean())}
            res[name] = r
        out[frame][cam_name] = res
        print(frame, cam_name, 'fit a=%.3f b=%+.0f mm' % (a, b * 1000),
              '| object median raw %+.0f -> affine %+.0f mm; |e|p90 raw %.0f -> %.0f; lift p50 raw %.0f -> %.0f mm, frac<=20 raw %.2f -> %.2f' % (
                  res['raw']['object']['median_mm'], res['affine_table_calibrated']['object']['median_mm'], res['raw']['object']['abs_p90_mm'],
                  res['affine_table_calibrated']['object']['abs_p90_mm'], res['raw']['object_lift_3d_error_mm']['p50'], res['affine_table_calibrated']['object_lift_3d_error_mm']['p50'],
                  res['raw']['object_lift_3d_error_mm']['frac_le_20mm'], res['affine_table_calibrated']['object_lift_3d_error_mm']['frac_le_20mm']),
              '| robot median raw %+.0f -> affine %+.0f' % (res['raw']['robot']['median_mm'], res['affine_table_calibrated']['robot']['median_mm']))
jdump(out, RES / 'geometry_truth_calib.json')

# figure: per-class error before/after affine table calibration, external and wrist, frame 0
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, cam_name in zip(axes, ('external', 'wrist')):
    labels, raw, cal = [], [], []
    for fr in (0, 4, 46, 60):
        for cls in ('table', 'object', 'robot'):
            labels.append(f'f{fr}\n{cls}')
            raw.append(out[fr][cam_name]['raw'][cls]['abs_p90_mm']); cal.append(out[fr][cam_name]['affine_table_calibrated'][cls]['abs_p90_mm'])
    x = np.arange(len(labels))
    ax.bar(x - .2, raw, .4, label='raw DA3'); ax.bar(x + .2, cal, .4, label='after affine table calibration')
    ax.axhline(20, color='r', lw=.8, ls='--', label='20 mm (position_error_m)')
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7); ax.set_ylabel('|DA3 - truth| p90 [mm]'); ax.set_title(f'{cam_name}: |depth error| p90 by class, before/after table calibration')
    ax.set_yscale('log'); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / 'geometry_truth_fig8_table_calibration_effect.png', dpi=110); plt.close(fig)
print('done')
