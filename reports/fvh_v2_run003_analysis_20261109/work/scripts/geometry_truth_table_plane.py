"""Task 2: DA3 metric depth accuracy on the table plane (z = table top) per camera and frame."""
import json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from geometry_truth_common import *  # noqa

REVS = [1, 4, 10, 13, 18]          # frames 0, 4, 46, 47, 60
layout = truth_layout()
kin, vis_model, col_model = robot_model()
snaps = snapshots()
(x0, x1), (y0, y1), ztop = table_region()
INSET = 0.03
out = {'table_top_z_used': TABLE_TOP_Z, 'table_region_world': {'x': [x0, x1], 'y': [y0, y1]}, 'inset_m': INSET, 'frames': {}}
err_maps = {}

for rev in REVS:
    scene = load_scene(rev); sn = snaps[rev - 1]
    frame = sn['frame_id']
    state8 = np.array(sn['evidence']['captured_state8']); joints = np.array(sn['evidence']['captured_joints'])
    shapes, bound = robot_shapes(vis_model, kin, state8, joints)
    out['frames'][frame] = {'rev': rev, 'captured_at_s': sn['captured_at_s']}
    for ci, cam_name in ((0, 'external'), (1, 'wrist')):
        K, T = camera(scene, ci)
        d = scene[f'camera_{ci}_depth_m'].astype(float)
        pd, world, hit = plane_depth(K, T, (512, 512), TABLE_TOP_Z)
        on_table = hit & (world[..., 0] > x0 + INSET) & (world[..., 0] < x1 - INSET) & (world[..., 1] > y0 + INSET) & (world[..., 1] < y1 - INSET)
        # exclude object footprints (rasterised meshes, dilated) and the robot hull silhouette (dilated)
        zb = np.full((512, 512), np.inf)
        for obj in BDDL_OBJECTS:
            L = layout[obj]
            zb = rasterize_depth(L['verts_world'], L['faces'], K, T, (512, 512), zbuf=zb)
        obj_mask = ndimage.binary_dilation(np.isfinite(zb), iterations=5)
        rdepth, rrange, rowner, rsil = robot_depth_map(shapes, K, T, (512, 512))
        rob_mask = ndimage.binary_dilation(rsil, iterations=8)
        # also exclude anything whose analytic plane depth is farther than a nearer object/robot surface (occlusion)
        occl = np.isfinite(zb) & (zb < pd) | (np.isfinite(rdepth) & (rdepth < pd))
        sel = on_table & ~obj_mask & ~rob_mask & ~occl & np.isfinite(d)
        rgb = scene[f'camera_{ci}_rgb'].astype(int)
        dark = rgb.max(axis=2) < 140           # colour robustness check: dark wood only
        res = {}
        for label, m in (('geometric', sel), ('geometric_and_dark', sel & dark)):
            if m.sum() < 50:
                res[label] = {'n': int(m.sum())}
                continue
            dp, dt = d[m], pd[m]
            e = dp - dt
            A = np.column_stack((dt, np.ones_like(dt)))
            a, b = np.linalg.lstsq(A, dp, rcond=None)[0]
            # robust refit on 3-MAD inliers
            r = dp - (a * dt + b); mad = np.median(np.abs(r - np.median(r))) + 1e-9
            inl = np.abs(r - np.median(r)) < 3 * 1.4826 * mad
            a2, b2 = np.linalg.lstsq(A[inl], dp[inl], rcond=None)[0]
            # plane fit to DA3 points in world
            rows, cols = np.nonzero(m)
            P = unproject(np.column_stack((cols, rows)), dp, K, T)
            c = P.mean(0); _, _, vt = np.linalg.svd(P - c, full_matrices=False)
            n = vt[-1] * (1 if vt[-1, 2] > 0 else -1)
            tilt = float(np.degrees(np.arccos(np.clip(n[2], -1, 1))))
            res[label] = {'n': int(m.sum()), 'true_depth_range_m': [float(dt.min()), float(dt.max())],
                          'bias_mean_m': float(e.mean()), 'bias_median_m': float(np.median(e)),
                          'rms_m': float(np.sqrt(np.mean(e ** 2))), 'mad_m': float(np.median(np.abs(e - np.median(e)))),
                          'p10_m': float(np.quantile(e, .1)), 'p90_m': float(np.quantile(e, .9)),
                          'abs_err_p50_m': float(np.median(np.abs(e))), 'abs_err_p90_m': float(np.quantile(np.abs(e), .9)),
                          'fit_pred_eq_a_true_plus_b': {'a': float(a), 'b': float(b)},
                          'robust_fit': {'a': float(a2), 'b': float(b2), 'inlier_fraction': float(inl.mean())},
                          'ratio_pred_over_true_median': float(np.median(dp / dt)),
                          'da3_plane_fit_world': {'normal': n.tolist(), 'tilt_from_vertical_deg': tilt,
                                                  'mean_height_z': float(c[2]), 'height_minus_table_m': float(c[2] - TABLE_TOP_Z),
                                                  'z_std_about_plane_m': float(np.std((P - c) @ n))}}
        out['frames'][frame][cam_name] = res
        err_maps[(frame, cam_name)] = (np.where(sel, d - pd, np.nan), scene[f'camera_{ci}_rgb'])
        print(frame, cam_name, json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ('n', 'bias_median_m', 'rms_m', 'fit_pred_eq_a_true_plus_b', 'ratio_pred_over_true_median')} for k, v in res.items()}))

jdump(out, RES / 'geometry_truth_table_plane.json')

# figure: spatial error maps
frames = sorted({f for f, _ in err_maps})
fig, axes = plt.subplots(2, len(frames), figsize=(4.2 * len(frames), 8.4))
for j, f in enumerate(frames):
    for i, cam_name in enumerate(('external', 'wrist')):
        e, rgb = err_maps[(f, cam_name)]
        ax = axes[i, j]
        ax.imshow(rgb, alpha=.55)
        im = ax.imshow(e, cmap='RdBu_r', vmin=-.08, vmax=.08)
        r = out['frames'][f][cam_name].get('geometric', {})
        ax.set_title(f'frame {f} {cam_name}\nmedian {1000*r.get("bias_median_m", np.nan):+.0f} mm, rms {1000*r.get("rms_m", np.nan):.0f} mm, a={r.get("fit_pred_eq_a_true_plus_b", {}).get("a", np.nan):.3f}', fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
fig.colorbar(im, ax=axes.ravel().tolist(), shrink=.6, label='DA3 depth - analytic table depth [m]')
fig.suptitle('Table-plane depth error (DA3 minus analytic z=%.4f plane), table pixels only' % TABLE_TOP_Z)
fig.savefig(FIG / 'geometry_truth_fig2_table_plane_error_maps.png', dpi=100); plt.close(fig)

# figure: scatter pred vs true for frame 0 both cameras
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, cam_name, ci in ((axes[0], 'external', 0), (axes[1], 'wrist', 1)):
    scene = load_scene(1); K, T = camera(scene, ci)
    pd, world, hit = plane_depth(K, T, (512, 512), TABLE_TOP_Z)
    e, _ = err_maps[(0, cam_name)]
    m = np.isfinite(e)
    dt = pd[m]; dp = dt + e[m]
    idx = np.random.default_rng(0).choice(len(dt), min(6000, len(dt)), replace=False)
    ax.plot(dt[idx], dp[idx], '.', ms=2, alpha=.4)
    lo, hi = dt.min(), dt.max(); ax.plot([lo, hi], [lo, hi], 'k--', lw=1, label='identity')
    fit = out['frames'][0][cam_name]['geometric']['fit_pred_eq_a_true_plus_b']
    ax.plot([lo, hi], [fit['a'] * lo + fit['b'], fit['a'] * hi + fit['b']], 'r-', lw=1, label=f"fit a={fit['a']:.3f} b={fit['b']*1000:+.0f} mm")
    ax.set_xlabel('analytic table depth [m]'); ax.set_ylabel('DA3 depth [m]'); ax.set_title(f'frame 0 {cam_name}'); ax.legend()
fig.tight_layout(); fig.savefig(FIG / 'geometry_truth_fig2b_table_plane_scatter_frame0.png', dpi=110); plt.close(fig)
print('done')
