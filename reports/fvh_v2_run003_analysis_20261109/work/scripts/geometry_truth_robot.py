"""Task 5: robot self-surfaces — FK hull silhouette vs DA3 depth, scene-point identities on robot pixels,
Codex's three residual numbers, SAM robot masks, and the frontmost-ray self filter."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from geometry_truth_common import *  # noqa

REVS = [1, 4, 10, 13, 14, 18]     # frames 0, 4, 46, 47, 49, 60
kin, vis_model, col_model = robot_model()
snaps = snapshots()
out = {'robot_model': {'representation': vis_model.metadata['representation'], 'geometry_counts': vis_model.metadata['geometry_counts'],
                       'skipped_visual_geometries': vis_model.metadata['skipped_visual_geometries']}, 'frames': {}, 'codex_checks': []}
CODEX = [  # (frame, rev, channel, world point, expected signed measured-minus-entry [m], expected shape)
    (4, 4, 'scene', [-0.17377348407073537, 0.041007302654036626, 0.8232649643956316], -0.28857175742019314, 'link2_visual_envelope'),
    (46, 10, 'scene', [-0.12997943545190402, 0.048724976118370227, 0.8330477157847502], -0.3314484525650333, 'link2_visual_envelope'),
    (46, 10, 'scene', [-0.49652971754032643, 0.07577621728241618, 0.6945519240458136], None, None),
    (49, 14, 'unresolved', [-0.10193863072141017, -0.08350751630319542, 0.8378807853363552], 0.10380777399625374, 'link6_visual_envelope'),
]
base_poses = {}
figs = []
for rev in REVS:
    scene = load_scene(rev); sn = snaps[rev - 1]; frame = sn['frame_id']
    ev = sn['evidence']
    state8 = np.array(ev['captured_state8']); joints = np.array(ev['captured_joints'])
    shapes, bound = robot_shapes(vis_model, kin, state8, joints)
    base_poses[frame] = bound.world_from_base
    K, T = camera(scene, 0)
    d = scene['camera_0_depth_m'].astype(float)
    rdepth, rrange, rowner, rsil = robot_depth_map(shapes, K, T, (512, 512))
    origin = camera_center(T)
    # ---- DA3 vs hull-entry depth on robot pixels
    robot_px = np.isfinite(rdepth) & np.isfinite(d)
    e = d[robot_px] - rdepth[robot_px]
    f = {'rev': rev, 'n_shapes': len(shapes), 'fk_silhouette_px': int(rsil.sum()), 'fk_silhouette_fraction_of_image': float(rsil.mean()),
         'hull_entry_px': int(np.isfinite(rdepth).sum()),
         'da3_minus_hull_entry_on_robot_px_m': {'n': int(robot_px.sum()), 'median': float(np.median(e)), 'q25': float(np.quantile(e, .25)),
                                                 'q75': float(np.quantile(e, .75)), 'p10': float(np.quantile(e, .1)), 'p90': float(np.quantile(e, .9)),
                                                 'frac_nearer_than_minus_20mm': float((e < -.02).mean()), 'frac_within_pm_26mm': float((np.abs(e) <= .026).mean()),
                                                 'frac_farther_than_plus_26mm': float((e > .026).mean())}}
    # by top-of-image band (rows 0..60) vs rest, and by owner shape
    rows_, cols_ = np.nonzero(robot_px)
    top = rows_ < 60
    f['da3_minus_hull_entry_rows_0_59_median_m'] = float(np.median(e[top])) if top.any() else None
    f['da3_minus_hull_entry_rows_60plus_median_m'] = float(np.median(e[~top])) if (~top).any() else None
    names = [s.name for s in shapes]
    by_shape = {}
    for si in np.unique(rowner[robot_px]):
        m = rowner[robot_px] == si
        if m.sum() >= 50:
            by_shape[names[si]] = {'n_px': int(m.sum()), 'median_m': float(np.median(e[m])), 'q25': float(np.quantile(e[m], .25)), 'q75': float(np.quantile(e[m], .75)),
                                   'hull_depth_median_m': float(np.median(rdepth[robot_px][m]))}
    f['da3_minus_hull_entry_by_frontmost_shape'] = by_shape
    # ---- SAM robot mask (if any)
    robot_cands = [c for c in sn['candidate_masks'] if c['target_id'] in ('robot', 'robot_arm') and c['view'] == 'external']
    if robot_cands:
        sm = np.zeros((512, 512), bool)
        for c in robot_cands:
            sm |= unpack_mask(scene, c['mask_bits_key'])
        inter = (sm & rsil).sum()
        f['sam_robot_mask'] = {'candidates': [(c['candidate_id'], c['pixels'], c['score']) for c in robot_cands], 'px': int(sm.sum()),
                               'iou_with_fk_silhouette': float(inter / max(1, (sm | rsil).sum())),
                               'fraction_of_fk_silhouette_covered': float(inter / max(1, rsil.sum())),
                               'fraction_of_sam_outside_fk_silhouette': float((sm & ~rsil).sum() / max(1, sm.sum()))}
        both = sm & robot_px
        e2 = d[both] - rdepth[both]
        f['da3_minus_hull_entry_on_sam_and_fk_px_m'] = {'n': int(both.sum()), 'median': float(np.median(e2)), 'q25': float(np.quantile(e2, .25)), 'q75': float(np.quantile(e2, .75))}
    else:
        sm = None
    # ---- scene points by identity whose source pixel lies inside the FK silhouette
    slices = ev['scene_point_view_slices']
    identity = {}
    all_pts_for_fig = []
    for kind in ('scene', 'unresolved', 'disputed', 'self'):
        if kind == 'scene':
            pts = scene['scene_points'].astype(float); idx = scene['point_source_indices']; stored_res = None
        else:
            pts = scene[f'{kind}_points'].astype(float); idx = scene[f'{kind}_source_indices']; stored_res = scene[f'{kind}_ray_residual_m']
        has_src = idx >= 0
        view, rows, cols = source_pixels(scene, np.where(has_src, idx, 0), slices)
        ext = has_src & (view == 0)
        in_sil = ext & rsil[rows.clip(0, 511), cols.clip(0, 511)]
        # replicate the harness residual: range(point) - first hull entry along the camera ray to the point
        entry = np.full(len(pts), np.inf)
        sel = np.flatnonzero(in_sil)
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
        rng = np.linalg.norm(pts - origin, axis=1)
        resid = rng - entry
        proj = np.isfinite(resid)
        near3 = np.zeros(len(pts), bool)
        for s in shapes:   # within 3 cm of the (dilated) hull of any shape
            near3[sel] |= s.contains(pts[sel], margin=0.03)
        rec = {'n_total': int(len(pts)), 'n_external_source': int(ext.sum()), 'n_source_pixel_in_fk_silhouette': int(in_sil.sum()),
               'n_ray_hits_hull': int(proj.sum()), 'n_within_3cm_of_hull': int((near3 & in_sil).sum()), 'n_farther_than_3cm': int((~near3 & in_sil).sum()),
               'residual_measured_minus_entry_m': None}
        if proj.any():
            r = resid[proj]
            rec['residual_measured_minus_entry_m'] = {'median': float(np.median(r)), 'q25': float(np.quantile(r, .25)), 'q75': float(np.quantile(r, .75)),
                                                       'p10': float(np.quantile(r, .1)), 'p90': float(np.quantile(r, .9)),
                                                       'frac_foreground_lt_minus_20mm': float((r < -.02).mean()), 'frac_within_pm_6mm': float((np.abs(r) <= .006).mean()),
                                                       'frac_within_pm_26mm': float((np.abs(r) <= .026).mean()), 'frac_behind_gt_26mm': float((r > .026).mean())}
            if stored_res is not None:
                st = stored_res[proj]
                ok = np.isfinite(st)
                rec['replication_check_vs_stored_residual'] = {'n_compared': int(ok.sum()), 'max_abs_diff_m': float(np.max(np.abs(st[ok] - r[ok]))) if ok.any() else None,
                                                               'n_stored_finite_total': int(np.isfinite(stored_res).sum()),
                                                               'n_stored_finite_but_not_replicated': int((np.isfinite(stored_res) & ~proj).sum())}
        identity[kind] = rec
        all_pts_for_fig.append((kind, rows[in_sil], cols[in_sil], resid[in_sil]))
    f['points_on_robot_pixels_by_identity'] = identity
    f['self_filter_logged'] = ev['self_filter']
    f['identity_counts_logged'] = ev['identity_counts']
    # 'ray_intersections' replication: harness counts sampled (pre-identity) points with finite entry; the saved arrays are the
    # post-classification split, so the sum over scene+unresolved+disputed+self of n_ray_hits_hull should match ray_intersections
    f['ray_intersections_replicated_sum'] = int(sum(identity[k]['n_ray_hits_hull'] for k in identity))
    out['frames'][frame] = f
    figs.append((frame, scene['camera_0_rgb'], rsil, sm, rdepth, d, all_pts_for_fig))
    print(frame, json.dumps({k: f[k] for k in ('fk_silhouette_px', 'da3_minus_hull_entry_on_robot_px_m', 'ray_intersections_replicated_sum')}),
          'logged ray_intersections', ev['self_filter']['ray_intersections'])
    # ---- Codex specific points
    for (cf, crev, chan, pw, expected, exp_shape) in CODEX:
        if crev != rev:
            continue
        pw = np.array(pw)
        uv, z = project(pw[None], K, T)
        entries = []
        for s in shapes:
            if s.contains(origin[None], 1e-7)[0]:
                continue
            mask = hull_polygon_mask(s, K, T, (512, 512))
            r_, c_, inside = (lambda u: (int(np.floor(u[1] + .5)), int(np.floor(u[0] + .5)), 0 <= u[0] <= 511 and 0 <= u[1] <= 511))(uv[0])
            contains_px = bool(mask is not None and inside and mask[r_, c_])
            dist = float(s.ray_entry_distances(origin, pw[None])[0])
            if np.isfinite(dist):
                entries.append((s.name, dist, contains_px))
        entries.sort(key=lambda t: t[1])
        rng = float(np.linalg.norm(pw - origin))
        first = entries[0] if entries else None
        # saved point nearest to the quoted world point
        arr = scene['scene_points'] if chan == 'scene' else scene['unresolved_points']
        j = int(np.argmin(np.linalg.norm(arr - pw, axis=1)))
        chk = {'frame': cf, 'channel': chan, 'world': pw.tolist(), 'uv': uv[0].tolist(), 'camera_z_m': float(z[0]), 'range_m': rng,
               'saved_point_distance_m': float(np.linalg.norm(arr[j] - pw)),
               'first_hull_entry': None if first is None else {'shape': first[0], 'entry_range_m': first[1], 'polygon_contains_pixel': first[2]},
               'signed_measured_minus_entry_m': None if first is None else rng - first[1], 'codex_expected_m': expected, 'codex_expected_shape': exp_shape,
               'all_hull_entries': entries[:4],
               'stored_da3_depth_m': float(d[int(np.floor(uv[0, 1] + .5)), int(np.floor(uv[0, 0] + .5))]),
               'rgb': scene['camera_0_rgb'][int(np.floor(uv[0, 1] + .5)), int(np.floor(uv[0, 0] + .5))].tolist()}
        if chan == 'unresolved':
            chk['stored_ray_residual_m'] = float(scene['unresolved_ray_residual_m'][j]); chk['stored_reason'] = str(scene['unresolved_reason'][j])
        out['codex_checks'].append(chk)
        print('codex check', json.dumps({k: chk[k] for k in ('frame', 'uv', 'first_hull_entry', 'signed_measured_minus_entry_m', 'codex_expected_m')}))

# base pose consistency across frames (the base does not move: bind() must return the same world_from_base)
ref = base_poses[0]
out['base_pose_consistency'] = {str(fr): {'translation_diff_mm': float(np.linalg.norm(P[:3, 3] - ref[:3, 3]) * 1000),
                                          'rotation_diff_deg': float(np.degrees(np.arccos(np.clip((np.trace(P[:3, :3] @ ref[:3, :3].T) - 1) / 2, -1, 1))))}
                                for fr, P in base_poses.items()}
out['base_pose_frame0'] = {'translation': ref[:3, 3].tolist(), 'z_axis_world': ref[:3, 2].tolist(),
                           'tilt_from_vertical_deg': float(np.degrees(np.arccos(np.clip(ref[2, 2], -1, 1))))}
jdump(out, RES / 'geometry_truth_robot.json')

# ---- figures
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
for ax, (frame, rgb, rsil, sm, rdepth, d, pts) in zip(axes.ravel(), figs):
    ax.imshow(rgb)
    ax.contour(rsil.astype(float), levels=[.5], colors=['lime'], linewidths=1.2)
    if sm is not None:
        ax.contour(sm.astype(float), levels=[.5], colors=['yellow'], linewidths=1.0)
    for kind, rows, cols, resid in pts:
        if len(rows):
            sc = ax.scatter(cols, rows, c=np.clip(resid, -.35, .35), cmap='RdBu_r', vmin=-.35, vmax=.35, s=3, marker={'scene': 'o', 'unresolved': 's', 'disputed': '^', 'self': 'D'}[kind], label=f'{kind} ({len(rows)})')
    ax.set_xlim(0, 511); ax.set_ylim(250, 0); ax.set_title(f'frame {frame}: FK hull silhouette (lime), SAM robot (yellow)\npoints on robot pixels coloured by measured-minus-hull-entry [m]', fontsize=9)
    ax.legend(fontsize=7, loc='lower right', markerscale=3)
fig.colorbar(sc, ax=axes.ravel().tolist(), shrink=.5, label='range(point) - first hull entry [m] (blue = nearer than the robot surface)')
fig.savefig(FIG / 'geometry_truth_fig5a_robot_silhouette_points.png', dpi=100); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
frame, rgb, rsil, sm, rdepth, d, pts = figs[1]   # frame 4
im0 = axes[0].imshow(np.where(rsil, rdepth, np.nan), vmin=.5, vmax=1.4); axes[0].set_title('frame 4: FK hull-entry depth [m]'); fig.colorbar(im0, ax=axes[0], shrink=.8)
im1 = axes[1].imshow(np.where(rsil, d, np.nan), vmin=.5, vmax=1.4); axes[1].set_title('frame 4: DA3 depth on FK silhouette [m]'); fig.colorbar(im1, ax=axes[1], shrink=.8)
im2 = axes[2].imshow(np.where(rsil, d - rdepth, np.nan), cmap='RdBu_r', vmin=-.4, vmax=.4); axes[2].set_title('DA3 - hull entry [m]'); fig.colorbar(im2, ax=axes[2], shrink=.8)
for ax in axes:
    ax.set_ylim(260, 0)
fig.tight_layout(); fig.savefig(FIG / 'geometry_truth_fig5b_robot_depth_frame4.png', dpi=100); plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 5))
for frame, rgb, rsil, sm, rdepth, d, pts in figs:
    m = np.isfinite(rdepth) & np.isfinite(d)
    ax.hist((d - rdepth)[m], bins=np.linspace(-.5, .5, 101), histtype='step', label=f'frame {frame}')
ax.axvline(0, color='k', lw=.8); ax.set_xlabel('DA3 depth - FK hull entry depth [m] on robot pixels'); ax.set_ylabel('pixels'); ax.legend()
ax.set_title('External camera: DA3 depth error on robot pixels (hull entry is an outer bound, so true error is >= shown on concave parts)')
fig.tight_layout(); fig.savefig(FIG / 'geometry_truth_fig5c_robot_depth_error_hist.png', dpi=110); plt.close(fig)
print('done')
