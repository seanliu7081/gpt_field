"""Task 4: the white-handle grounding at external pixel [174,263] (frame 0) against the true mug geometry."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from geometry_truth_common import *  # noqa

PIXEL = np.array([174., 263.])                 # model pixel (u=col, v=row) on the external image, frame 0
CODEX_POINT = np.array([-0.07806204476532524, -0.10718084161470617, 0.5218578666084636])
CODEX_WRIST_UV = np.array([377.32323374533564, 338.9075390365016])
layout = truth_layout()
L = layout['porcelain_mug_1']
scene = load_scene(2); sn = snapshot_for_rev(2)
K0, T0 = camera(scene, 0); K1, T1 = camera(scene, 1)
d0 = scene['camera_0_depth_m'].astype(float); d1 = scene['camera_1_depth_m'].astype(float)
out = {'pixel': PIXEL.tolist(), 'frame_id': 0, 'snapshot': 'scene_000002_frame_000000.npz'}

# --- mug geometry: axis and handle extent --------------------------------------------------------------
vb = L['verts_body']
axis_body_xy = np.array([0.0157, 0.0])          # body axis from the ring of collision boxes (porcelain_mug.xml)
radial = np.linalg.norm(vb[:, :2] - axis_body_xy, axis=1)
body_ring = (radial < 0.047)
handle_sel = (vb[:, 0] < -0.034) & (vb[:, 2] > 0.02)   # handle side only (body -x); rim flare on +x reaches radial 0.049
axis_world_xy = (np.r_[axis_body_xy, 0.] @ L['R'].T + L['pos'])[:2]
handle_world = vb[handle_sel] @ L['R'].T + L['pos']
out['mug_truth'] = {'origin': L['pos'].tolist(), 'axis_xy_world': axis_world_xy.tolist(),
                    'body_outer_radius_m_by_height': {},
                    'handle_radial_range_from_axis_m': [float(radial[handle_sel].min()), float(radial[handle_sel].max())],
                    'handle_z_range_world': [float(handle_world[:, 2].min()), float(handle_world[:, 2].max())],
                    'handle_xy_world_range': [handle_world[:, :2].min(0).tolist(), handle_world[:, :2].max(0).tolist()],
                    'handle_direction_from_axis_world': ((handle_world[:, :2].mean(0) - axis_world_xy) / np.linalg.norm(handle_world[:, :2].mean(0) - axis_world_xy)).tolist(),
                    'mug_z_range_world': [float(L['verts_world'][:, 2].min()), float(L['verts_world'][:, 2].max())]}
for z0 in (0.03, 0.05, 0.07, 0.09, 0.10):
    band = body_ring & (np.abs(vb[:, 2] - z0) < 0.004)
    out['mug_truth']['body_outer_radius_m_by_height'][f'{z0:.2f}'] = float(radial[band].max()) if band.any() else None

# --- external ray through the model pixel ---------------------------------------------------------------
c0 = camera_center(T0)
dir0 = (np.r_[PIXEL, 1.] @ np.linalg.inv(K0).T) @ T0[:3, :3]; cos0 = 1 / np.linalg.norm(dir0); dir0 *= cos0
t_mesh = ray_triangles(c0, dir0, L['verts_world'], L['faces'])
hit_world = c0 + dir0 * t_mesh if np.isfinite(t_mesh) else None
stored = float(d0[int(PIXEL[1]), int(PIXEL[0])])
# patch median exactly as grounding._lift (radius 2, inside the white_handle mask is unknown -> use white_mug SAM mask + all)
rr, cc = np.mgrid[261:266, 172:177]
patch = d0[rr, cc]
out['external'] = {
    'stored_da3_depth_at_pixel_m': stored, 'patch5x5_median_m': float(np.median(patch)), 'patch5x5_spread_p90_p10_m': float(np.quantile(patch, .9) - np.quantile(patch, .1)),
    'codex_source_depth_m': 0.812774658203125,
    'true_mesh_hit': None if hit_world is None else {'range_m': float(t_mesh), 'camera_z_m': float(t_mesh * cos0), 'world': hit_world.tolist(),
                                                       'radial_from_axis_m': float(np.linalg.norm(hit_world[:2] - axis_world_xy)),
                                                       'body_frame_x_m': float(((hit_world - L['pos']) @ L['R'])[0]),
                                                       'on_handle_part': bool(((hit_world - L['pos']) @ L['R'])[0] < -0.034)},
}
if hit_world is not None:
    out['external']['da3_minus_true_at_pixel_mm'] = float((stored - t_mesh * cos0) * 1000)
# what the ray hits if it misses the mug: the table
pd0, _, _ = plane_depth(K0, T0, (512, 512), TABLE_TOP_Z)
out['external']['table_depth_along_ray_m'] = float(pd0[int(PIXEL[1]), int(PIXEL[0])])

# lifted point (replicating grounding._lift with the stored depth)
lifted = unproject(PIXEL, stored, K0, T0)[0]
out['lifted_point'] = {'world': lifted.tolist(), 'codex_world': CODEX_POINT.tolist(), 'diff_mm': float(np.linalg.norm(lifted - CODEX_POINT) * 1000),
                       'radial_from_mug_axis_m': float(np.linalg.norm(lifted[:2] - axis_world_xy)),
                       'height_within_mug_z_range': bool(L['verts_world'][:, 2].min() <= lifted[2] <= L['verts_world'][:, 2].max()),
                       'dist_to_nearest_handle_vertex_mm': float(cKDTree(handle_world).query(lifted)[0] * 1000),
                       'dist_to_nearest_mug_vertex_mm': float(cKDTree(L['verts_world']).query(lifted)[0] * 1000),
                       'offset_from_true_hit_mm': None if hit_world is None else ((lifted - hit_world) * 1000).tolist()}

# --- wrist view ---------------------------------------------------------------------------------------------
c1 = camera_center(T1)
uv_l, z_l = project(lifted[None], K1, T1)
out['wrist'] = {'lifted_point_reprojected_uv': uv_l[0].tolist(), 'codex_uv': CODEX_WRIST_UV.tolist(), 'lifted_point_camera_z_m': float(z_l[0]),
                'codex_predicted_camera_z_m': 0.2631170146767441}
r_, c_ = int(np.floor(uv_l[0, 1] + .5)), int(np.floor(uv_l[0, 0] + .5))
stored_w = float(d1[r_, c_])
out['wrist']['stored_da3_depth_at_reprojected_pixel_m'] = stored_w
out['wrist']['codex_stored_wrist_da3_m'] = 0.30732426047325134
dir1 = (np.r_[uv_l[0], 1.] @ np.linalg.inv(K1).T) @ T1[:3, :3]; cos1 = 1 / np.linalg.norm(dir1); dir1 *= cos1
t1 = ray_triangles(c1, dir1, L['verts_world'], L['faces'])
pd1, _, _ = plane_depth(K1, T1, (512, 512), TABLE_TOP_Z)
out['wrist']['true_depth_along_reprojected_ray'] = {'mug_mesh_camera_z_m': float(t1 * cos1) if np.isfinite(t1) else None,
                                                    'table_camera_z_m': float(pd1[r_, c_])}
true_w = t1 * cos1 if np.isfinite(t1) else pd1[r_, c_]
out['wrist']['surface_hit_by_reprojected_ray'] = 'mug' if np.isfinite(t1) else 'table'
out['wrist']['da3_minus_true_at_reprojected_pixel_mm'] = float((stored_w - true_w) * 1000)
out['wrist']['predicted_minus_true_mm'] = float((z_l[0] - true_w) * 1000)
# the TRUE handle hit point seen from the wrist camera
if hit_world is not None:
    uv_h, z_h = project(hit_world[None], K1, T1)
    rh, ch = int(np.floor(uv_h[0, 1] + .5)), int(np.floor(uv_h[0, 0] + .5))
    out['wrist']['true_hit_reprojected_uv'] = uv_h[0].tolist()
    out['wrist']['true_hit_camera_z_m'] = float(z_h[0])
    out['wrist']['stored_da3_at_true_hit_pixel_m'] = float(d1[rh, ch])
    out['wrist']['da3_minus_true_at_true_hit_pixel_mm'] = float((d1[rh, ch] - z_h[0]) * 1000)

# --- per-view DA3 depth error over the whole visible mug (mesh z-buffer) and the handle part ----------------
def mug_depth_errors(K, T, d, name):
    zb = rasterize_depth(L['verts_world'], L['faces'], K, T, (512, 512))
    vis = np.isfinite(zb) & np.isfinite(d)
    # handle pixels: z-buffer pixels whose unprojected truth point lies in the handle part
    rows, cols = np.nonzero(vis)
    Pw = unproject(np.column_stack((cols, rows)), zb[rows, cols], K, T)
    rad = np.linalg.norm(Pw[:, :2] - axis_world_xy, axis=1)
    xb = ((Pw - L['pos']) @ L['R'])[:, 0]          # body-frame x of the truth surface point
    e = d[rows, cols] - zb[rows, cols]
    res = {}
    for label, m in (('all_mug_pixels', np.ones(len(e), bool)), ('handle_pixels', xb < -0.034), ('body_pixels', xb >= -0.034)):
        if m.sum() < 5:
            continue
        res[label] = {'n_px': int(m.sum()), 'median_mm': float(np.median(e[m]) * 1000), 'p10_mm': float(np.quantile(e[m], .1) * 1000),
                      'p90_mm': float(np.quantile(e[m], .9) * 1000), 'rms_mm': float(np.sqrt(np.mean(e[m] ** 2)) * 1000),
                      'true_depth_median_m': float(np.median(zb[rows, cols][m])), 'ratio_median': float(np.median(d[rows, cols][m] / zb[rows, cols][m]))}
    return res, zb
out['external_da3_vs_mug_mesh'], zb0 = mug_depth_errors(K0, T0, d0, 'external')
out['wrist_da3_vs_mug_mesh'], zb1 = mug_depth_errors(K1, T1, d1, 'wrist')
# the same for every object (external and wrist), to characterise per-view object depth error
per_obj = {}
for obj in BDDL_OBJECTS:
    Lo = layout[obj]
    r = {}
    for cam_name, K, T, d in (('external', K0, T0, d0), ('wrist', K1, T1, d1)):
        zb = rasterize_depth(Lo['verts_world'], Lo['faces'], K, T, (512, 512))
        # occlusion by other objects: keep pixels where this object is the nearest among all objects
        zall = np.full((512, 512), np.inf)
        for o2 in BDDL_OBJECTS:
            zall = rasterize_depth(layout[o2]['verts_world'], layout[o2]['faces'], K, T, (512, 512), zbuf=zall)
        vis = np.isfinite(zb) & (zb <= zall + 1e-6) & np.isfinite(d)
        if vis.sum() < 20:
            r[cam_name] = {'n_px': int(vis.sum())}; continue
        e = d[vis] - zb[vis]
        r[cam_name] = {'n_px': int(vis.sum()), 'median_mm': float(np.median(e) * 1000), 'p10_mm': float(np.quantile(e, .1) * 1000),
                       'p90_mm': float(np.quantile(e, .9) * 1000), 'true_depth_median_m': float(np.median(zb[vis])),
                       'ratio_median': float(np.median(d[vis] / zb[vis]))}
    per_obj[obj] = r
out['per_object_da3_minus_mesh_frame0'] = per_obj

# --- SAM handle candidates and the model's region boxes -------------------------------------------------
cands = {c['candidate_id']: c for c in sn['candidate_masks']}
wh_wrist = unpack_mask(scene, cands['f0:d4d814143bd2b099']['mask_bits_key'])
wm_ext = unpack_mask(scene, cands['f0:96f22f776c1c8b2d']['mask_bits_key'])
out['masks'] = {'white_mug_external_contains_pixel': bool(wm_ext[int(PIXEL[1]), int(PIXEL[0])]),
                'white_handle_wrist_contains_reprojected_lifted_pixel': bool(wh_wrist[r_, c_]),
                'white_handle_wrist_contains_true_hit_pixel': bool(wh_wrist[rh, ch]) if hit_world is not None else None,
                'model_external_handle_box': [158, 253, 190, 304], 'pixel_inside_model_handle_box': bool(158 <= PIXEL[0] <= 190 and 253 <= PIXEL[1] <= 304)}
# truth handle silhouette in the external image vs the model's box
zb_h = rasterize_depth(handle_world, np.array([[0, 1, 2]]), K0, T0, (512, 512))  # dummy to keep API; real handle mask below
rows, cols = np.nonzero(np.isfinite(zb0))
Pw = unproject(np.column_stack((cols, rows)), zb0[rows, cols], K0, T0)
xb_all = ((Pw - L['pos']) @ L['R'])[:, 0]
handle_px = np.zeros((512, 512), bool); handle_px[rows[xb_all < -0.034], cols[xb_all < -0.034]] = True
hr, hc = np.nonzero(handle_px)
out['masks']['true_handle_pixels_external_bbox_xyxy'] = [int(hc.min()), int(hr.min()), int(hc.max()), int(hr.max())]
out['masks']['pixel_on_true_handle_silhouette'] = bool(handle_px[int(PIXEL[1]), int(PIXEL[0])])
jdump(out, RES / 'geometry_truth_handle.json')
print(json.dumps(json.loads((RES / 'geometry_truth_handle.json').read_text()), indent=1))

# --- figure -------------------------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
ax = axes[0]
ax.imshow(scene['camera_0_rgb']); ax.contour(np.isfinite(zb0).astype(float), levels=[.5], colors=['cyan'], linewidths=1)
ax.contour(handle_px.astype(float), levels=[.5], colors=['magenta'], linewidths=1)
ax.plot(PIXEL[0], PIXEL[1], 'rx', ms=12, mew=2, label='model pixel [174,263]')
ax.add_patch(plt.Rectangle((158, 253), 32, 51, fill=False, color='yellow', lw=1, label='model handle box'))
ax.set_xlim(60, 230); ax.set_ylim(340, 200); ax.set_title('external: truth mug (cyan) / handle (magenta) outlines'); ax.legend(fontsize=8)
ax = axes[1]
e0 = d0 - zb0
im = ax.imshow(np.where(np.isfinite(zb0), e0, np.nan), cmap='RdBu_r', vmin=-.05, vmax=.05)
ax.plot(PIXEL[0], PIXEL[1], 'kx', ms=12, mew=2); ax.set_xlim(60, 230); ax.set_ylim(340, 200)
ax.set_title('external DA3 - mesh depth on mug pixels [m]'); fig.colorbar(im, ax=ax, shrink=.7)
ax = axes[2]
ax.imshow(scene['camera_1_rgb']); ax.contour(np.isfinite(zb1).astype(float), levels=[.5], colors=['cyan'], linewidths=1)
ax.contour(wh_wrist.astype(float), levels=[.5], colors=['yellow'], linewidths=1)
ax.plot(uv_l[0, 0], uv_l[0, 1], 'rx', ms=12, mew=2, label='lifted point reprojected')
if hit_world is not None:
    ax.plot(uv_h[0, 0], uv_h[0, 1], 'g+', ms=14, mew=2, label='true handle hit reprojected')
ax.set_xlim(280, 512); ax.set_ylim(440, 260); ax.set_title('wrist: truth mug outline (cyan), SAM handle (yellow)'); ax.legend(fontsize=8)
fig.suptitle('White-handle grounding, frame 0')
fig.tight_layout(); fig.savefig(FIG / 'geometry_truth_fig4_handle_grounding.png', dpi=110); plt.close(fig)
print('done')
