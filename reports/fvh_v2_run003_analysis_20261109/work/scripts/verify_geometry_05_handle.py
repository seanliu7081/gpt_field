"""verify_geometry_05_handle.py -- claim 2: the model's handle pixel [174,263] (external, frame 0).

Everything is recomputed with my own code:
  * the lifted point (grounding.py:99-101 formula) and its distance to the TRUE porcelain-mug mesh
  * the true first hit along the external ray
  * the reprojection into the wrist view and the harness's front/surface/occluded test (geometry.py:97-98,121-133)
  * what the wrist ray really hits, and the wrist DA3 error at the true handle pixel
  * a 2x2 counterfactual: {DA3, true} external depth x {DA3, true} wrist depth through the SAME test
"""
import json
import sys
from pathlib import Path
import numpy as np
from scipy import ndimage
sys.path.insert(0, str(Path(__file__).parent))
import verify_geometry_lib as L

TOL_ABS, TOL_REL = 0.02, 0.02        # GeometryConfig.tolerance_abs_m / tolerance_rel, foundation_vision/geometry.py:32-33
PIX = np.array([174.0, 263.0])       # events.jsonl line 5 (segment_started): segment.grounding.pixel, view external, frame 0
REV = 2                              # the frame-0 scene that carries the targets (source_binding waited for it)

scene, row = L.load_scene_by_revision(REV)
K0, T0 = L.cam_K_T(scene, 0); K1, T1 = L.cam_K_T(scene, 1)
d0 = scene['camera_0_depth_m'].astype(float); d1 = scene['camera_1_depth_m'].astype(float)
t0 = np.load(L.RES / f'verify_geometry_truth_rev{REV}_cam0.npz'); t1 = np.load(L.RES / f'verify_geometry_truth_rev{REV}_cam1.npz')
out = {'pixel_uv': PIX, 'revision': REV, 'frame': row['frame_id']}

# ---- what the run logged
events = [json.loads(l) for l in (L.RUN / 'trial/foundation_vision_harness_V2/events.jsonl').read_text().splitlines()]
seg = [e for e in events if e['event'] == 'segment_started'][0]
cg = [e for e in events if e['event'] == 'contact_grounding'][0]
out['logged'] = {'segment_grounding': seg['segment']['grounding'], 'contact_grounding': {k: cg[k] for k in ('step', 'status', 'reason', 'evidence')}}
print('logged grounding reference:', seg['segment']['grounding'])
print('logged contact_grounding :', cg['status'], cg['reason'], cg['evidence'])

# ---- the harness tolerance and three-way test, re-typed from geometry.py:97-98 and 121-133
def tolerance(z, depth):
    return TOL_ABS + TOL_REL * max(abs(z), abs(depth))


def sample_test(point, K, T, depth_map):
    u, v, z = L.world_to_pixel(point, K, T)
    u, v, z = float(u[0]), float(v[0]), float(z[0])
    inside = 0 <= u <= 511 and 0 <= v <= 511
    col, row_ = int(np.floor(u + .5)), int(np.floor(v + .5))
    dep = float(depth_map[row_, col]) if inside else float('nan')
    valid = inside and np.isfinite(dep) and dep > 0 and z > 0
    diff = z - dep
    tol = tolerance(z, dep) if valid else float('nan')
    verdict = 'invalid' if not valid else ('surface' if abs(diff) <= tol else ('occluded' if diff > tol else 'front'))
    return {'uv': [u, v], 'pixel_col_row': [col, row_], 'predicted_z_m': z, 'sampled_depth_m': dep, 'difference_mm': diff * 1000, 'tolerance_mm': tol * 1000, 'verdict': verdict}


# ---- mug mesh in world, handle part
init = L.decode_initial_state(); term = L.truth_terminal_origins()
v, f, _ = L.object_model('porcelain_mug_1')
R = L.quat_to_mat(init['objects']['porcelain_mug_1']['quat_wxyz'])
p = init['objects']['porcelain_mug_1']['pos'].copy(); p[2] = term['porcelain_mug_1']['origin'][2]
shape = json.loads((L.RES / 'verify_geometry_05a_mug_shape.json').read_text())
ax, ay = shape['axis_xy_body']; body_r = shape['body_outer_radius_max']
tri_body = v[f]
tri_w = tri_body @ R.T + p
rad_v = np.hypot(v[:, 0] - ax, v[:, 1] - ay)
handle_face = (rad_v[f] > body_r + 0.002).all(1)
axis_world = (np.array([ax, ay, 0.0]) @ R.T + p)
out['mug'] = {'origin_world': p, 'axis_xy_world': axis_world[:2], 'body_outer_radius_max_mm': body_r * 1000, 'handle_faces': int(handle_face.sum()),
              'handle_radial_range_mm': [x * 1000 for x in shape['handle_radial_range']],
              'handle_world_z_range': [p[2] + shape['handle_z_range_body'][0], p[2] + shape['handle_z_range_body'][1]]}

# ---- external pixel: DA3 depth, true hit
col, rw = int(PIX[0]), int(PIX[1])
da3 = float(d0[rw, col])
patch = d0[rw - 2:rw + 3, col - 2:col + 3]
o, dvec = L.pixel_ray_world(PIX[0], PIX[1], K0, T0)
t_mug, k_mug = L.ray_cast(o, dvec, tri_w)
hit = o + t_mug * dvec
hit_body = (hit - p) @ R
t_plane_r = (0.42492 - o[2]) / dvec[2]; t_plane_c = (0.43676 - o[2]) / dvec[2]
rn0 = float(L.ray_norm(PIX[0], PIX[1], K0))
out['external'] = {'da3_depth_at_pixel_m': da3, 'da3_patch5x5_median_m': float(np.median(patch)), 'da3_patch5x5_min_max_m': [float(patch.min()), float(patch.max())],
                   'true_mesh_hit_camera_z_m': t_mug, 'true_mesh_hit_range_m': t_mug * rn0, 'true_hit_world': hit, 'true_hit_body_frame': hit_body,
                   'true_hit_on_handle_face': bool(handle_face[k_mug]), 'true_hit_radial_mm': float(np.hypot(hit_body[0] - ax, hit_body[1] - ay) * 1000),
                   'da3_minus_true_camera_z_mm': (da3 - t_mug) * 1000, 'da3_minus_true_along_ray_mm': (da3 - t_mug) * rn0 * 1000,
                   'truth_map_label_at_pixel': int(t0['lab'][rw, col]), 'truth_map_z_at_pixel': float(t0['z'][rw, col]),
                   'rendered_table_along_ray_camera_z_m': float(t_plane_r), 'collision_plane_along_ray_camera_z_m': float(t_plane_c)}
print(f"external [174,263]: DA3 {da3:.9f} m (5x5 median {np.median(patch):.5f}, min {patch.min():.4f}, max {patch.max():.4f}); true mesh hit camera-z {t_mug:.5f} m "
      f"(range {t_mug*rn0:.5f}) on handle face {bool(handle_face[k_mug])}, radial {out['external']['true_hit_radial_mm']:.1f} mm; DA3-true {out['external']['da3_minus_true_camera_z_mm']:+.2f} mm; "
      f"truth map label {int(t0['lab'][rw, col])} z {float(t0['z'][rw, col]):.5f}")

# ---- lifted point (grounding.py:100-101 formula; here with the pixel's own depth = what the contradiction map used)
ray = np.linalg.solve(K0, np.r_[PIX, 1.0])
lifted = (ray * da3 - T0[:3, 3]) @ T0[:3, :3]
dist, cp, ti = L.closest_on_triangles(lifted[None], tri_w)
dist_h, cp_h, ti_h = L.closest_on_triangles(lifted[None], tri_w[handle_face])
vw = v @ R.T + p
handle_vertex = rad_v > body_r + 0.002
near_vertex = np.linalg.norm(vw[handle_vertex] - lifted, axis=1).min()
lb = (lifted - p) @ R
# inside / outside the solid: count ray crossings along +z world from the lifted point (even = outside)
def crossings(pt, direction):
    a = tri_w[:, 0]; e1 = tri_w[:, 1] - a; e2 = tri_w[:, 2] - a
    pp = np.cross(direction[None], e2); det = (e1 * pp).sum(1)
    with np.errstate(divide='ignore', invalid='ignore'):
        inv = 1 / det; s = pt[None] - a; uu = (s * pp).sum(1) * inv; q = np.cross(s, e1); vv = (q * direction[None]).sum(1) * inv; tt = (e2 * q).sum(1) * inv
    return int(((np.abs(det) > 1e-18) & (uu >= 0) & (vv >= 0) & (uu + vv <= 1) & (tt > 1e-9)).sum())
cross = [crossings(lifted, np.array(dv, float)) for dv in ((0.123, 0.456, 0.881), (-0.7, 0.2, 0.68), (0.31, -0.9, 0.3))]
out['lifted_point'] = {'world': lifted, 'distance_to_true_mesh_surface_mm': float(dist[0] * 1000), 'closest_surface_point_world': cp[0], 'closest_face_is_handle': bool(handle_face[ti[0]]),
                       'distance_to_handle_faces_mm': float(dist_h[0] * 1000), 'distance_to_nearest_handle_vertex_mm': float(near_vertex * 1000),
                       'offset_from_true_hit_mm': (lifted - hit) * 1000, 'distance_from_true_hit_mm': float(np.linalg.norm(lifted - hit) * 1000),
                       'radial_from_mug_axis_mm': float(np.hypot(lb[0] - ax, lb[1] - ay) * 1000), 'body_frame': lb, 'ray_crossing_counts_3_directions': cross,
                       'outside_solid': bool(all(c % 2 == 0 for c in cross))}
print(f"lifted point {np.round(lifted, 5)}: {dist[0]*1000:.2f} mm from the true mesh surface (closest face on handle: {bool(handle_face[ti[0]])}); nearest handle vertex {near_vertex*1000:.2f} mm; "
      f"|lifted - true hit| {np.linalg.norm(lifted-hit)*1000:.2f} mm; radial {out['lifted_point']['radial_from_mug_axis_mm']:.1f} mm; crossings {cross}")

# ---- the harness's cross-view test, actual and counterfactual
true_wrist = np.where(np.isfinite(t1['z']), t1['z'], np.nan)
cases = {'A_actual (ext DA3, wrist DA3)': sample_test(lifted, K1, T1, d1),
         'B (ext DA3, wrist TRUE depth)': sample_test(lifted, K1, T1, true_wrist),
         'C (ext TRUE hit, wrist DA3)': sample_test(hit, K1, T1, d1),
         'D (ext TRUE hit, wrist TRUE depth)': sample_test(hit, K1, T1, true_wrist)}
for k, c in cases.items():
    c['truth_label_at_sampled_pixel'] = int(t1['lab'][c['pixel_col_row'][1], c['pixel_col_row'][0]])
    print(f"  {k:36s} uv [{c['uv'][0]:.2f},{c['uv'][1]:.2f}] z {c['predicted_z_m']:.4f} sampled {c['sampled_depth_m']:.4f} diff {c['difference_mm']:+.1f} mm tol {c['tolerance_mm']:.2f} mm -> {c['verdict']}"
          f" (truth label at pixel {c['truth_label_at_sampled_pixel']})")
out['crossview_test'] = cases

# ---- replicate the contradiction-map entry of the external pixel (geometry.py:464-474) -> grounding.py:81-82
pix_point = L.pixel_to_world(float(col), float(rw), da3, K0, T0)
rep = sample_test(pix_point, K1, T1, d1)
# external <- wrist is the only other view; contradictions += front
out['contradiction_map_replication'] = {'point': pix_point, 'same_as_lifted_point_max_abs_diff_m': float(np.abs(pix_point - lifted).max()), 'test': rep,
                                         'front': rep['verdict'] == 'front', 'raised_at': 'grounding.py:81-82 (logged evidence view == reference view "external"); the check at 103-108 would have logged view "wrist"'}
print('contradiction-map replication for external pixel (263,174):', rep['verdict'], 'point identical to lifted:', out['contradiction_map_replication']['same_as_lifted_point_max_abs_diff_m'])

# ---- what the wrist ray through the reprojected location really hits
A = cases['A_actual (ext DA3, wrist DA3)']
ow, dw = L.pixel_ray_world(A['uv'][0], A['uv'][1], K1, T1)
t_h, _ = L.ray_cast(ow, dw, tri_w)
t_tab_r = (0.42492 - ow[2]) / dw[2]; t_tab_c = (0.43676 - ow[2]) / dw[2]
c_, r_ = A['pixel_col_row']
lab1 = t1['lab']
handle_sil_wrist = np.zeros(L.SHAPE, bool)
zb_h, _ = L.rasterize(tri_w[handle_face], 0, K1, T1)
handle_vis_wrist = np.isfinite(zb_h) & (np.abs(zb_h - t1['z']) < 1e-6)          # handle is the first surface there
dist_to_handle_px = ndimage.distance_transform_edt(~handle_vis_wrist)
mug_vis_wrist = lab1 == 1
dist_to_mug_px = ndimage.distance_transform_edt(~mug_vis_wrist)
out['wrist_at_reprojection'] = {'subpixel_ray_first_hit_mug_camera_z_m': None if not np.isfinite(t_h) else t_h, 'rendered_table_camera_z_m': float(t_tab_r), 'collision_plane_camera_z_m': float(t_tab_c),
                                'truth_label_pixel': int(lab1[r_, c_]), 'truth_depth_pixel_m': float(t1['z'][r_, c_]), 'da3_pixel_m': float(d1[r_, c_]),
                                'da3_minus_truth_pixel_mm': float((d1[r_, c_] - t1['z'][r_, c_]) * 1000), 'da3_minus_collision_plane_mm': float((d1[r_, c_] - t_tab_c) * 1000),
                                'pixel_distance_to_visible_handle_px': float(dist_to_handle_px[r_, c_]), 'pixel_distance_to_visible_mug_px': float(dist_to_mug_px[r_, c_]),
                                'rgb_at_pixel': scene['camera_1_rgb'][r_, c_].tolist(),
                                'da3_3x3_m': d1[r_ - 1:r_ + 2, c_ - 1:c_ + 2].tolist(), 'truth_label_3x3': lab1[r_ - 1:r_ + 2, c_ - 1:c_ + 2].tolist()}
print('wrist reprojected pixel', (c_, r_), 'truth label', int(lab1[r_, c_]), 'truth depth %.4f' % t1['z'][r_, c_], 'DA3 %.4f' % d1[r_, c_], 'DA3-truth %+.1f mm' % ((d1[r_, c_] - t1['z'][r_, c_]) * 1000),
      '| distance to visible handle %.2f px, to visible mug %.2f px | subpixel ray hits mug: %s | rendered table z %.4f, collision plane z %.4f' % (
          dist_to_handle_px[r_, c_], dist_to_mug_px[r_, c_], np.isfinite(t_h), t_tab_r, t_tab_c), '| rgb', scene['camera_1_rgb'][r_, c_].tolist())

# is the wrist pixel inside the saved wrist SAM handle mask?
for cand in row['candidate_masks']:
    if cand['target_id'] in ('white_handle', 'white_mug'):
        m = L.unpack_bits(scene[cand['mask_bits_key']])
        C = cases['C (ext TRUE hit, wrist DA3)']
        if cand['view'] == 'wrist':
            out.setdefault('sam_masks', {})[cand['id']] = {'target': cand['target_id'], 'view': 'wrist', 'reprojected_pixel_inside': bool(m[r_, c_]),
                                                         'true_hit_pixel_inside': bool(m[C['pixel_col_row'][1], C['pixel_col_row'][0]])}
        else:
            out.setdefault('sam_masks', {})[cand['id']] = {'target': cand['target_id'], 'view': 'external', 'model_pixel_inside': bool(m[rw, col])}
print('SAM masks:', out.get('sam_masks'))

# ---- true-hit pixel in the wrist: DA3 error, neighbourhood, visibility
C = cases['C (ext TRUE hit, wrist DA3)']
cc, rr = C['pixel_col_row']
out['wrist_at_true_hit'] = {'uv': C['uv'], 'pixel_col_row': [cc, rr], 'true_z_m': C['predicted_z_m'], 'truth_map_z_at_pixel_m': float(t1['z'][rr, cc]), 'truth_label': int(lab1[rr, cc]),
                            'visible_in_wrist': bool(abs(t1['z'][rr, cc] - C['predicted_z_m']) < 2e-3 and lab1[rr, cc] == 1), 'da3_m': float(d1[rr, cc]),
                            'da3_minus_true_point_mm': float((d1[rr, cc] - C['predicted_z_m']) * 1000), 'da3_minus_truth_map_mm': float((d1[rr, cc] - t1['z'][rr, cc]) * 1000),
                            'tolerance_mm': C['tolerance_mm'], 'da3_3x3_minus_truth_map_mm': ((d1 - t1['z'])[rr - 1:rr + 2, cc - 1:cc + 2] * 1000).tolist(),
                            'truth_label_3x3': lab1[rr - 1:rr + 2, cc - 1:cc + 2].tolist(), 'handle_first_surface_3x3': handle_vis_wrist[rr - 1:rr + 2, cc - 1:cc + 2].tolist()}
print('wrist true-hit pixel', (cc, rr), 'true z %.4f, truth map %.4f (label %d), DA3 %.4f -> %+.1f mm vs point, %+.1f mm vs truth map; tol %.2f mm' % (
    C['predicted_z_m'], t1['z'][rr, cc], lab1[rr, cc], d1[rr, cc], (d1[rr, cc] - C['predicted_z_m']) * 1000, (d1[rr, cc] - t1['z'][rr, cc]) * 1000, C['tolerance_mm']))
print('   3x3 DA3-truth mm:', np.round((d1 - t1['z'])[rr - 1:rr + 2, cc - 1:cc + 2] * 1000, 1).tolist(), ' handle-first-surface 3x3:', handle_vis_wrist[rr - 1:rr + 2, cc - 1:cc + 2].astype(int).tolist())

# ---- DA3 error over all visible handle / body pixels of the porcelain mug, both views
def part_stats(dmap, tmap, sel):
    e = (dmap - tmap)[sel]
    e = e[np.isfinite(e)]
    tol = TOL_ABS + TOL_REL * np.maximum(dmap[sel], tmap[sel])
    tol = tol[np.isfinite((dmap - tmap)[sel])]
    return {'n': int(len(e)), **L.quantiles_mm(e), 'frac_error_gt_tolerance_too_far': float((e > tol).mean()), 'frac_error_lt_minus_tolerance': float((e < -tol).mean()),
            'frac_abs_gt_tolerance': float((np.abs(e) > tol).mean())}
zb_h0, _ = L.rasterize(tri_w[handle_face], 0, K0, T0)
handle_vis_ext = np.isfinite(zb_h0) & (np.abs(zb_h0 - t0['z']) < 1e-6)
out['da3_vs_mesh_porcelain'] = {
    'external_handle': part_stats(d0, t0['z'], handle_vis_ext), 'external_body': part_stats(d0, t0['z'], (t0['lab'] == 1) & ~handle_vis_ext),
    'wrist_handle': part_stats(d1, t1['z'], handle_vis_wrist), 'wrist_body': part_stats(d1, t1['z'], (lab1 == 1) & ~handle_vis_wrist),
    'wrist_handle_interior_eroded1px': part_stats(d1, t1['z'], ndimage.binary_erosion(handle_vis_wrist, iterations=1)),
    'external_handle_interior_eroded1px': part_stats(d0, t0['z'], ndimage.binary_erosion(handle_vis_ext, iterations=1))}
for k, s in out['da3_vs_mesh_porcelain'].items():
    print(f"  {k:36s} n={s['n']:5d} DA3-true median {s['p50']:+.1f} mm (p10 {s['p10']:+.1f}, p90 {s['p90']:+.1f}); |e|>tol {s['frac_abs_gt_tolerance']:.2f}; too far beyond tol {s['frac_error_gt_tolerance_too_far']:.2f}")

# ---- how general is the rejection?  run the harness's front test for EVERY visible external handle pixel
rows_, cols_ = np.nonzero(handle_vis_ext & np.isfinite(d0))
res = {'DA3ext_DA3wrist': [], 'DA3ext_TRUEwrist': [], 'TRUEext_DA3wrist': [], 'TRUEext_TRUEwrist': []}
for r0, c0 in zip(rows_, cols_):
    for ek, depth in (('DA3ext', d0[r0, c0]), ('TRUEext', t0['z'][r0, c0])):
        P = L.pixel_to_world(float(c0), float(r0), depth, K0, T0)
        for wk, dm in (('DA3wrist', d1), ('TRUEwrist', true_wrist)):
            res[f'{ek}_{wk}'].append(sample_test(P, K1, T1, dm)['verdict'])
summary = {}
for k, vlist in res.items():
    vals, counts = np.unique(vlist, return_counts=True)
    summary[k] = {str(a): int(b) for a, b in zip(vals, counts)}
out['all_visible_external_handle_pixels_crossview_verdicts'] = {'n_pixels': int(len(rows_)), 'verdict_counts': summary}
print('cross-view verdicts for all', len(rows_), 'visible external handle pixels:')
for k, s in summary.items():
    print('   ', k, s)
L.dump_json(out, L.RES / 'verify_geometry_05_handle.json')
