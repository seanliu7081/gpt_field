"""verify_geometry_01_loader.py -- claim 6: loader validation, done with my own code first.

(a) decode the initial state and compare with truth_terminal.json
(b) rest-z model: lowest collision-box corner on the table top
(c) truth-mesh silhouettes vs saved SAM masks (IoU, mirrored IoU) in both cameras, every revision that has masks
(d) cross-check my mesh reader / pose against the analyst's geometry_truth_common (imported ONLY for comparison)
(e) table visual mesh: where is the rendered table top?
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import verify_geometry_lib as L

out = {}
init = L.decode_initial_state()
term = L.truth_terminal_origins()
out['initial_state'] = {'time': init['time'], 'qvel_abs_max': init['qvel_abs_max'], 'arm_q': init['arm_q'], 'finger_q': init['finger_q'],
                        'objects': {k: {'pos': v['pos'], 'quat_wxyz': v['quat_wxyz']} for k, v in init['objects'].items()}}
print('initial state: time', init['time'], 'max|qvel|', init['qvel_abs_max'])
for name, v in init['objects'].items():
    print(f"  {name:26s} pos {np.round(v['pos'], 6)} quat {np.round(v['quat_wxyz'], 6)}")

# ---------------------------------------------------------------- (a) initial vs terminal truth
cmp = {}
for name, t in term.items():
    p0 = init['objects'][name]['pos']
    d = (p0 - t['origin']) * 1000
    cmp[name] = {'initial_pos': p0, 'terminal_origin_4dp': t['origin'], 'diff_mm_xyz': d,
                 'xy_diff_mm': float(np.linalg.norm(d[:2])), 'z_diff_mm': float(d[2]),
                 'xy_within_rounding_0p05mm': bool(np.all(np.abs(d[:2]) <= 0.05 + 1e-9)),
                 'terminal_low_z': t['low_z'], 'terminal_high_z': t['high_z'], 'window_disp_mm': t['window_disp_mm'],
                 'tilt_change_from_reset_deg': t['tilt_change_from_reset_deg']}
    print(f"{name}: initial {np.round(p0, 5)} terminal {t['origin']} diff mm {np.round(d, 3)}  |xy| {np.linalg.norm(d[:2]):.4f} mm  dz {d[2]:+.2f} mm")
out['initial_vs_truth_terminal'] = cmp

# ---------------------------------------------------------------- (b) rest-z model and mesh extents
TABLE_COLLISION_TOP = 0.42492 + 0.01184
models = {n: L.object_model(n) for n in L.OBJECTS}
rest = {}
for name in L.OBJECTS:
    v, f, corners = models[name]
    R = L.quat_to_mat(init['objects'][name]['quat_wxyz'])
    cz = (corners @ R.T)[:, 2]
    vz = (v @ R.T)[:, 2]
    rest_z = TABLE_COLLISION_TOP - cz.min()
    rest[name] = {'n_vertices': len(v), 'n_faces': len(f), 'collision_min_z_body_mm': float(cz.min() * 1000), 'visual_min_z_body_mm': float(vz.min() * 1000),
                  'visual_max_z_body_mm': float(vz.max() * 1000), 'rest_z_origin_from_collision': float(rest_z),
                  'rest_z_origin_from_visual': float(TABLE_COLLISION_TOP - vz.min())}
    if name in term:
        rest[name]['truth_terminal_origin_z'] = float(term[name]['origin'][2])
        rest[name]['rest_model_minus_truth_mm'] = float((rest_z - term[name]['origin'][2]) * 1000)
        rest[name]['visual_bottom_world_z_at_truth_origin'] = float(term[name]['origin'][2] + vz.min())
        rest[name]['visual_top_world_z_at_truth_origin'] = float(term[name]['origin'][2] + vz.max())
    print(name, {k: (round(x, 5) if isinstance(x, float) else x) for k, x in rest[name].items()})
out['rest_z_model'] = rest


def truth_pose(name):
    """World pose I use: initial xy + quat; z = truth_terminal origin for the two target mugs, rest-z model otherwise."""
    p = init['objects'][name]['pos'].copy()
    p[2] = term[name]['origin'][2] if name in term else rest[name]['rest_z_origin_from_collision']
    return p, L.quat_to_mat(init['objects'][name]['quat_wxyz'])


def object_tris(name):
    v, f, _ = models[name]
    p, R = truth_pose(name)
    return (v @ R.T + p)[f]


out['truth_pose_used'] = {n: {'pos': truth_pose(n)[0], 'quat_wxyz': init['objects'][n]['quat_wxyz']} for n in L.OBJECTS}

# ---------------------------------------------------------------- (c) silhouettes vs SAM masks
TARGET_TO_OBJECT = {'white_mug': 'porcelain_mug_1', 'yellow_white_mug': 'white_yellow_mug_1', 'red_mug': 'red_coffee_mug_1'}
rows = L.snapshot_rows()
iou_rows = []
for rev in (2, 4, 10, 13, 18):
    scene, row = L.load_scene_by_revision(rev)
    full = {}
    for ci, view in ((0, 'external'), (1, 'wrist')):
        K, T = L.cam_K_T(scene, ci)
        zb = np.full(L.SHAPE, np.inf); lab = np.full(L.SHAPE, -1, np.int64)
        for k, name in enumerate(L.OBJECTS):
            L.rasterize(object_tris(name), k, K, T, zbuf=zb, labbuf=lab)
        full[view] = lab
    for cand in row['candidate_masks']:
        obj = TARGET_TO_OBJECT.get(cand['target_id'])
        if obj is None:
            continue
        sam = L.unpack_bits(scene[cand['mask_bits_key']])
        assert int(sam.sum()) == cand['pixels'], (sam.sum(), cand['pixels'])
        ci = 0 if cand['view'] == 'external' else 1
        K, T = L.cam_K_T(scene, ci)
        zb, lab = L.rasterize(object_tris(obj), 0, K, T)
        sil_alone = np.isfinite(zb)                                   # whole projected mesh
        sil_vis = full[cand['view']] == L.OBJECTS.index(obj)          # part not hidden by the other five objects
        def iou(a, b):
            return float((a & b).sum() / max(1, (a | b).sum()))
        rr, cc = np.nonzero(sil_vis); sr, sc = np.nonzero(sam)
        rec = {'rev': rev, 'frame': row['frame_id'], 'candidate': cand['id'], 'target': cand['target_id'], 'view': cand['view'],
               'sam_px': int(sam.sum()), 'mesh_px_alone': int(sil_alone.sum()), 'mesh_px_visible': int(sil_vis.sum()),
               'iou_alone': iou(sil_alone, sam), 'iou_visible': iou(sil_vis, sam),
               'iou_mirror_lr_alone': iou(sil_alone[:, ::-1], sam), 'iou_mirror_ud_alone': iou(sil_alone[::-1, :], sam),
               'iou_rot180_alone': iou(sil_alone[::-1, ::-1], sam), 'iou_transpose_alone': iou(sil_alone.T, sam),
               'centroid_mesh_uv': [float(cc.mean()), float(rr.mean())] if len(rr) else None, 'centroid_sam_uv': [float(sc.mean()), float(sr.mean())],
               'sam_px_outside_mesh': int((sam & ~sil_alone).sum()), 'mesh_px_outside_sam': int((sil_alone & ~sam).sum())}
        iou_rows.append(rec)
        print(f"rev {rev:2d} f{row['frame_id']:2d} {cand['target_id']:17s} {cand['view']:8s} IoU alone {rec['iou_alone']:.3f} visible {rec['iou_visible']:.3f} "
              f"mirrorLR {rec['iou_mirror_lr_alone']:.3f} mirrorUD {rec['iou_mirror_ud_alone']:.3f} rot180 {rec['iou_rot180_alone']:.3f} T {rec['iou_transpose_alone']:.3f} "
              f"sam {rec['sam_px']} mesh {rec['mesh_px_alone']}/{rec['mesh_px_visible']}")
out['silhouette_vs_sam'] = iou_rows

# sensitivity: how much pose error would the IoU tolerate?  shift the porcelain mug in x / y / z and yaw (frame 0, both views)
scene, row = L.load_scene_by_revision(2)
sens = {}
for cand in row['candidate_masks']:
    if cand['target_id'] != 'white_mug':
        continue
    sam = L.unpack_bits(scene[cand['mask_bits_key']])
    ci = 0 if cand['view'] == 'external' else 1
    K, T = L.cam_K_T(scene, ci)
    v, f, _ = models['porcelain_mug_1']
    p, R = truth_pose('porcelain_mug_1')
    res = {}
    for label, dp, dyaw in (('none', (0, 0, 0), 0), ('x+5mm', (.005, 0, 0), 0), ('x-5mm', (-.005, 0, 0), 0), ('y+5mm', (0, .005, 0), 0), ('y-5mm', (0, -.005, 0), 0),
                            ('z+5mm', (0, 0, .005), 0), ('z-5mm', (0, 0, -.005), 0), ('z=initial 0.48', (0, 0, .48 - p[2]), 0),
                            ('yaw+5deg', (0, 0, 0), 5), ('yaw-5deg', (0, 0, 0), -5), ('yaw+180deg', (0, 0, 0), 180)):
        Rz = L.axis_angle_T([0, 0, 1], np.radians(dyaw))[:3, :3]
        tri = (v @ (Rz @ R).T + p + np.array(dp))[f]
        zb, _ = L.rasterize(tri, 0, K, T)
        sil = np.isfinite(zb)
        res[label] = float((sil & sam).sum() / (sil | sam).sum())
    sens[cand['view']] = res
    print('sensitivity', cand['view'], {k: round(x, 3) for k, x in res.items()})
out['iou_pose_sensitivity_porcelain_frame0'] = sens

# ---------------------------------------------------------------- (d) cross-check against the analyst's loader (comparison only)
import importlib.util
spec = importlib.util.spec_from_file_location('gtc', str(Path(__file__).parent / 'geometry_truth_common.py'))
gtc = importlib.util.module_from_spec(spec); spec.loader.exec_module(gtc)
lay = gtc.truth_layout()
cross = {}
for name in L.OBJECTS:
    v, f, _ = models[name]
    p, R = truth_pose(name)
    mine = v @ R.T + p
    theirs = lay[name]['verts_world']
    same_shape = mine.shape == theirs.shape and np.array_equal(f, lay[name]['faces'])
    cross[name] = {'same_topology': bool(same_shape), 'max_abs_vertex_diff_mm': float(np.abs(mine - theirs).max() * 1000) if same_shape else None,
                   'pos_diff_mm': ((p - lay[name]['pos']) * 1000), 'their_z_source': lay[name]['z_source']}
    print('cross-check', name, cross[name]['same_topology'], cross[name]['max_abs_vertex_diff_mm'], np.round(cross[name]['pos_diff_mm'], 4))
out['cross_check_vs_geometry_truth_common'] = cross
out['analyst_table_top_z'] = float(gtc.TABLE_TOP_Z)
out['analyst_table_region'] = [list(map(float, x)) if isinstance(x, tuple) else float(x) for x in gtc.table_region()]

# ---------------------------------------------------------------- (e) table visual mesh
(tv, tf), boxes = L.scene_table()
tri = tv[tf]
nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
area = np.linalg.norm(nrm, axis=1) / 2
up = nrm[:, 2] / np.maximum(np.linalg.norm(nrm, axis=1), 1e-30)
zc = tri[:, :, 2].mean(1)
top = (np.abs(up) > 0.999) & (zc > 0.40)
zvals = np.round(zc[top], 5)
uniq, inv = np.unique(zvals, return_inverse=True)
area_by_z = np.bincount(inv, weights=area[top])
order = np.argsort(-area_by_z)[:6]
tt = tri[top & (np.abs(zc - uniq[order[0]]) < 1e-4)].reshape(-1, 3)
out['table_visual_mesh'] = {'n_vertices': len(tv), 'n_faces': len(tf), 'bbox_min': tv.min(0), 'bbox_max': tv.max(0),
                            'horizontal_face_levels_z_and_area_m2': [[float(uniq[i]), float(area_by_z[i])] for i in order],
                            'top_level_xy_bbox': [tt[:, 0].min(), tt[:, 0].max(), tt[:, 1].min(), tt[:, 1].max()],
                            'collision_boxes_top_z': [float(b[:, 2].max()) for b in boxes],
                            'collision_boxes_xy_bbox': [[float(b[:, 0].min()), float(b[:, 0].max()), float(b[:, 1].min()), float(b[:, 1].max())] for b in boxes]}
print('table visual mesh bbox', np.round(tv.min(0), 4), np.round(tv.max(0), 4))
print('horizontal face levels (z, area m2):', out['table_visual_mesh']['horizontal_face_levels_z_and_area_m2'])
print('top level xy bbox', np.round(out['table_visual_mesh']['top_level_xy_bbox'], 4))
print('collision box tops', out['table_visual_mesh']['collision_boxes_top_z'])
print('collision boxes xy', np.round(out['table_visual_mesh']['collision_boxes_xy_bbox'], 4))

L.dump_json(out, L.RES / 'verify_geometry_01_loader.json')
print('written', L.RES / 'verify_geometry_01_loader.json')
