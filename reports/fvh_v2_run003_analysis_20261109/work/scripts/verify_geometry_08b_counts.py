"""verify_geometry_08b_counts.py -- (a) why do my robot-source-pixel counts (345/354/148/7) differ from the analyst's
(333/339/129/6)?  Re-label with the table assumed at the COLLISION height (analytic plane z=0.43676 inside the central
collision rectangle) instead of the rendered table mesh.  (b) attribute the 'memory' scene points of frame 46
(source index -1, observed at frame 36) to their frame-36 source pixels."""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import verify_geometry_lib as L

meta = json.loads((L.RES / 'verify_geometry_03_truth_maps.json').read_text())
BODIES = meta['robot_bodies']
Z_COLL = 0.42492 + 0.01184
out = {'analyst_like_labels': {}}


def src(scene, row, idx):
    slices = row['evidence']['scene_point_view_slices']
    view = np.full(len(idx), -1); rr = np.full(len(idx), -1); cc = np.full(len(idx), -1)
    for k, name in enumerate(('external', 'wrist')):
        lo, hi = slices[name]
        d = scene[f'camera_{k}_depth_m']
        r, c = np.nonzero(np.isfinite(d) & (d > 0))
        m = (idx >= lo) & (idx < hi)
        view[m] = k; rr[m] = r[idx[m] - lo]; cc[m] = c[idx[m] - lo]
    return view, rr, cc


for rev in (1, 4, 10, 18):
    scene, row = L.load_scene_by_revision(rev)
    K, T = L.cam_K_T(scene, 0)
    t = np.load(L.RES / f'verify_geometry_truth_rev{rev}_cam0.npz')
    lab, zrob = t['lab'], t['zrobot']
    zc, Pc = L.plane_z_depth(K, T, Z_COLL)
    x0, x1, y0, y1 = -0.25 - 0.44432, -0.25 + 0.44432, 0.25 - 0.19761 - 0.67171, 0.25 - 0.19761 + 0.67171
    on = np.isfinite(zc) & (Pc[..., 0] > x0) & (Pc[..., 0] < x1) & (Pc[..., 1] > y0) & (Pc[..., 1] < y1)
    plane = np.where(on, zc, np.inf)
    # object depth = my truth where label is an object (objects are unaffected by the table height)
    zobj = np.where((lab >= 0) & (lab < 10), t['z'], np.inf)
    robot_like = np.isfinite(zrob) & (zrob <= np.minimum(plane, zobj) + 1e-9)
    robot_mine = (lab >= 20) & (lab < 40)
    res = {'frame': row['frame_id'], 'robot_px_mine': int(robot_mine.sum()), 'robot_px_collision_table': int(robot_like.sum()),
           'mine_not_theirs_px': int((robot_mine & ~robot_like).sum()), 'theirs_not_mine_px': int((robot_like & ~robot_mine).sum())}
    strip = robot_mine & ~robot_like
    if strip.any():
        bod, cnt = np.unique([BODIES[l - 20] for l in lab[strip]], return_counts=True)
        res['strip_bodies'] = {str(a): int(b) for a, b in zip(bod, cnt)}
        Ps = L.pixel_to_world(*np.nonzero(strip)[::-1], t['z'][strip], K, T)
        res['strip_world_z_range'] = [float(Ps[:, 2].min()), float(Ps[:, 2].max())]
    for fam, ik in (('external_scene', 'point_source_indices'), ('self', 'self_source_indices'), ('unresolved', 'unresolved_source_indices'), ('disputed', 'disputed_source_indices')):
        view, rr, cc = src(scene, row, scene[ik])
        m = view == 0
        res[fam] = {'robot_mine': int(robot_mine[rr[m], cc[m]].sum()), 'robot_collision_table': int(robot_like[rr[m], cc[m]].sum())}
    out['analyst_like_labels'][rev] = res
    print(f"rev {rev} frame {row['frame_id']}: robot px mine {res['robot_px_mine']} vs collision-table labelling {res['robot_px_collision_table']} (strip {res['mine_not_theirs_px']} px, bodies {res.get('strip_bodies')}, "
          f"world z {np.round(res.get('strip_world_z_range', [np.nan, np.nan]), 4)}) | saved points from robot px: " + ', '.join(f"{f} {res[f]['robot_mine']}/{res[f]['robot_collision_table']}" for f in ('external_scene', 'self', 'unresolved', 'disputed')))

# ---- (b) memory points at frame 46 (rev 10): match to rev 9 (frame 36)
s10, r10 = L.load_scene_by_revision(10); s9, r9 = L.load_scene_by_revision(9)
mem = s10['point_source_indices'] < 0
P10 = s10['scene_points'][mem]
# build frame-36 truth (robot at frame-36 joints)
robot = L.RobotTruth()
parts, frames = robot.pose(np.array(r9['evidence']['captured_joints']), np.array(r9['evidence']['captured_state8'])[6:8])
K, T = L.cam_K_T(s9, 0)
zrob = np.full(L.SHAPE, np.inf)
for body, mesh, tri in parts:
    L.rasterize(tri, 0, K, T, zbuf=zrob)
t10 = np.load(L.RES / 'verify_geometry_truth_rev10_cam0.npz')      # static scene part is identical; only the robot differs
static = np.load(L.RES / 'verify_geometry_truth_rev10_cam0.npz')
# static (non-robot) depth: rebuild from rev-10 truth by removing the robot is not possible where it occludes; instead compare robot depth with objects/table/background of rev 9 built here
import importlib
tm = importlib.import_module('verify_geometry_03_truth_maps') if False else None
# simple and sufficient: a frame-36 source pixel is a robot pixel if the frame-36 robot depth is finite and no OBJECT is nearer (objects never moved; the table/background are always behind the robot)
zobj = np.where((static['lab'] >= 0) & (static['lab'] < 10), static['z'], np.inf)
robot36 = np.isfinite(zrob) & (zrob <= zobj + 1e-9)
view9, rr9, cc9 = src(s9, r9, s9['point_source_indices'])
A = s9['scene_points']
# exact float32 match of coordinates
key9 = {tuple(p): i for i, p in enumerate(map(tuple, A))}
hit = np.array([key9.get(tuple(p), -1) for p in map(tuple, P10)])
matched = hit >= 0
src_view = view9[hit[matched]]; rr = rr9[hit[matched]]; cc = cc9[hit[matched]]
ext = src_view == 0
n_robot = int(robot36[rr[ext], cc[ext]].sum())
d9 = s9['camera_0_depth_m'].astype(float)
err = (d9 - zrob)[rr[ext], cc[ext]][robot36[rr[ext], cc[ext]]]
out['memory_points_frame46'] = {'n_memory_points_rev10': int(mem.sum()), 'matched_exactly_in_rev9': int(matched.sum()), 'from_external_view': int(ext.sum()), 'from_wrist_view': int((src_view == 1).sum()),
                                'rev9_points_themselves_memory': int((src_view < 0).sum()), 'external_source_pixel_is_robot_at_frame36': n_robot,
                                'da3_minus_true_robot_depth_median_mm': float(np.median(err) * 1000) if len(err) else None,
                                'observed_frame_ids': {int(a): int(b) for a, b in zip(*np.unique(s10['point_observed_frame_id'][mem], return_counts=True))}}
print('frame-46 memory points:', out['memory_points_frame46'])
L.dump_json(out, L.RES / 'verify_geometry_08b_counts.json')
