"""verify_geometry_03_truth_maps.py -- build MY full truth depth + label maps (objects, rendered table mesh,
robot visual meshes, arena background) for the revisions used in the verification.  Saved to results/ as
verify_geometry_truth_rev{rev}_cam{ci}.npz  (z = camera-z depth, inf where nothing; lab = label id).

Label ids:  0..5 objects in BDDL order | 10 table visual mesh | 20+i robot body i (sorted names, see json) |
            40+j arena background geom j | -1 nothing
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import verify_geometry_lib as L

init = L.decode_initial_state(); term = L.truth_terminal_origins()
COLL_TOP = 0.42492 + 0.01184
robot = L.RobotTruth()
(tv, tf), boxes = L.scene_table()
TABLE_TRIS = tv[tf]
BG = L.scene_background()
BG_NAMES = sorted(BG)


def object_pose(name):
    v, f, corners = L.object_model(name)
    R = L.quat_to_mat(init['objects'][name]['quat_wxyz'])
    p = init['objects'][name]['pos'].copy()
    p[2] = term[name]['origin'][2] if name in term else COLL_TOP - (corners @ R.T)[:, 2].min()
    return v, f, R, p


OBJ_TRIS = {}
for n in L.OBJECTS:
    v, f, R, p = object_pose(n)
    OBJ_TRIS[n] = (v @ R.T + p)[f]

meta = {'objects': L.OBJECTS, 'background': BG_NAMES, 'table_label': 10, 'robot_label_base': 20, 'background_label_base': 40, 'revisions': {}}
ROBOT_BODIES = None
for rev in (1, 2, 4, 10, 13, 14, 18):
    scene, row = L.load_scene_by_revision(rev)
    ev = row['evidence']
    parts, frames = robot.pose(np.array(ev['captured_joints']), np.array(ev['captured_state8'])[6:8])
    bodies = sorted({p[0] for p in parts})
    if ROBOT_BODIES is None:
        ROBOT_BODIES = bodies
    assert bodies == ROBOT_BODIES
    for ci in (0, 1):
        K, T = L.cam_K_T(scene, ci)
        zb = np.full(L.SHAPE, np.inf); lab = np.full(L.SHAPE, -1, np.int64)
        for j, name in enumerate(BG_NAMES):
            L.rasterize(BG[name], 40 + j, K, T, zbuf=zb, labbuf=lab)
        L.rasterize(TABLE_TRIS, 10, K, T, zbuf=zb, labbuf=lab)
        for k, n in enumerate(L.OBJECTS):
            L.rasterize(OBJ_TRIS[n], k, K, T, zbuf=zb, labbuf=lab)
        zrob = np.full(L.SHAPE, np.inf); labrob = np.full(L.SHAPE, -1, np.int64)
        for body, mesh, tri in parts:
            L.rasterize(tri, 20 + bodies.index(body), K, T, zbuf=zrob, labbuf=labrob)
        closer = zrob < zb
        zb[closer] = zrob[closer]; lab[closer] = labrob[closer]
        np.savez_compressed(L.RES / f'verify_geometry_truth_rev{rev}_cam{ci}.npz', z=zb, lab=lab, zrobot=zrob, labrobot=labrob)
        cnt = {'object': int(((lab >= 0) & (lab < 10)).sum()), 'table': int((lab == 10).sum()), 'robot': int(((lab >= 20) & (lab < 40)).sum()),
               'background': int((lab >= 40).sum()), 'none': int((lab < 0).sum()), 'robot_silhouette_incl_occluded': int(np.isfinite(zrob).sum())}
        meta['revisions'][f'{rev}/cam{ci}'] = {'frame': row['frame_id'], 'counts': cnt}
        print(rev, row['frame_id'], 'cam', ci, cnt)
meta['robot_bodies'] = ROBOT_BODIES
L.dump_json(meta, L.RES / 'verify_geometry_03_truth_maps.json')
# is the stored depth identical between the two frame-0 revisions (1 and 2)?
s1, _ = L.load_scene_by_revision(1); s2, _ = L.load_scene_by_revision(2)
for k in ('camera_0_depth_m', 'camera_1_depth_m', 'camera_0_rgb', 'camera_1_rgb', 'camera_0_world_to_camera', 'camera_1_world_to_camera'):
    print('rev1 == rev2', k, bool(np.array_equal(s1[k], s2[k], equal_nan=True)) if s1[k].dtype.kind == 'f' else bool(np.array_equal(s1[k], s2[k])))
