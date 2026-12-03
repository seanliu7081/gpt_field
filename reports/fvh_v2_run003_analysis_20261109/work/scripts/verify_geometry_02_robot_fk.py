"""verify_geometry_02_robot_fk.py -- validate MY forward kinematics of the Panda before using it as truth.

Checks, all against data stored in the run (not against the analyst):
  (1) FK position of the eye_in_hand camera vs the centre of camera_1_world_to_camera saved in the NPZ
  (2) FK camera axes vs the NPZ rotation (MuJoCo camera: x right, y up, -z forward  ->  NPZ: x right, y down, z forward)
  (3) FK grip-site pose vs captured_state8 (xyz + axis-angle)
  (4) my robot visual-mesh silhouette vs the one saved SAM 'robot' mask (frame 60) and vs image colour
  (5) (comparison only) my exact robot depth vs the analyst's robot_exact_depth_*.npy
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import verify_geometry_lib as L

robot = L.RobotTruth()
out = {}


def rotvec(R):
    ang = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if ang < 1e-12:
        return np.zeros(3)
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.linalg.norm(ax) < 1e-9:      # angle ~ pi
        w, v = np.linalg.eigh((R + np.eye(3)) / 2)
        return v[:, -1] * ang
    return ax / np.linalg.norm(ax) * ang


for rev in (1, 2, 4, 10, 13, 14, 18):
    scene, row = L.load_scene_by_revision(rev)
    ev = row['evidence']
    q = np.array(ev['captured_joints']); s8 = np.array(ev['captured_state8'])
    parts, frames = robot.pose(q, s8[6:8])
    K1, T1 = L.cam_K_T(scene, 1)
    c_npz = L.cam_center(T1)
    Tc = frames['camera:eye_in_hand']
    R_expected = np.diag([1.0, -1.0, -1.0]) @ Tc[:3, :3].T
    dR = R_expected @ T1[:3, :3].T
    ang = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
    Te = frames['eef']
    # robosuite reports the eef orientation of the grip site; state8[3:6] is an axis-angle of that rotation
    rv = rotvec(Te[:3, :3])
    rv_s = s8[3:6]
    Rs = L.axis_angle_T(rv_s / np.linalg.norm(rv_s), np.linalg.norm(rv_s))[:3, :3]
    dRe = Rs.T @ Te[:3, :3]
    ange = np.degrees(np.arccos(np.clip((np.trace(dRe) - 1) / 2, -1, 1)))
    rec = {'frame': row['frame_id'], 'wrist_cam_centre_npz': c_npz, 'wrist_cam_centre_fk': Tc[:3, 3], 'wrist_cam_centre_diff_mm': float(np.linalg.norm(c_npz - Tc[:3, 3]) * 1000),
           'wrist_cam_rotation_diff_deg': float(ang), 'eef_fk': Te[:3, 3], 'eef_state8': s8[:3], 'eef_pos_diff_mm': float(np.linalg.norm(Te[:3, 3] - s8[:3]) * 1000),
           'eef_rotation_diff_deg_vs_state8_axis_angle': float(ange), 'finger_q': s8[6:8], 'n_visual_geoms': len(parts), 'n_triangles': int(sum(len(p[2]) for p in parts)),
           'link0_origin': frames['link0'][:3, 3]}
    out[rev] = rec
    print(f"rev {rev:2d} frame {row['frame_id']:2d}: wrist-cam centre FK-NPZ {rec['wrist_cam_centre_diff_mm']:.3f} mm, rot {ang:.4f} deg | eef pos FK-state8 {rec['eef_pos_diff_mm']:.3f} mm, rot {ange:.3f} deg | geoms {len(parts)} tris {rec['n_triangles']}")

# ---- silhouette vs SAM robot mask (frame 60, rev 18) and colour
scene, row = L.load_scene_by_revision(18)
ev = row['evidence']
parts, frames = robot.pose(np.array(ev['captured_joints']), np.array(ev['captured_state8'])[6:8])
bodies = sorted({p[0] for p in parts})
K0, T0 = L.cam_K_T(scene, 0)
zb = np.full(L.SHAPE, np.inf); lab = np.full(L.SHAPE, -1, np.int64)
for body, mesh, tri in parts:
    L.rasterize(tri, bodies.index(body), K0, T0, zbuf=zb, labbuf=lab)
sil = np.isfinite(zb)
cand = [c for c in row['candidate_masks'] if c['target_id'] == 'robot'][0]
sam = L.unpack_bits(scene[cand['mask_bits_key']])
iou = (sil & sam).sum() / (sil | sam).sum()
out['sam_robot_mask_frame60'] = {'candidate': cand['id'], 'sam_px': int(sam.sum()), 'my_exact_silhouette_px': int(sil.sum()), 'iou': float(iou),
                                 'iou_mirror_lr': float((sil[:, ::-1] & sam).sum() / (sil[:, ::-1] | sam).sum()),
                                 'frac_sam_inside_mine': float((sil & sam).sum() / sam.sum()), 'frac_mine_inside_sam': float((sil & sam).sum() / sil.sum())}
print('frame 60 exact robot silhouette vs SAM robot mask:', out['sam_robot_mask_frame60'])

# ---- comparison with the analyst's exact robot depth (comparison only, frames 0/4/46/60 external + wrist)
cmp = {}
for rev, frame in ((1, 0), (4, 4), (10, 46), (18, 60)):
    scene, row = L.load_scene_by_revision(rev)
    ev = row['evidence']
    parts, frames = robot.pose(np.array(ev['captured_joints']), np.array(ev['captured_state8'])[6:8])
    for ci in (0, 1):
        K, T = L.cam_K_T(scene, ci)
        zb = np.full(L.SHAPE, np.inf)
        for body, mesh, tri in parts:
            L.rasterize(tri, 0, K, T, zbuf=zb)
        np.save(L.RES / f'verify_geometry_robot_depth_frame{frame}_cam{ci}.npy', zb)
        theirs = np.load(L.RES / f'robot_exact_depth_frame{frame}_cam{ci}.npy')
        a = np.isfinite(zb); b = np.isfinite(theirs)
        both = a & b
        d = (zb - theirs)[both]
        cmp[f'{frame}/cam{ci}'] = {'mine_px': int(a.sum()), 'theirs_px': int(b.sum()), 'both_px': int(both.sum()), 'only_mine': int((a & ~b).sum()), 'only_theirs': int((b & ~a).sum()),
                                   'depth_diff_mm_abs_p50': float(np.median(np.abs(d)) * 1000) if len(d) else None,
                                   'depth_diff_mm_abs_p99': float(np.quantile(np.abs(d), .99) * 1000) if len(d) else None,
                                   'depth_diff_mm_abs_max': float(np.abs(d).max() * 1000) if len(d) else None}
        print('compare with analyst robot depth', frame, 'cam', ci, cmp[f'{frame}/cam{ci}'])
out['comparison_with_analyst_robot_depth'] = cmp
L.dump_json(out, L.RES / 'verify_geometry_02_robot_fk.json')
