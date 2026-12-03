#!/usr/bin/env python
"""code_trace appendix: (a) how close the step-4 blocker ray passes to each FK link envelope and the
collision hulls (RobotCollisionModel, include_visual True/False); (b) whether the step-1 wrist
reprojection [377.3,338.9] lies inside the wrist white_handle SAM candidate mask (Codex claim).
Pure numpy/scipy on saved arrays and the frozen source; no simulator/model."""
import json, sys
import numpy as np

RUN = '/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003'
VIS = f'{RUN}/trial/foundation_vision_harness_V2/vision'
SN = [json.loads(l) for l in open(f'{VIS}/snapshots.jsonl')]
sys.path.insert(0, f'{RUN}/source_at_launch/src')
from gpt_field.robodojo_direct_sim import PandaKinematics
from gpt_field.foundation_harness.robot_geometry import RobotCollisionModel

z = np.load(f'{VIS}/scene_000004_frame_000004.npz', allow_pickle=False)
meta = [s for s in SN if s['arrays'] == 'scene_000004_frame_000004.npz'][0]['evidence']
K0, W0 = z['camera_0_intrinsics'], z['camera_0_world_to_camera']
P = np.array([-0.17377348407073537, 0.041007302654036626, 0.8232649643956316])
origin = -W0[:3, :3].T @ W0[:3, 3]
direction = (P - origin) / np.linalg.norm(P - origin)
kin_meta = json.load(open(f'{RUN}/robot_kinematics.json'))
kin = PandaKinematics.from_xml(kin_meta['robot_xml'], kin_meta['gripper_xml'])
state8 = np.asarray(meta['captured_state8'], float); joints = np.asarray(meta['captured_joints'], float)
bound = kin.bind(state8, joints)
print(f'captured state8 pos {state8[:3].round(4).tolist()} joints {joints.round(3).tolist()}')

def phi(shape, pts):
    local = (pts - shape.pose[:3, 3]) @ shape.pose[:3, :3]
    return np.max(local @ shape.equations[:, :3].T + shape.equations[:, 3], axis=1)

ts = np.linspace(0.55, 1.15, 1201)
ray_pts = origin[None] + ts[:, None] * direction[None]
for label, include_visual in (('visual envelopes (self-mask model)', True), ('collision hulls (motion filter model)', False)):
    model = RobotCollisionModel(kin, include_visual=include_visual)
    shapes = model.shapes(bound, joints, state8[6:8])
    print(f'\n== {label}: distance of the step-4 camera ray to each robot shape (min over range 0.55-1.15 m); phi(P) = signed distance of the DA3 point itself')
    rows = []
    for s in shapes:
        ph = phi(s, ray_pts); i = int(np.argmin(ph))
        rows.append((float(ph[i]), float(ts[i]), s.name, float(phi(s, P[None])[0])))
    for ph, t, name, php in sorted(rows)[:8]:
        print(f'   {name:32s} min phi along ray {ph*1000:7.1f} mm at range {t:.3f} m ; phi(DA3 point)={php*1000:7.1f} mm')
    # pixel-space: project each shape's vertices and report the signed distance of pixel (290,6) to the convex
    # silhouette polygon (cv2.pointPolygonTest: POSITIVE = inside, negative = outside), plus the runtime ray test.
    import cv2
    print('   signed pixel distance of (u=290,v=6) to each projected convex silhouette (positive = inside) and runtime ray_entry_distances:')
    out = []
    for s in shapes:
        verts = s.surface_points() @ W0[:3, :3].T + W0[:3, 3]
        vis = verts[verts[:, 2] > 1e-5]
        if len(vis) < 3:
            continue
        proj = vis @ K0.T; uv = np.float32(proj[:, :2] / proj[:, 2:3])
        hull = cv2.convexHull(uv)
        d = cv2.pointPolygonTest(hull, (290., 6.), True)
        entry = float(s.ray_entry_distances(origin, P[None])[0])
        out.append((-d, s.name, entry))
    for d, name, entry in sorted(out)[:6]:
        print(f'   {name:32s} silhouette {-d:8.1f} px ; ray entry range {entry:.4f} m')

# (b) wrist mask containment for the grounding reprojection
z0 = np.load(f'{VIS}/scene_000002_frame_000000.npz', allow_pickle=False)
row = [s for s in SN if s['arrays'] == 'scene_000002_frame_000000.npz'][0]
print('\n== step-1 wrist reprojection (row 339, col 377) vs SAM candidate masks of frame 0 rev 2')
for m in row['candidate_masks']:
    bits = z0[m['mask_bits_key']]; mask = np.unpackbits(bits)[:m['shape'][0]*m['shape'][1]].reshape(m['shape']).astype(bool)
    if m.get('view') == 'wrist':
        print(f"   target={m.get('target_id'):18s} candidate={m.get('candidate_id')} score={m.get('score')} inside(339,377)={bool(mask[339,377])} mask_pixels={int(mask.sum())}")
print(f"   model wrist box for white_handle at request #1: [343,318,403,367] contains (377,339): {343 <= 377 < 403 and 318 <= 339 < 367}")
