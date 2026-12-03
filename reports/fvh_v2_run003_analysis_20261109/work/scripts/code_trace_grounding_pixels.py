#!/usr/bin/env python
"""code_trace: reproduce the step-1 grounding rejection and check pixel/raster conventions.

grounding.py _lift (69-122): depth at the selected pixel, lift with K^-1 and world_to_camera,
then for each independent other view _sample() (foundation_vision/geometry.py:121-133):
difference = z - depth_other; tolerance = .02 + .02*max(|z|,|depth|) (geometry.py:97-98,
GeometryConfig 32-33); 'front' (difference < -tolerance) -> contact_depth_crossview_conflict (108).
Pixel convention: the model receives view.external_rgb_upright (client.py:283-287), the NPZ stores
camera.rgb = the same upright array (bridge.py:76-89, scene.py:513-515).  StepView mirrors the
transport PNG horizontally once ([:, ::-1], contact_skills.py:283).
"""
import base64, glob, io, json
import numpy as np
from PIL import Image

RUN = '/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003'
VIS = f'{RUN}/trial/foundation_vision_harness_V2/vision'
z = np.load(f'{VIS}/scene_000002_frame_000000.npz', allow_pickle=False)   # source scene bound at step 1 (events: source_frame_id 0, revision 2)

def pixel_index(pixel, shape):
    h, w = shape
    assert 0 <= pixel[0] <= w - 1 and 0 <= pixel[1] <= h - 1
    col, row = np.floor(np.asarray(pixel) + .5).astype(int)
    return row, col

K0, W0, D0 = z['camera_0_intrinsics'], z['camera_0_world_to_camera'], z['camera_0_depth_m']
K1, W1, D1 = z['camera_1_intrinsics'], z['camera_1_world_to_camera'], z['camera_1_depth_m']
assert D0.shape == z['camera_0_rgb'].shape[:2], 'depth raster resolution equals RGB (no resize affine needed)'
pixel = np.array([174., 263.])
r, c = pixel_index(pixel, D0.shape)
depth = float(D0[r, c])
ray = np.linalg.solve(K0, np.r_[pixel, 1.])
point = (ray * depth - W0[:3, 3]) @ W0[:3, :3]          # grounding.py:100-101
print(f'source pixel [174,263] -> row {r} col {c}; external DA3 depth {depth:.6f} m (Codex 0.812775); lifted world point {point.round(5).tolist()}')
cam1 = point @ W1[:3, :3].T + W1[:3, 3]                  # geometry.py:78 (camera = world @ R.T + t)
uv1 = (cam1 @ K1.T)[:2] / cam1[2]
r1, c1 = pixel_index(uv1, D1.shape)
d1 = float(D1[r1, c1])
diff = cam1[2] - d1
tol = .02 + .02 * max(abs(cam1[2]), abs(d1))
print(f'wrist reprojection uv={uv1.round(3).tolist()} (row {r1}, col {c1}); predicted camera z {cam1[2]:.5f} m; wrist DA3 depth {d1:.5f} m')
print(f'difference z-depth = {diff*1000:+.2f} mm; tolerance = 0.02 + 0.02*max(|z|,|d|) = {tol*1000:.2f} mm -> '
      f"{'front (point lies >tol nearer than the wrist surface) => contact_depth_crossview_conflict' if diff < -tol else 'no conflict'}  (Codex: -44.21 mm vs 26.15 mm)")
c0 = -W0[:3, :3].T @ W0[:3, 3]; c1c = -W1[:3, :3].T @ W1[:3, 3]
print(f'camera centres: external {c0.round(4).tolist()}, wrist {c1c.round(4).tolist()}, baseline {np.linalg.norm(c0-c1c):.3f} m > min_baseline .001 -> views independent (geometry.py:136-137)')
print(f'external camera centre from NPZ matches geometry metadata agentview position [0.6066,0,0.96]: {np.allclose(c0,[0.6065773716836134,0.,0.96],atol=1e-6)}')

# ---------------------------------------------------------------- request PNG vs NPZ raster
req = json.load(open(sorted(glob.glob(f'{RUN}/trial/requests/000001-*.request.json'))[0]))
content = req['payload']['input'][-1]['content']
imgs = [c for c in content if c.get('type') == 'input_image']
labels = [c['text'] for c in content if c.get('type') == 'input_text'][1:]
for label, item, key in zip(labels, imgs, ('camera_0_rgb', 'camera_1_rgb')):
    b64 = item['image_url'].split(',', 1)[1]
    arr = np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert('RGB'))
    same = np.array_equal(arr, z[key]); mirrored = np.array_equal(arr[:, ::-1], z[key])
    print(f"request #1 '{label}': PNG shape {arr.shape}; identical to NPZ {key}: {same}; identical to horizontally mirrored NPZ: {mirrored}")

# ---------------------------------------------------------------- truth origins projected with NPZ K/T (frame 0 == terminal: objects never moved)
truth = json.load(open(f'{RUN}/trial/truth_terminal.json'))
origins = {a['atom'][1]: np.asarray(a['numbers']['origin'], float) for a in truth['atoms']}
boxes = {'porcelain_mug_1 (model id white_mug, external box)': [85, 223, 191, 326],
         'white_yellow_mug_1 (model id yellow_white_mug, external box)': [263, 250, 377, 353]}
for (name, box), key in zip(boxes.items(), ('porcelain_mug_1', 'white_yellow_mug_1')):
    o = origins[key]
    for dz, tag in ((0., 'origin'), (0.053, 'origin+53mm (mid height)')):
        p = o + np.array([0, 0, dz])
        cam = p @ W0[:3, :3].T + W0[:3, 3]; uv = (cam @ K0.T)[:2] / cam[2]
        inside = box[0] <= uv[0] < box[2] and box[1] <= uv[1] < box[3]
        mirrored_inside = box[0] <= 511 - uv[0] < box[2] and box[1] <= uv[1] < box[3]
        print(f"truth {key} {tag} {p.round(4).tolist()} -> external uv {uv.round(1).tolist()} (z {cam[2]:.3f} m>0): inside model box {box}: {inside}; "
              f"if raster were mirrored (u->511-u): {mirrored_inside}")
# evaluator contact monitor summary for the 'predicted vs physical' distinction
st = json.load(open(f'{RUN}/trial/terminal_evaluator_status.json'))['collision']['counts']
print(f"evaluator contact monitor: forbidden_contact_points={st['forbidden_contact_points']}, points_robot_scene={st['points_robot_scene']}, "
      f"points_robot_object={st['points_robot_object']}, checks={st['checks']} (terminal_evaluator_status.json)")
