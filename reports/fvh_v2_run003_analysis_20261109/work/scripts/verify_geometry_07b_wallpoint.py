"""verify_geometry_07b_wallpoint.py -- what is at external pixel (299,50) in frame 46 (the step-46 link2 blocker)?"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
sys.path.insert(0, str(Path(__file__).parent))
import verify_geometry_lib as L

meta = json.loads((L.RES / 'verify_geometry_03_truth_maps.json').read_text())
BODIES = meta['robot_bodies']; BG = meta['background']
scene, row = L.load_scene_by_revision(10)
K, T = L.cam_K_T(scene, 0)
d = scene['camera_0_depth_m'].astype(float); rgb = scene['camera_0_rgb']
t = np.load(L.RES / 'verify_geometry_truth_rev10_cam0.npz'); lab = t['lab']; zt = t['z']
rob = (lab >= 20) & (lab < 40)
dist = ndimage.distance_transform_edt(~rob)
out = {}
print('row | col: label(R=robot body idx, T=table, O=object, B=background idx) / true depth / DA3 / rgb.r')
for r in range(46, 58, 1):
    line = []
    for c in range(292, 308, 1):
        l = lab[r, c]
        tag = ('R%d' % (l - 20)) if 20 <= l < 40 else ('T' if l == 10 else ('O%d' % l if 0 <= l < 10 else 'B%d' % (l - 40)))
        line.append(f'{tag:>3s}/{zt[r, c]:.2f}/{d[r, c]:.2f}/{int(rgb[r, c, 0]):3d}')
    print(r, ' '.join(line))
print('robot bodies', list(enumerate(BODIES)))
print('background', list(enumerate(BG)))
pix = [(299, 50), (300, 54), (301, 56), (302, 52), (302, 50), (303, 49)]
recs = []
robot = L.RobotTruth()
parts, frames = robot.pose(np.array(row['evidence']['captured_joints']), np.array(row['evidence']['captured_state8'])[6:8])
alltri = np.concatenate([p[2] for p in parts]); owner = np.concatenate([[p[0]] * len(p[2]) for p in parts])
for c, r in pix:
    P = L.pixel_to_world(float(c), float(r), d[r, c], K, T)
    dd, cp, ti = L.closest_on_triangles(P[None], alltri)
    # depth of the nearest robot pixel's surface
    rr, cc = np.nonzero(rob)
    k = np.argmin((rr - r) ** 2 + (cc - c) ** 2)
    rec = {'pixel_uv': [c, r], 'truth_label': 'background:' + BG[lab[r, c] - 40] if lab[r, c] >= 40 else int(lab[r, c]), 'truth_depth_m': float(zt[r, c]), 'da3_m': float(d[r, c]),
           'da3_minus_truth_mm': float((d[r, c] - zt[r, c]) * 1000), 'rgb': rgb[r, c].tolist(), 'pixel_distance_to_robot_silhouette_px': float(dist[r, c]),
           'nearest_robot_pixel_uv': [int(cc[k]), int(rr[k])], 'nearest_robot_pixel_body': BODIES[lab[rr[k], cc[k]] - 20], 'nearest_robot_pixel_true_depth_m': float(zt[rr[k], cc[k]]),
           'nearest_robot_pixel_da3_m': float(d[rr[k], cc[k]]), 'lifted_world': P, 'lifted_point_distance_to_robot_visual_mesh_mm': float(dd[0] * 1000), 'closest_robot_body': str(owner[ti[0]])}
    recs.append(rec)
    print(rec['pixel_uv'], rec['truth_label'], 'true %.3f DA3 %.3f' % (rec['truth_depth_m'], rec['da3_m']), 'rgb', rec['rgb'], 'dist to robot sil %.1f px' % rec['pixel_distance_to_robot_silhouette_px'],
          '| nearest robot px', rec['nearest_robot_pixel_uv'], rec['nearest_robot_pixel_body'], 'true %.3f DA3 %.3f' % (rec['nearest_robot_pixel_true_depth_m'], rec['nearest_robot_pixel_da3_m']),
          '| lifted pt', np.round(P, 4), 'is %.1f mm from robot visual mesh (%s)' % (rec['lifted_point_distance_to_robot_visual_mesh_mm'], rec['closest_robot_body']))
out['points'] = recs
# DA3 on background pixels in general (frame 46, external): how wrong, and how does it depend on distance to the robot silhouette?
bgm = (lab >= 40) & np.isfinite(d)
e = (d - zt)[bgm]
out['background_all'] = {'n': int(bgm.sum()), 'true_depth_median_m': float(np.median(zt[bgm])), 'da3_median_m': float(np.median(d[bgm])), **L.quantiles_mm(e)}
print('all background pixels: n', int(bgm.sum()), 'true median %.2f m, DA3 median %.2f m, DA3-true quantiles mm' % (np.median(zt[bgm]), np.median(d[bgm])), {k: round(v) for k, v in L.quantiles_mm(e).items()})
# crop figure: RGB crop x 8 with truth robot-silhouette edge and the six pixels marked
r0, r1, c0, c1 = 30, 75, 270, 330
crop = np.array(Image.fromarray(rgb[r0:r1, c0:c1]).resize(((c1 - c0) * 12, (r1 - r0) * 12), Image.NEAREST))
edge = rob ^ ndimage.binary_erosion(rob)
for r, c in zip(*np.nonzero(edge[r0:r1, c0:c1])):
    crop[r * 12 + 5:r * 12 + 7, c * 12:c * 12 + 12] = (255, 0, 255)
for c, r in pix:
    y, x = (r - r0) * 12, (c - c0) * 12
    crop[y:y + 12, x:x + 2] = (0, 255, 0); crop[y:y + 12, x + 10:x + 12] = (0, 255, 0); crop[y:y + 2, x:x + 12] = (0, 255, 0); crop[y + 10:y + 12, x:x + 12] = (0, 255, 0)
Image.fromarray(crop).save(L.FIG / 'verify_geometry_step46_wall_pixels_crop.png')
L.dump_json(out, L.RES / 'verify_geometry_07b_wallpoint.json')
