"""verify_geometry_01b_table_mesh.py -- what surface does the camera actually see where 'the table' is?
Inspect the rendered (visual) living-room table mesh rather than assuming the collision-box top z=0.43676."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import verify_geometry_lib as L

(tv, tf), boxes = L.scene_table()
tri = tv[tf]
n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
area = np.linalg.norm(n, axis=1) / 2
nz = n[:, 2] / np.maximum(2 * area, 1e-30)
zc = tri[:, :, 2].mean(1)
print('faces', len(tf), 'verts', len(tv), 'total area', area.sum())
print('vertex z quantiles', np.round(np.quantile(tv[:, 2], [0, .01, .05, .25, .5, .75, .95, .99, 1]), 5))
# area-weighted histogram of face height for near-horizontal faces, split by normal sign
for sign, name in ((1, 'up-facing (nz>0.95)'), (-1, 'down-facing (nz<-0.95)')):
    m = (nz * sign > 0.95)
    edges = np.arange(0.38, 0.46, 0.002)
    hist, _ = np.histogram(zc[m], bins=edges, weights=area[m])
    print(name, 'total area', round(area[m].sum(), 4))
    for lo, a in zip(edges[:-1], hist):
        if a > 1e-4:
            print(f'   z in [{lo:.3f},{lo + .002:.3f})  area {a:.4f} m2')
# cast rays from the external camera through a grid of pixels; report hit height and normal
scene, row = L.load_scene_by_revision(2)
K, T = L.cam_K_T(scene, 0)
res = {}
print('external camera centre', np.round(L.cam_center(T), 5))
hits = []
for v in (140, 180, 220, 260, 300, 340, 380, 420, 460, 500):
    for u in (20, 100, 180, 256, 330, 410, 490):
        o, d = L.pixel_ray_world(u, v, K, T)
        t, k = L.ray_cast(o, d, tri)
        if k >= 0:
            p = o + t * d
            hits.append((u, v, t, p[0], p[1], p[2], nz[k]))
hits = np.array(hits)
print('ray hits on the visual table mesh (u, v, camera-z, x, y, z, nz):')
for h in hits[::3]:
    print('  ', np.round(h, 4))
print('hit z: min %.5f max %.5f median %.5f; nz min %.4f' % (hits[:, 5].min(), hits[:, 5].max(), np.median(hits[:, 5]), hits[:, 6].min()))
top_z = float(np.median(hits[:, 5]))
# outline of the top surface: for the faces at the top level, xy extent as a function of y
top = (np.abs(zc - top_z) < 5e-4) & (np.abs(nz) > 0.95)
P = tri[top].reshape(-1, 3)
print('top-level faces', int(top.sum()), 'area', round(area[top].sum(), 4), 'xy bbox', np.round([P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max()], 4))
for y0 in np.arange(-0.8, 0.95, 0.1):
    m = np.abs(P[:, 1] - y0) < 0.03
    if m.any():
        print(f'   y~{y0:+.1f}: x range {P[m, 0].min():+.4f} .. {P[m, 0].max():+.4f}')
res['table_top_z_seen_by_external_camera'] = top_z
res['top_level_area_m2'] = float(area[top].sum())
res['hit_z_min_max'] = [float(hits[:, 5].min()), float(hits[:, 5].max())]
res['collision_top_z'] = 0.42492 + 0.01184
L.dump_json(res, L.RES / 'verify_geometry_01b_table_mesh.json')
