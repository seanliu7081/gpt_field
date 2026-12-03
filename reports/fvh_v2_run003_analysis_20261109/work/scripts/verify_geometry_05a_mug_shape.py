"""verify_geometry_05a_mug_shape.py -- shape of the porcelain mug mesh in its body frame: axis, body radius by height,
and where the handle is (needed to say whether a 3-D point is 'on the handle')."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import verify_geometry_lib as L

v, f, corners = L.object_model('porcelain_mug_1')
print('verts', len(v), 'faces', len(f), 'bbox', np.round(v.min(0), 4), np.round(v.max(0), 4))
# axis estimate: the cup body is the bulk of the vertices; use the +x half (the handle is on -x) rim circle fit
top = v[v[:, 2] > v[:, 2].max() - 0.004]
A = np.column_stack((2 * top[:, 0], 2 * top[:, 1], np.ones(len(top))))
sol = np.linalg.lstsq(A, (top[:, :2] ** 2).sum(1), rcond=None)[0]
cx, cy = sol[0], sol[1]; r = np.sqrt(sol[2] + cx * cx + cy * cy)
print('rim circle fit: centre (%.5f, %.5f) radius %.5f  (n=%d, residual rms %.5f)' % (cx, cy, r, len(top), np.sqrt(((np.hypot(top[:, 0] - cx, top[:, 1] - cy) - r) ** 2).mean())))
rad = np.hypot(v[:, 0] - cx, v[:, 1] - cy)
ang = np.degrees(np.arctan2(v[:, 1] - cy, v[:, 0] - cx))
print('radial distance quantiles (all verts) mm', np.round(np.quantile(rad, [0, .5, .9, .95, .99, 1]) * 1000, 1))
# body outer radius by height, using only verts on the +x side (|angle| < 90 deg) where there is no handle
for z0 in np.arange(0.0, 0.115, 0.01):
    m = (np.abs(v[:, 2] - z0 - 0.005) < 0.005)
    plus = m & (np.abs(ang) < 90)
    minus = m & (np.abs(ang) > 150)
    print(f'  z {z0*1000:5.0f}-{z0*1000+10:3.0f} mm: body outer radius (+x half) {rad[plus].max()*1000 if plus.any() else float("nan"):6.1f} mm; '
          f'max radius within 30 deg of -x {rad[minus].max()*1000 if minus.any() else float("nan"):6.1f} mm; n={int(m.sum())}')
body_r_max = rad[np.abs(ang) < 90].max()
handle = rad > body_r_max + 0.002
print('body max outer radius (+x half) mm', round(body_r_max * 1000, 2))
print('handle verts (radius > body max + 2 mm):', int(handle.sum()), 'radial range mm', np.round([rad[handle].min() * 1000, rad[handle].max() * 1000], 1),
      'z range mm', np.round([v[handle, 2].min() * 1000, v[handle, 2].max() * 1000], 1), 'angle range deg (about -x = 180)', np.round([np.abs(ang[handle]).min(), np.abs(ang[handle]).max()], 1),
      'y range mm', np.round([v[handle, 1].min() * 1000, v[handle, 1].max() * 1000], 1))
L.dump_json({'axis_xy_body': [cx, cy], 'rim_radius': r, 'body_outer_radius_max': body_r_max, 'handle_vertex_count': int(handle.sum()),
             'handle_radial_range': [rad[handle].min(), rad[handle].max()], 'handle_z_range_body': [v[handle, 2].min(), v[handle, 2].max()],
             'handle_y_range_body': [v[handle, 1].min(), v[handle, 1].max()]}, L.RES / 'verify_geometry_05a_mug_shape.json')
