"""Shared helpers for the geometry_truth analysis of V2 run 003 (read-only on the run).

Everything here is plain numpy arithmetic on saved arrays plus the hash-pinned
harness source (robot_geometry.py / robodojo_direct_sim.py) imported from
source_at_launch.  No simulator, no model, no GPU.
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

RUN = Path('/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003')
VIS = RUN / 'trial/foundation_vision_harness_V2/vision'
SRC = RUN / 'source_at_launch/src'
SCRATCH = Path('/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003')
FIG = SCRATCH / 'figures'
RES = SCRATCH / 'results'
LIBERO_ASSETS = Path('/workspace/heading_flow_pub/third_party/LIBERO/libero/libero/assets')
ROBOT_XML = Path('/venv/fm_dno/lib/python3.10/site-packages/robosuite/models/assets/robots/panda/robot.xml')
GRIPPER_XML = Path('/venv/fm_dno/lib/python3.10/site-packages/robosuite/models/assets/grippers/panda_gripper.xml')

for d in (FIG, RES):
    d.mkdir(parents=True, exist_ok=True)
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

TABLE_TOP_Z = 0.43676          # living_room_table top box: z=0.42492+0.01184 (scene XML); truth low_z 0.4368
# Table-top rectangle in world (derived in table_region() from the scene XML boxes).

# snapshot revision -> frame id (from snapshots.jsonl / file names)
REV_FRAME = {1: 0, 2: 0, 3: 3, 4: 4, 5: 5, 6: 6, 7: 16, 8: 26, 9: 36, 10: 46, 11: 46, 12: 46,
             13: 47, 14: 49, 15: 49, 16: 49, 17: 59, 18: 60}


def snapshots():
    return [json.loads(l) for l in (VIS / 'snapshots.jsonl').read_text().splitlines()]


def load_scene(rev: int):
    frame = REV_FRAME[rev]
    return np.load(VIS / f'scene_{rev:06d}_frame_{frame:06d}.npz', allow_pickle=False)


def snapshot_for_rev(rev: int):
    return snapshots()[rev - 1]


# ----------------------------------------------------------------------------- cameras
def camera(scene, i):
    return scene[f'camera_{i}_intrinsics'], scene[f'camera_{i}_world_to_camera']


def project(points, K, T):
    """World points -> (uv, camera z).  Same convention as foundation_vision.geometry._project."""
    points = np.asarray(points, float)
    cam = points @ T[:3, :3].T + T[:3, 3]
    z = cam[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        h = cam @ K.T
        uv = h[:, :2] / z[:, None]
    return uv, z


def unproject(uv, depth_z, K, T):
    """Pixel (u,v) + camera-z depth -> world point.  Same as grounding._lift."""
    uv = np.asarray(uv, float).reshape(-1, 2)
    rays = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(K).T
    cam = rays * np.asarray(depth_z, float).reshape(-1, 1)
    return (cam - T[:3, 3]) @ T[:3, :3]


def camera_center(T):
    return -T[:3, :3].T @ T[:3, 3]


def pixel_ray_dirs(K, T, shape):
    """Unit world-space ray directions for every pixel centre, plus the cos(angle to optical axis)."""
    h, w = shape
    vv, uu = np.mgrid[0:h, 0:w]
    pix = np.column_stack((uu.ravel(), vv.ravel(), np.ones(h * w)))
    cam_dirs = pix @ np.linalg.inv(K).T          # z = 1 in camera frame
    world_dirs = cam_dirs @ T[:3, :3]            # R^T d
    norms = np.linalg.norm(world_dirs, axis=1)
    return (world_dirs / norms[:, None]).reshape(h, w, 3), (1. / norms).reshape(h, w)


def plane_depth(K, T, shape, z0):
    """Analytic camera-z depth of the horizontal plane z=z0 for each pixel (nan where ray does not hit in front)."""
    dirs, cos = pixel_ray_dirs(K, T, shape)
    c = camera_center(T)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (z0 - c[2]) / dirs[..., 2]           # range along unit ray
    hit = np.isfinite(t) & (t > 0)
    depth = np.where(hit, t * cos, np.nan)       # camera z = range * cos
    world = c[None, None, :] + dirs * t[..., None]
    return depth, world, hit


def range_to_z(K, uv, rng):
    """Convert Euclidean range along the pixel ray to camera z."""
    rays = np.column_stack((np.asarray(uv, float).reshape(-1, 2), np.ones(len(np.atleast_2d(uv))))) @ np.linalg.inv(K).T
    return np.asarray(rng, float) / np.linalg.norm(rays, axis=1)


# ----------------------------------------------------------------------------- truth layout
BDDL_OBJECTS = ['tomato_sauce_obstacle_1', 'porcelain_mug_1', 'red_coffee_mug_1', 'white_yellow_mug_1', 'plate_1', 'plate_2']
ASSET = {
    'tomato_sauce_obstacle_1': ('stable_hope_objects/tomato_sauce', 'tomato_sauce.xml'),
    'porcelain_mug_1': ('turbosquid_objects/porcelain_mug', 'porcelain_mug.xml'),
    'red_coffee_mug_1': ('turbosquid_objects/red_coffee_mug', 'red_coffee_mug.xml'),
    'white_yellow_mug_1': ('turbosquid_objects/white_yellow_mug', 'white_yellow_mug.xml'),
    'plate_1': ('stable_scanned_objects/plate', 'plate.xml'),
    'plate_2': ('stable_scanned_objects/plate', 'plate.xml'),
}
TRUTH_TERMINAL_ORIGIN = {  # trial/truth_terminal.json atoms[*].numbers.origin
    'porcelain_mug_1': np.array([-0.0875, -0.1559, 0.4344]),
    'white_yellow_mug_1': np.array([-0.0276, 0.0779, 0.4369]),
}


def quat_matrix(wxyz):
    w, x, y, z = np.asarray(wxyz, float) / np.linalg.norm(wxyz)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def initial_state_objects():
    """Decode inputs/initial_state_override_initial_state.npy: [time, qpos(9 robot + 6x7 objects), qvel(45)]."""
    st = np.load(RUN / 'inputs/initial_state_override_initial_state.npy', allow_pickle=False)
    assert st.shape == (97,), st.shape
    robot_q = st[1:8]
    fingers = st[8:10]
    out = {}
    for k, name in enumerate(BDDL_OBJECTS):
        base = 10 + 7 * k
        out[name] = {'pos': st[base:base + 3].copy(), 'quat_wxyz': st[base + 3:base + 7].copy()}
    return robot_q, fingers, out


def read_msh(path, scale=1.0):
    data = Path(path).read_bytes()
    nv, nn, nt, nf = struct.unpack_from('<4i', data, 0)
    off = 16
    v = np.frombuffer(data, dtype='<f4', count=3 * nv, offset=off).reshape(-1, 3).astype(float) * scale
    off += 12 * nv + 12 * nn + 8 * nt
    f = np.frombuffer(data, dtype='<i4', count=3 * nf, offset=off).reshape(-1, 3).astype(np.int64)
    return v, f


def object_asset(name):
    """Visual mesh (vertices, faces) in the object body frame + collision boxes (corners in body frame)."""
    rel, xml = ASSET[name]
    root = ET.parse(LIBERO_ASSETS / rel / xml).getroot()
    mesh = root.find('./asset/mesh')
    scale = float(mesh.get('scale', '1 1 1').split()[0])
    v, f = read_msh(LIBERO_ASSETS / rel / mesh.get('file'), scale)
    corners = []
    for geom in root.iter('geom'):
        if geom.get('type') == 'box':
            pos = np.array(geom.get('pos').split(), float)
            R = quat_matrix(np.array(geom.get('quat', '1 0 0 0').split(), float))
            size = np.array(geom.get('size').split(), float)
            local = np.array([[sx, sy, sz] for sx in (-size[0], size[0]) for sy in (-size[1], size[1]) for sz in (-size[2], size[2])])
            corners.append(local @ R.T + pos)
    return v, f, np.concatenate(corners)


def truth_layout():
    """World pose of each object: xy from the initial state (objects did not move; mugs verified against
    truth_terminal), z from resting the collision geometry on the table top (mugs: truth_terminal origin)."""
    robot_q, fingers, init = initial_state_objects()
    layout = {}
    for name in BDDL_OBJECTS:
        v, f, corners = object_asset(name)
        R = quat_matrix(init[name]['quat_wxyz'])
        rest_z = TABLE_TOP_Z - (corners @ R.T)[:, 2].min()
        pos = init[name]['pos'].copy()
        pos[2] = rest_z
        source = 'initial_state_xy + collision_geometry_rest_on_table_z'
        if name in TRUTH_TERMINAL_ORIGIN:
            pos_truth = TRUTH_TERMINAL_ORIGIN[name]
            source = f'truth_terminal origin (rest-z model predicted {rest_z:.4f})'
            pos = pos_truth.copy()
        world_v = v @ R.T + pos
        layout[name] = {'pos': pos, 'R': R, 'quat_wxyz': init[name]['quat_wxyz'], 'verts_world': world_v,
                        'faces': f, 'verts_body': v, 'collision_corners_world': corners @ R.T + pos,
                        'z_source': source, 'initial_pos': init[name]['pos'].copy()}
    return layout


def table_region():
    """Table top rectangle (world x range, y range) from the scene XML collision box of living_room_table_col.
    Box pos (-0.19761, 0, 0.42492) quat (0.70711,0,0.70711,0) size (0.01184, 0.44432, 0.67171) in a body with
    pos (-0.25, 0.25, 0) quat (0.707,0,0,0.707)."""
    body_T = np.eye(4)
    body_T[:3, :3] = quat_matrix([0.707, 0, 0, 0.707])
    body_T[:3, 3] = [-0.25, 0.25, 0]
    pos = np.array([-0.19761, 0.0, 0.42492])
    R = quat_matrix([0.70711, 0, 0.70711, 0])
    size = np.array([0.01184, 0.44432, 0.67171])
    local = np.array([[sx, sy, sz] for sx in (-size[0], size[0]) for sy in (-size[1], size[1]) for sz in (-size[2], size[2])])
    world = (local @ R.T + pos) @ body_T[:3, :3].T + body_T[:3, 3]
    return (world[:, 0].min(), world[:, 0].max()), (world[:, 1].min(), world[:, 1].max()), world[:, 2].max()


# ----------------------------------------------------------------------------- rasterizer
def rasterize_depth(verts_world, faces, K, T, shape, zbuf=None, near=1e-3):
    """Painter-free z-buffer rasterization of triangles (camera-z depth).  Pure numpy, per-triangle loop."""
    h, w = shape
    if zbuf is None:
        zbuf = np.full((h, w), np.inf)
    cam = verts_world @ T[:3, :3].T + T[:3, 3]
    z = cam[:, 2]
    uv = (cam @ K.T)
    uv = uv[:, :2] / np.where(np.abs(z)[:, None] < 1e-12, 1e-12, z[:, None])
    tri_uv = uv[faces]                       # (M,3,2)
    tri_z = z[faces]
    ok = (tri_z > near).all(axis=1)
    umin = np.floor(tri_uv[:, :, 0].min(1)).astype(int); umax = np.ceil(tri_uv[:, :, 0].max(1)).astype(int)
    vmin = np.floor(tri_uv[:, :, 1].min(1)).astype(int); vmax = np.ceil(tri_uv[:, :, 1].max(1)).astype(int)
    ok &= (umax >= 0) & (umin <= w - 1) & (vmax >= 0) & (vmin <= h - 1)
    inv_z = 1.0 / tri_z
    for m in np.flatnonzero(ok):
        u0, u1 = max(umin[m], 0), min(umax[m], w - 1)
        v0, v1 = max(vmin[m], 0), min(vmax[m], h - 1)
        if u1 < u0 or v1 < v0:
            continue
        (ax, ay), (bx, by), (cx, cy) = tri_uv[m]
        det = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(det) < 1e-12:
            continue
        us = np.arange(u0, u1 + 1)[None, :] + 0.0
        vs = np.arange(v0, v1 + 1)[:, None] + 0.0
        l1 = ((bx - us) * (cy - vs) - (cx - us) * (by - vs)) / det
        l2 = ((cx - us) * (ay - vs) - (ax - us) * (cy - vs)) / det
        l3 = 1 - l1 - l2
        inside = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
        if not inside.any():
            continue
        zi = 1.0 / (l1 * inv_z[m, 0] + l2 * inv_z[m, 1] + l3 * inv_z[m, 2])
        sub = zbuf[v0:v1 + 1, u0:u1 + 1]
        upd = inside & (zi < sub) & (zi > near)
        sub[upd] = zi[upd]
    return zbuf


def ray_triangles(origin, direction, verts, faces):
    """Moller-Trumbore: smallest positive range t along one ray through a triangle soup (inf if none)."""
    v0 = verts[faces[:, 0]]; e1 = verts[faces[:, 1]] - v0; e2 = verts[faces[:, 2]] - v0
    p = np.cross(direction, e2)
    det = (e1 * p).sum(1)
    good = np.abs(det) > 1e-14
    inv = np.where(good, 1.0 / np.where(good, det, 1), 0)
    s = origin - v0
    u = (s * p).sum(1) * inv
    q = np.cross(s, e1)
    v = (q * direction).sum(1) * inv
    t = (e2 * q).sum(1) * inv
    hit = good & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 1e-6)
    return t[hit].min() if hit.any() else np.inf


# ----------------------------------------------------------------------------- robot FK (harness code)
def robot_model():
    from gpt_field.robodojo_direct_sim import PandaKinematics
    from gpt_field.foundation_harness.robot_geometry import RobotCollisionModel
    kin = PandaKinematics.from_xml(robot_xml=ROBOT_XML, gripper_xml=GRIPPER_XML)
    return kin, RobotCollisionModel(kin, include_visual=True), RobotCollisionModel(kin, include_visual=False)


def robot_shapes(model, kin, state8, joints):
    state8 = np.asarray(state8, float); joints = np.asarray(joints, float)
    bound = kin.bind(state8, joints)
    return model.shapes(bound, joints, state8[6:8]), bound


def hull_polygon_mask(shape_obj, K, T, img_shape):
    """Convex image polygon of a shape's hull vertices (same construction as scene.py:_ray_evidence)."""
    import cv2
    verts = shape_obj.surface_points() @ T[:3, :3].T + T[:3, 3]
    vis = verts[verts[:, 2] > 1e-5]
    if len(vis) < 3:
        return None
    proj = vis @ K.T
    poly = cv2.convexHull(np.float32(proj[:, :2] / proj[:, 2:3]))
    mask = np.zeros(img_shape, np.uint8)
    cv2.fillConvexPoly(mask, np.int32(np.rint(np.clip(poly, -100000, 100000))), 1)
    return mask.astype(bool)


def robot_depth_map(shapes, K, T, img_shape):
    """Hull-entry camera-z depth per pixel (min over shapes) and the union silhouette.  Mirrors the harness
    frontmost-ray construction but evaluates every pixel centre instead of only sampled scene points."""
    h, w = img_shape
    origin = camera_center(T)
    dirs, cos = pixel_ray_dirs(K, T, img_shape)
    entry_range = np.full((h, w), np.inf)
    owner = np.full((h, w), -1, int)
    silhouette = np.zeros((h, w), bool)
    for si, s in enumerate(shapes):
        if s.contains(origin[None], 1e-7)[0]:
            continue
        mask = hull_polygon_mask(s, K, T, img_shape)
        if mask is None:
            continue
        silhouette |= mask
        rows, cols = np.nonzero(mask)
        pts = origin[None, :] + dirs[rows, cols] * 10.0   # far point along each ray; entry distance is independent of it
        for b in range(0, len(rows), 4096):
            r, c = rows[b:b + 4096], cols[b:b + 4096]
            d = s.ray_entry_distances(origin, pts[b:b + 4096])
            better = d < entry_range[r, c]
            entry_range[r[better], c[better]] = d[better]
            owner[r[better], c[better]] = si
    depth = np.where(np.isfinite(entry_range), entry_range * cos, np.nan)
    return depth, entry_range, owner, silhouette


# ----------------------------------------------------------------------------- scene point provenance
def source_pixel_tables(scene):
    """For each view, (rows, cols) of valid depth pixels in the order used by foundation_vision.geometry._make_view."""
    tables = {}
    for i, name in ((0, 'external'), (1, 'wrist')):
        d = scene[f'camera_{i}_depth_m']
        valid = np.isfinite(d) & (d > 0)
        rows, cols = np.nonzero(valid)
        tables[name] = (rows, cols, int(valid.sum()))
    return tables


def source_pixels(scene, indices, slices):
    """Map point_source_indices -> (view ordinal, row, col); view ordinal 0 external, 1 wrist; -1 for memory (-1)."""
    tables = source_pixel_tables(scene)
    view = np.full(len(indices), -1, int); rows = np.full(len(indices), -1, int); cols = np.full(len(indices), -1, int)
    for ordinal, name in ((0, 'external'), (1, 'wrist')):
        lo, hi = slices[name]
        sel = (indices >= lo) & (indices < hi)
        r, c, n = tables[name]
        assert n == hi - lo, (name, n, hi - lo)
        view[sel] = ordinal; rows[sel] = r[indices[sel] - lo]; cols[sel] = c[indices[sel] - lo]
    return view, rows, cols


def unpack_mask(scene, key, shape=(512, 512)):
    return np.unpackbits(scene[key])[:shape[0] * shape[1]].reshape(shape).astype(bool)


def jdump(obj, path):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        return o
    Path(path).write_text(json.dumps(conv(obj), indent=1, allow_nan=True))
