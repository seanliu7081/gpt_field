"""verify_geometry_lib.py -- independent re-implementation used by the adversarial verifier (w2).

Nothing here imports the analyst's geometry_truth_common.py or the harness source.  Pure numpy:
  * camera model (world_to_camera, +Z forward, cam = world @ R.T + t, pixel centres at integer (col,row))
  * mesh readers: MuJoCo legacy .msh, Wavefront .obj, binary/ascii .stl
  * MJCF body-tree forward kinematics for the robosuite Panda + PandaGripper (visual geoms, group 1)
  * z-buffer rasteriser (plane/ray depth at pixel centres, near-plane clipping, per-triangle labels)
  * Moller-Trumbore ray casting and exact point-to-triangle distance
Read-only on the run directory.
"""
from __future__ import annotations

import json
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

RUN = Path('/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003')
VIS = RUN / 'trial/foundation_vision_harness_V2/vision'
SCR = Path('/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003')
RES = SCR / 'results'
FIG = SCR / 'figures'
LIBERO_ASSETS = Path('/workspace/heading_flow_pub/third_party/LIBERO/libero/libero/assets')
SHAPE = (512, 512)

# BDDL (:objects ...) order, inputs/task_bddl_override_custom_task.bddl lines 69-75
OBJECTS = ['tomato_sauce_obstacle_1', 'porcelain_mug_1', 'red_coffee_mug_1', 'white_yellow_mug_1', 'plate_1', 'plate_2']
OBJECT_XML = {
    'tomato_sauce_obstacle_1': 'stable_hope_objects/tomato_sauce/tomato_sauce.xml',
    'porcelain_mug_1': 'turbosquid_objects/porcelain_mug/porcelain_mug.xml',
    'red_coffee_mug_1': 'turbosquid_objects/red_coffee_mug/red_coffee_mug.xml',
    'white_yellow_mug_1': 'turbosquid_objects/white_yellow_mug/white_yellow_mug.xml',
    'plate_1': 'stable_scanned_objects/plate/plate.xml',
    'plate_2': 'stable_scanned_objects/plate/plate.xml',
}


# --------------------------------------------------------------------------------------------- run data
def snapshot_rows():
    return [json.loads(line) for line in (VIS / 'snapshots.jsonl').read_text().splitlines() if line.strip()]


def load_scene_by_revision(rev):
    row = snapshot_rows()[rev - 1]
    assert row['evidence']['revision'] == rev, (row['evidence']['revision'], rev)
    return np.load(VIS / row['arrays'], allow_pickle=False), row


def unpack_bits(bits, shape=SHAPE):
    return np.unpackbits(np.asarray(bits, np.uint8))[: shape[0] * shape[1]].reshape(shape).astype(bool)


# --------------------------------------------------------------------------------------------- rotations
def quat_to_mat(q):
    """MuJoCo (w, x, y, z) quaternion -> 3x3 rotation matrix (normalised first)."""
    q = np.asarray(q, float)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z]])


def make_T(quat=(1, 0, 0, 0), pos=(0, 0, 0)):
    T = np.eye(4)
    T[:3, :3] = quat_to_mat(quat)
    T[:3, 3] = np.asarray(pos, float)
    return T


def axis_angle_T(axis, angle):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    T = np.eye(4)
    T[:3, :3] = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
    return T


def apply_T(T, pts):
    return np.asarray(pts, float) @ T[:3, :3].T + T[:3, 3]


def _floats(text):
    return np.array(text.split(), float)


# --------------------------------------------------------------------------------------------- camera
def cam_K_T(scene, i):
    K = np.asarray(scene[f'camera_{i}_intrinsics'], float)
    T = np.asarray(scene[f'camera_{i}_world_to_camera'], float)
    assert abs(K[0, 1]) < 1e-12 and abs(K[1, 0]) < 1e-12 and np.allclose(K[2], [0, 0, 1])
    return K, T


def cam_center(T):
    return -T[:3, :3].T @ T[:3, 3]


def world_to_pixel(P, K, T):
    """world (N,3) -> (u, v, camera z).  u = column coordinate, v = row coordinate."""
    c = np.asarray(P, float).reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]
    z = c[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        u = K[0, 0] * c[:, 0] / z + K[0, 2]
        v = K[1, 1] * c[:, 1] / z + K[1, 2]
    return u, v, z


def pixel_to_world(u, v, z, K, T):
    """pixel (u=col, v=row) + camera-z depth -> world point(s)."""
    u = np.asarray(u, float); v = np.asarray(v, float); z = np.asarray(z, float)
    c = np.stack(((u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z), axis=-1)
    return (c - T[:3, 3]) @ T[:3, :3]


def pixel_ray_world(u, v, K, T):
    """Ray origin and (non-normalised, camera-z = 1) world direction of pixel(s) (u, v)."""
    u = np.asarray(u, float); v = np.asarray(v, float)
    d_cam = np.stack(((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)), axis=-1)
    return cam_center(T), d_cam @ T[:3, :3]


def ray_norm(u, v, K):
    """|K^-1 [u, v, 1]| : multiply a camera-z error by this to get the along-ray (Euclidean) error."""
    u = np.asarray(u, float); v = np.asarray(v, float)
    return np.sqrt(((u - K[0, 2]) / K[0, 0]) ** 2 + ((v - K[1, 2]) / K[1, 1]) ** 2 + 1.0)


def plane_z_depth(K, T, z0, shape=SHAPE):
    """camera-z depth of the horizontal world plane z = z0 at every pixel centre, and the world hit point."""
    h, w = shape
    vv, uu = np.mgrid[0:h, 0:w].astype(float)
    o, d = pixel_ray_world(uu, vv, K, T)          # d has camera-z = 1, so the ray parameter IS camera z
    with np.errstate(divide='ignore', invalid='ignore'):
        s = (z0 - o[2]) / d[..., 2]
    s = np.where(np.isfinite(s) & (s > 0), s, np.nan)
    return s, o + d * s[..., None]


# --------------------------------------------------------------------------------------------- meshes
def read_msh(path):
    """MuJoCo legacy binary .msh: int32 nvertex, nnormal, ntexcoord, nface; float32 v, n, t; int32 faces."""
    raw = Path(path).read_bytes()
    nv, nn, nt, nf = struct.unpack_from('<4i', raw, 0)
    expect = 16 + 12 * nv + 12 * nn + 8 * nt + 12 * nf
    assert len(raw) == expect, (path, len(raw), expect, nv, nn, nt, nf)
    v = np.frombuffer(raw, '<f4', 3 * nv, 16).reshape(-1, 3).astype(float)
    f = np.frombuffer(raw, '<i4', 3 * nf, 16 + 12 * nv + 12 * nn + 8 * nt).reshape(-1, 3).astype(np.int64)
    assert f.min() >= 0 and f.max() < nv
    return v, f


def read_obj(path):
    verts, faces = [], []
    for line in Path(path).read_text(errors='replace').splitlines():
        if line.startswith('v '):
            p = line.split()
            verts.append((float(p[1]), float(p[2]), float(p[3])))
        elif line.startswith('f '):
            idx = []
            for tok in line.split()[1:]:
                k = int(tok.split('/')[0])
                idx.append(k - 1 if k > 0 else len(verts) + k)
            for j in range(1, len(idx) - 1):
                faces.append((idx[0], idx[j], idx[j + 1]))
    v = np.array(verts, float).reshape(-1, 3)
    f = np.array(faces, np.int64).reshape(-1, 3)
    assert len(v) and len(f) and f.min() >= 0 and f.max() < len(v), path
    return v, f


def read_stl(path):
    raw = Path(path).read_bytes()
    n = struct.unpack_from('<I', raw, 80)[0] if len(raw) >= 84 else -1
    if len(raw) == 84 + 50 * n:
        rec = np.frombuffer(raw, dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]), count=n, offset=84)
        tri = rec['v'].astype(float)
    else:
        vals = [tuple(float(x) for x in line.split()[1:4]) for line in raw.decode(errors='replace').splitlines()
                if line.strip().startswith('vertex')]
        tri = np.array(vals, float).reshape(-1, 3, 3)
    assert len(tri), path
    return tri.reshape(-1, 3), np.arange(len(tri) * 3, dtype=np.int64).reshape(-1, 3)


def read_mesh(path):
    path = Path(path)
    return {'.msh': read_msh, '.obj': read_obj, '.stl': read_stl}[path.suffix.lower()](path)


def mjcf_mesh_table(xml_path):
    root = ET.parse(xml_path).getroot()
    table = {}
    for m in root.iter('mesh'):
        if m.get('file') is None:
            continue
        table[m.get('name')] = (Path(xml_path).parent / m.get('file'), _floats(m.get('scale', '1 1 1')))
    return root, table


# --------------------------------------------------------------------------------------------- truth objects
def decode_initial_state():
    """inputs/initial_state_override_initial_state.npy = [time, qpos(7 arm + 2 finger + 7 per free object), qvel]."""
    st = np.load(RUN / 'inputs/initial_state_override_initial_state.npy', allow_pickle=False)
    nq = 9 + 7 * len(OBJECTS)
    nv = 9 + 6 * len(OBJECTS)
    assert st.shape == (1 + nq + nv,), (st.shape, 1 + nq + nv)
    qpos = st[1:1 + nq]
    out = {'time': float(st[0]), 'arm_q': qpos[:7].copy(), 'finger_q': qpos[7:9].copy(), 'qvel_abs_max': float(np.abs(st[1 + nq:]).max()), 'objects': {}}
    for k, name in enumerate(OBJECTS):
        seg = qpos[9 + 7 * k: 16 + 7 * k]
        out['objects'][name] = {'pos': seg[:3].copy(), 'quat_wxyz': seg[3:].copy()}
    return out


def truth_terminal_origins():
    data = json.loads((RUN / 'trial/truth_terminal.json').read_text())
    out = {}
    for atom in data['atoms']:
        out[atom['atom'][1]] = {'origin': np.array(atom['numbers']['origin'], float), 'low_z': atom['numbers']['low_z'],
                                'high_z': atom['numbers']['high_z'], 'com': np.array(atom['numbers']['com'], float),
                                'window_disp_mm': atom['numbers']['window_disp_mm'], 'tilt_deg': atom['numbers']['tilt_deg'],
                                'tilt_change_from_reset_deg': atom['numbers']['tilt_change_from_reset_deg']}
    return out


def object_model(name):
    """Visual mesh (body frame) and collision-box corners (body frame) of one LIBERO object, straight from its XML."""
    xml = LIBERO_ASSETS / OBJECT_XML[name]
    root, meshes = mjcf_mesh_table(xml)
    obj = root.find('./worldbody/body/body[@name="object"]')
    assert obj is not None and obj.get('pos') is None and obj.get('quat') is None, 'unexpected object body pose'
    outer = root.find('./worldbody/body')
    assert outer.get('pos') is None and outer.get('quat') is None
    verts, faces, corners = [], [], []
    nv = 0
    for g in obj.findall('geom'):
        Tg = make_T(_floats(g.get('quat', '1 0 0 0')), _floats(g.get('pos', '0 0 0')))
        assert g.get('euler') is None and g.get('axisangle') is None
        if g.get('type') == 'mesh':
            path, scale = meshes[g.get('mesh')]
            v, f = read_mesh(path)
            verts.append(apply_T(Tg, v * scale)); faces.append(f + nv); nv += len(v)
        elif g.get('type') == 'box':
            s = _floats(g.get('size'))
            loc = np.array([[sx, sy, sz] for sx in (-s[0], s[0]) for sy in (-s[1], s[1]) for sz in (-s[2], s[2])])
            corners.append(apply_T(Tg, loc))
        else:
            raise AssertionError(('unhandled geom type', g.get('type')))
    return np.concatenate(verts), np.concatenate(faces), np.concatenate(corners)


def scene_table():
    """Living-room table: visual mesh in world + collision boxes (corner sets) in world, from the arena XML."""
    xml = LIBERO_ASSETS / 'scenes/libero_living_room_tabletop_base_style.xml'
    root, meshes = mjcf_mesh_table(xml)
    outer = root.find('./worldbody/body[@name="living_room_table"]')
    inner = outer.find('./body[@name="living_room_table_col"]')
    Tb = make_T(_floats(outer.get('quat', '1 0 0 0')), _floats(outer.get('pos', '0 0 0'))) @ \
        make_T(_floats(inner.get('quat', '1 0 0 0')), _floats(inner.get('pos', '0 0 0')))
    vis, boxes = None, []
    for g in inner.findall('geom'):
        Tg = Tb @ make_T(_floats(g.get('quat', '1 0 0 0')), _floats(g.get('pos', '0 0 0')))
        if g.get('type') == 'mesh':
            path, scale = meshes[g.get('mesh')]
            v, f = read_mesh(path)
            vis = (apply_T(Tg, v * scale), f)
        elif g.get('type') == 'box':
            s = _floats(g.get('size'))
            loc = np.array([[sx, sy, sz] for sx in (-s[0], s[0]) for sy in (-s[1], s[1]) for sz in (-s[2], s[2])])
            boxes.append(apply_T(Tg, loc))
    return vis, boxes


def scene_background():
    """Other arena visuals (wall unit with TV, wall decoration, wall boxes, floor) as world triangle soups."""
    xml = LIBERO_ASSETS / 'scenes/libero_living_room_tabletop_base_style.xml'
    root, meshes = mjcf_mesh_table(xml)
    out = {}
    cube_f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    for g in root.find('worldbody').findall('geom'):
        Tg = make_T(_floats(g.get('quat', '1 0 0 0')), _floats(g.get('pos', '0 0 0')))
        if g.get('type') == 'mesh':
            path, scale = meshes[g.get('mesh')]
            v, f = read_mesh(path)
            out[g.get('name')] = (apply_T(Tg, v * scale))[f]
        elif g.get('type') == 'box':
            s = _floats(g.get('size'))
            loc = np.array([[sx, sy, sz] for sx in (-s[0], s[0]) for sy in (-s[1], s[1]) for sz in (-s[2], s[2])])
            out[g.get('name')] = apply_T(Tg, loc)[cube_f]
    fl = np.array([[-3, -3, 0], [3, -3, 0], [3, 3, 0], [-3, 3, 0]], float)
    out['floor'] = fl[np.array([[0, 1, 2], [0, 2, 3]])]
    return out


# --------------------------------------------------------------------------------------------- robot FK
ROBOSUITE_ASSETS = Path('/venv/fm_dno/lib/python3.10/site-packages/robosuite/models/assets')
ROBOT_XML = ROBOSUITE_ASSETS / 'robots/panda/robot.xml'
GRIPPER_XML = ROBOSUITE_ASSETS / 'grippers/panda_gripper.xml'
# LIBERO OnTheGroundPanda.base_xpos_offset['living_room_table'](table_length=0.70) = (-0.16 - 0.35, 0, 0.42); no mount
# (libero/libero/envs/robots/on_the_ground_panda.py:22-24,47-51; envs/problems/libero_living_room_tabletop_manipulation.py:19)
ROBOT_BASE_POS = np.array([-0.51, 0.0, 0.42])


class RobotTruth:
    """Forward kinematics of the robosuite Panda arm + PandaGripper by walking the MJCF body tree myself."""

    def __init__(self):
        self.arm_root, self.arm_meshes = mjcf_mesh_table(ROBOT_XML)
        self.grip_root, self.grip_meshes = mjcf_mesh_table(GRIPPER_XML)
        self._cache = {}

    def _mesh(self, table, name):
        key = (id(table), name)
        if key not in self._cache:
            path, scale = table[name]
            v, f = read_mesh(path)
            self._cache[key] = ((v * scale)[f])
        return self._cache[key]

    def _walk(self, el, T_parent, q, table, out, frames):
        T = T_parent @ make_T(_floats(el.get('quat', '1 0 0 0')), _floats(el.get('pos', '0 0 0')))
        for j in el.findall('joint'):
            name = j.get('name')
            if name not in q:
                raise KeyError(name)
            axis = _floats(j.get('axis', '0 0 1')); jpos = _floats(j.get('pos', '0 0 0'))
            if j.get('type', 'hinge') == 'hinge':
                Tj = np.eye(4); Tj[:3, 3] = jpos
                Tj = Tj @ axis_angle_T(axis, q[name])
                Tb = np.eye(4); Tb[:3, 3] = -jpos
                T = T @ Tj @ Tb
            elif j.get('type') == 'slide':
                Ts = np.eye(4); Ts[:3, 3] = axis / np.linalg.norm(axis) * q[name]
                T = T @ Ts
            else:
                raise AssertionError(j.get('type'))
        body = el.get('name')
        frames[body] = T
        for cam in el.findall('camera'):
            frames['camera:' + cam.get('name')] = T @ make_T(_floats(cam.get('quat', '1 0 0 0')), _floats(cam.get('pos', '0 0 0')))
        for g in el.findall('geom'):
            if g.get('type') == 'mesh' and g.get('group') == '1':            # robosuite visual geoms
                Tg = T @ make_T(_floats(g.get('quat', '1 0 0 0')), _floats(g.get('pos', '0 0 0')))
                tri = self._mesh(table, g.get('mesh'))
                out.append((body, g.get('mesh'), apply_T(Tg, tri.reshape(-1, 3)).reshape(-1, 3, 3)))
        for child in el.findall('body'):
            self._walk(child, T, q, table, out, frames)
        return T

    def pose(self, arm_q, finger_q, base_pos=ROBOT_BASE_POS):
        """Return (list of (body, mesh, world triangles)), dict of body/camera world frames."""
        q = {f'joint{i + 1}': float(arm_q[i]) for i in range(7)}
        q.update(finger_joint1=float(finger_q[0]), finger_joint2=float(finger_q[1]))
        out, frames = [], {}
        Tw = np.eye(4); Tw[:3, 3] = base_pos
        self._walk(self.arm_root.find('./worldbody/body[@name="base"]'), Tw, q, self.arm_meshes, out, frames)
        # robosuite ManipulatorModel.add_gripper merges the gripper worldbody into the arm's eef body 'right_hand'
        for body in self.grip_root.find('worldbody').findall('body'):
            self._walk(body, frames['right_hand'], q, self.grip_meshes, out, frames)
        return out, frames


# --------------------------------------------------------------------------------------------- rasteriser
def _clip_near(cam, lab, near):
    """Clip camera-space triangles (M,3,3) against z >= near (Sutherland-Hodgman on one plane)."""
    z = cam[:, :, 2]
    front = z >= near
    nfront = front.sum(1)
    keep = nfront == 3
    out_t, out_l = [cam[keep]], [lab[keep]]
    extra_t, extra_l = [], []
    for m in np.flatnonzero((nfront > 0) & (nfront < 3)):
        tri, fr = cam[m], front[m]
        poly = []
        for a in range(3):
            b = (a + 1) % 3
            if fr[a]:
                poly.append(tri[a])
            if fr[a] != fr[b]:
                s = (near - tri[a, 2]) / (tri[b, 2] - tri[a, 2])
                p = tri[a] + s * (tri[b] - tri[a]); p[2] = near
                poly.append(p)
        for j in range(1, len(poly) - 1):
            extra_t.append(np.stack((poly[0], poly[j], poly[j + 1]))); extra_l.append(lab[m])
    if extra_t:
        out_t.append(np.stack(extra_t)); out_l.append(np.array(extra_l, lab.dtype))
    return np.concatenate(out_t), np.concatenate(out_l)


def rasterize(tri_world, labels, K, T, shape=SHAPE, zbuf=None, labbuf=None, near=1e-4, small=8, chunk=20000):
    """Nearest-surface z-buffer.  A pixel is covered when its centre (integer u=col, v=row) is inside the projected
    triangle; depth = exact camera-z of the triangle plane along that pixel's ray.  Returns (zbuf, labbuf)."""
    h, w = shape
    if zbuf is None:
        zbuf = np.full((h, w), np.inf)
    if labbuf is None:
        labbuf = np.full((h, w), -1, np.int64)
    zf, lf = zbuf.reshape(-1), labbuf.reshape(-1)
    tri_world = np.asarray(tri_world, float).reshape(-1, 3, 3)
    labels = np.broadcast_to(np.asarray(labels, np.int64), (len(tri_world),)).copy()
    cam = tri_world @ T[:3, :3].T + T[:3, 3]
    cam, labels = _clip_near(cam, labels, near)
    if not len(cam):
        return zbuf, labbuf
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u = fx * cam[:, :, 0] / cam[:, :, 2] + cx
    v = fy * cam[:, :, 1] / cam[:, :, 2] + cy
    nrm = np.cross(cam[:, 1] - cam[:, 0], cam[:, 2] - cam[:, 0])
    dpl = (nrm * cam[:, 0]).sum(1)
    zlo, zhi = cam[:, :, 2].min(1), cam[:, :, 2].max(1)
    area2 = (u[:, 1] - u[:, 0]) * (v[:, 2] - v[:, 0]) - (v[:, 1] - v[:, 0]) * (u[:, 2] - u[:, 0])
    c0 = np.maximum(np.ceil(u.min(1) - 1e-9), 0).astype(np.int64); c1 = np.minimum(np.floor(u.max(1) + 1e-9), w - 1).astype(np.int64)
    r0 = np.maximum(np.ceil(v.min(1) - 1e-9), 0).astype(np.int64); r1 = np.minimum(np.floor(v.max(1) + 1e-9), h - 1).astype(np.int64)
    ok = (c1 >= c0) & (r1 >= r0) & (np.abs(area2) > 1e-14) & np.isfinite(u).all(1) & np.isfinite(v).all(1)

    def shade(idx, px, py, inb):
        """idx (m,), px/py (m,P) pixel coords, inb (m,P) in-bbox flags -> update buffers."""
        uu, vv = u[idx], v[idx]
        e0 = (uu[:, 1] - uu[:, 0])[:, None] * (py - vv[:, 0][:, None]) - (vv[:, 1] - vv[:, 0])[:, None] * (px - uu[:, 0][:, None])
        e1 = (uu[:, 2] - uu[:, 1])[:, None] * (py - vv[:, 1][:, None]) - (vv[:, 2] - vv[:, 1])[:, None] * (px - uu[:, 1][:, None])
        e2 = (uu[:, 0] - uu[:, 2])[:, None] * (py - vv[:, 2][:, None]) - (vv[:, 0] - vv[:, 2])[:, None] * (px - uu[:, 2][:, None])
        tol = 1e-9 * np.maximum(1.0, np.abs(area2[idx]))[:, None]
        inside = inb & (((e0 >= -tol) & (e1 >= -tol) & (e2 >= -tol)) | ((e0 <= tol) & (e1 <= tol) & (e2 <= tol)))
        if not inside.any():
            return
        n = nrm[idx]
        den = n[:, 0][:, None] * (px - cx) / fx + n[:, 1][:, None] * (py - cy) / fy + n[:, 2][:, None]
        with np.errstate(divide='ignore', invalid='ignore'):
            z = dpl[idx][:, None] / den
        z = np.clip(z, zlo[idx][:, None], zhi[idx][:, None])          # plane hit must lie inside the vertex z-range
        good = inside & np.isfinite(z) & (z > 0)
        if not good.any():
            return
        flat = (py * w + px)[good].astype(np.int64)
        zz = z[good]
        ll = np.broadcast_to(labels[idx][:, None], z.shape)[good]
        order = np.lexsort((zz, flat))
        flat, zz, ll = flat[order], zz[order], ll[order]
        first = np.r_[True, flat[1:] != flat[:-1]]
        flat, zz, ll = flat[first], zz[first], ll[first]
        better = zz < zf[flat]
        zf[flat[better]] = zz[better]
        lf[flat[better]] = ll[better]

    bw, bh = c1 - c0 + 1, r1 - r0 + 1
    is_small = ok & (bw <= small) & (bh <= small)
    ox, oy = np.meshgrid(np.arange(small), np.arange(small))
    ox, oy = ox.ravel()[None, :], oy.ravel()[None, :]
    sidx = np.flatnonzero(is_small)
    for b in range(0, len(sidx), chunk):
        idx = sidx[b:b + chunk]
        px = c0[idx][:, None] + ox; py = r0[idx][:, None] + oy
        inb = (px <= c1[idx][:, None]) & (py <= r1[idx][:, None])
        shade(idx, np.minimum(px, w - 1), np.minimum(py, h - 1), inb)
    for m in np.flatnonzero(ok & ~is_small):
        xs = np.arange(c0[m], c1[m] + 1); ys = np.arange(r0[m], r1[m] + 1)
        px, py = np.meshgrid(xs, ys)
        px, py = px.ravel()[None, :], py.ravel()[None, :]
        shade(np.array([m]), px, py, np.ones(px.shape, bool))
    return zbuf, labbuf


# --------------------------------------------------------------------------------------------- ray / distance
def ray_cast(origin, direction, tri):
    """Moller-Trumbore, one ray against (M,3,3) triangles.  Returns (t_min, index) with point = origin + t*direction
    (direction NOT normalised: with a camera-z = 1 direction, t is camera z).  (inf, -1) when nothing is hit."""
    a = tri[:, 0]; e1 = tri[:, 1] - a; e2 = tri[:, 2] - a
    p = np.cross(direction[None, :], e2)
    det = (e1 * p).sum(1)
    with np.errstate(divide='ignore', invalid='ignore'):
        inv = 1.0 / det
        s = origin[None, :] - a
        uu = (s * p).sum(1) * inv
        qv = np.cross(s, e1)
        vv = (qv * direction[None, :]).sum(1) * inv
        t = (e2 * qv).sum(1) * inv
    hit = (np.abs(det) > 1e-18) & (uu >= -1e-9) & (vv >= -1e-9) & (uu + vv <= 1 + 1e-9) & (t > 1e-9)
    if not hit.any():
        return np.inf, -1
    t = np.where(hit, t, np.inf)
    k = int(np.argmin(t))
    return float(t[k]), k


def closest_on_triangles(P, tri):
    """Exact closest point on each of (M,3,3) triangles to each of (N,3) points (Ericson, Real-Time Collision
    Detection 5.1.5).  Returns (dist (N,), closest point (N,3), triangle index (N,)).  O(N*M) memory in chunks."""
    P = np.asarray(P, float).reshape(-1, 3)
    A, B, C = tri[:, 0], tri[:, 1], tri[:, 2]
    AB, AC = B - A, C - A
    best_d = np.full(len(P), np.inf); best_p = np.zeros((len(P), 3)); best_i = np.full(len(P), -1, np.int64)
    step = max(1, int(4e6 // max(1, len(tri))))
    for s in range(0, len(P), step):
        p = P[s:s + step][:, None, :]
        ap = p - A[None]
        d1 = (AB[None] * ap).sum(-1); d2 = (AC[None] * ap).sum(-1)
        bp = p - B[None]
        d3 = (AB[None] * bp).sum(-1); d4 = (AC[None] * bp).sum(-1)
        cp = p - C[None]
        d5 = (AB[None] * cp).sum(-1); d6 = (AC[None] * cp).sum(-1)
        vc = d1 * d4 - d3 * d2; vb = d5 * d2 - d1 * d6; va = d3 * d6 - d5 * d4
        with np.errstate(divide='ignore', invalid='ignore'):
            denom = 1.0 / (va + vb + vc)
            v_in = vb * denom; w_in = vc * denom
            v_ab = d1 / (d1 - d3)
            w_ac = d2 / (d2 - d6)
            w_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        q = A[None] + AB[None] * v_in[..., None] + AC[None] * w_in[..., None]            # interior
        m = (vc <= 0) & (d1 >= 0) & (d3 <= 0); q = np.where(m[..., None], A[None] + AB[None] * v_ab[..., None], q)
        m = (vb <= 0) & (d2 >= 0) & (d6 <= 0); q = np.where(m[..., None], A[None] + AC[None] * w_ac[..., None], q)
        m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0); q = np.where(m[..., None], B[None] + (C - B)[None] * w_bc[..., None], q)
        m = (d1 <= 0) & (d2 <= 0); q = np.where(m[..., None], np.broadcast_to(A[None], q.shape), q)
        m = (d3 >= 0) & (d4 <= d3); q = np.where(m[..., None], np.broadcast_to(B[None], q.shape), q)
        m = (d6 >= 0) & (d5 <= d6); q = np.where(m[..., None], np.broadcast_to(C[None], q.shape), q)
        dist = np.linalg.norm(p - q, axis=-1)
        dist = np.where(np.isfinite(dist), dist, np.inf)
        k = np.argmin(dist, axis=1)
        rows = np.arange(len(k))
        best_d[s:s + step] = dist[rows, k]; best_p[s:s + step] = q[rows, k]; best_i[s:s + step] = k
    return best_d, best_p, best_i


def quantiles_mm(x, qs=(0.1, 0.25, 0.5, 0.75, 0.9)):
    x = np.asarray(x, float)
    return {f'p{int(round(q * 100))}': float(np.quantile(x, q) * 1000) for q in qs}


def dump_json(obj, path):
    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, np.ndarray):
            return conv(o.tolist())
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return o
    Path(path).write_text(json.dumps(conv(obj), indent=1))
