"""Task 5e: what PHYSICALLY stood behind the harness's geometry vetoes at steps 4, 46 and 49?
For every conflict point the executor logged (events.jsonl candidate_unavailable.evidence.rejected_options[*].detail
.conflicts|examples|entered), find the saved scene/unresolved point, its external source pixel, and label that pixel
with the exact truth depth (table + objects + robot visual meshes).  Frame 49 has no saved truth map, so the robot
mesh is rasterised here for that frame."""
import json, struct, sys
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from geometry_truth_common import *  # noqa
from gpt_field.robodojo_direct_sim import _transform, rotation_matrix

kin, vis_model, col_model = robot_model()
snaps = snapshots()
layout = truth_layout()
events = [json.loads(l) for l in (RUN / 'trial/foundation_vision_harness_V2/events.jsonl').read_text().splitlines()]
STEP_REV = {4: 4, 46: 10, 49: 14}


# --- robot visual meshes (same construction as geometry_truth_robot_mesh.py) ---------------------------------
def load_stl(path):
    data = Path(path).read_bytes(); n = struct.unpack_from('<I', data, 80)[0]
    rows = np.frombuffer(data, dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]), count=n, offset=84)
    return rows['v'].reshape(-1, 3).astype(float), np.arange(3 * n).reshape(-1, 3)


def load_obj(path):
    v, f = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith('v '):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith('f '):
            idx = [int(t.split('/')[0]) - 1 for t in line.split()[1:]]
            for k in range(1, len(idx) - 1):
                f.append([idx[0], idx[k], idx[k + 1]])
    return np.array(v, float), np.array(f, int)


def visual_geoms(xml_path):
    root = ET.parse(xml_path).getroot()
    comp = root.find('compiler'); meshdir = Path(xml_path).parent / (comp.get('meshdir', '') if comp is not None else '')
    assets = {m.get('name'): m for m in root.findall('./asset/mesh')}
    cache = {}
    def mesh(name):
        a = assets[name]; p = (meshdir / a.get('file')).resolve()
        if p not in cache:
            cache[p] = load_stl(p) if p.suffix.lower() == '.stl' else load_obj(p)
        v, f = cache[p]
        return v * np.asarray(a.get('scale', '1 1 1').split(), float), f
    def visit(body):
        geoms = []
        for g in body.findall('geom'):
            visual = g.get('contype', '1') == '0' and g.get('conaffinity', '1') == '0'
            if g.get('type', 'sphere') != 'mesh' or not visual:
                continue
            v, f = mesh(g.get('mesh')); Tg = _transform(g)
            geoms.append((v @ Tg[:3, :3].T + Tg[:3, 3], f))
        joint = body.find('joint')
        return {'name': body.get('name'), 'transform': _transform(body), 'joint': None if joint is None else dict(joint.attrib),
                'geoms': geoms, 'children': [visit(c) for c in body.findall('body')]}
    return [visit(b) for b in root.findall('./worldbody/body')]


ROBOT_TREE = visual_geoms(ROBOT_XML); GRIPPER_TREE = visual_geoms(GRIPPER_XML)


def robot_world_meshes(bound, joints, fingers):
    out = []; hand_pose = None
    def visit(node, parent):
        nonlocal hand_pose
        pose = parent @ node['transform']; j = node['joint']
        if j is not None:
            name = j.get('name', ''); axis = np.asarray(j.get('axis', '0 0 1').split(), float); anchor = np.asarray(j.get('pos', '0 0 0').split(), float)
            if name.startswith('finger_joint'):
                pose[:3, 3] += pose[:3, :3] @ (axis * fingers[int(name[-1]) - 1])
            elif name.startswith('joint'):
                R = rotation_matrix(axis * joints[int(name[5:]) - 1]); mv = np.eye(4); mv[:3, :3] = R; mv[:3, 3] = anchor - R @ anchor
                pose = pose @ mv
        if node['name'] == 'right_hand':
            hand_pose = pose.copy()
        for v, f in node['geoms']:
            out.append((node['name'], v @ pose[:3, :3].T + pose[:3, 3], f))
        for c in node['children']:
            visit(c, pose)
    for n in ROBOT_TREE:
        visit(n, bound.world_from_base)
    for n in GRIPPER_TREE:
        visit(n, hand_pose)
    return out


def truth_maps(frame, scene, sn):
    """Exact truth depth + labels for camera_0 (load the saved maps when they exist, else rasterise)."""
    K, T = camera(scene, 0)
    p_truth = RES / f'truth_depth_full_frame{frame}_cam0.npy'; p_robot = RES / f'robot_exact_depth_frame{frame}_cam0.npy'
    if p_truth.exists() and p_robot.exists():
        truth = np.load(p_truth); robot = np.load(p_robot)
    else:
        ev = sn['evidence']; state8 = np.array(ev['captured_state8']); joints = np.array(ev['captured_joints'])
        shapes, bound = robot_shapes(vis_model, kin, state8, joints)
        zr = np.full((512, 512), np.inf)
        for name, v, fc in robot_world_meshes(bound, joints, state8[6:8]):
            zr = rasterize_depth(v, fc, K, T, (512, 512), zbuf=zr)
        robot = np.where(np.isfinite(zr), zr, np.nan)
        zo = np.full((512, 512), np.inf)
        for obj in BDDL_OBJECTS:
            zo = rasterize_depth(layout[obj]['verts_world'], layout[obj]['faces'], K, T, (512, 512), zbuf=zo)
        pd, world, hit = plane_depth(K, T, (512, 512), TABLE_TOP_Z)
        (x0, x1), (y0, y1), _ = table_region()
        on_table = hit & (world[..., 0] > x0) & (world[..., 0] < x1) & (world[..., 1] > y0) & (world[..., 1] < y1)
        truth = np.where(on_table, pd, np.inf); truth = np.minimum(truth, zo); truth = np.minimum(truth, zr)
        truth = np.where(np.isfinite(truth), truth, np.nan)
        np.save(RES / f'truth_depth_full_frame{frame}_cam0.npy', truth); np.save(RES / f'robot_exact_depth_frame{frame}_cam0.npy', robot)
    zo = np.full((512, 512), np.inf)
    for obj in BDDL_OBJECTS:
        zo = rasterize_depth(layout[obj]['verts_world'], layout[obj]['faces'], K, T, (512, 512), zbuf=zo)
    pd, world, hit = plane_depth(K, T, (512, 512), TABLE_TOP_Z)
    (x0, x1), (y0, y1), _ = table_region()
    on_table = hit & (world[..., 0] > x0) & (world[..., 0] < x1) & (world[..., 1] > y0) & (world[..., 1] < y1)
    label = np.full((512, 512), 'none', dtype='<U6')
    label[on_table] = 'table'
    label[np.isfinite(zo) & (zo <= np.where(on_table, pd, np.inf))] = 'object'
    label[np.isfinite(robot) & (robot <= np.where(np.isfinite(truth), truth, np.inf) + 1e-9)] = 'robot'
    return truth, robot, label


def describe(points, scene, sn, truth, robot, label, channel):
    """For each logged world point: nearest saved point in the channel, its source pixel and the truth there."""
    K, T = camera(scene, 0); d = scene['camera_0_depth_m'].astype(float)
    slices = sn['evidence']['scene_point_view_slices']
    arr = scene['scene_points'] if channel == 'scene' else scene['unresolved_points']
    idx = scene['point_source_indices'] if channel == 'scene' else scene['unresolved_source_indices']
    rows_out = []
    for pw in points:
        pw = np.asarray(pw, float)
        j = int(np.argmin(np.linalg.norm(arr - pw, axis=1)))
        view, rows, cols = source_pixels(scene, np.array([max(idx[j], 0)]), slices)
        rec = {'world': pw.tolist(), 'saved_point_distance_mm': float(np.linalg.norm(arr[j] - pw) * 1000), 'source_view': ['external', 'wrist'][view[0]] if idx[j] >= 0 else 'memory'}
        uv, z = project(pw[None], K, T)
        r_, c_ = int(np.floor(uv[0, 1] + .5)), int(np.floor(uv[0, 0] + .5))
        rec['external_uv'] = uv[0].tolist(); rec['point_camera_z_m'] = float(z[0])
        if 0 <= r_ < 512 and 0 <= c_ < 512:
            rec.update({'truth_label_at_pixel': str(label[r_, c_]), 'truth_depth_at_pixel_m': None if not np.isfinite(truth[r_, c_]) else float(truth[r_, c_]),
                        'robot_mesh_depth_at_pixel_m': None if not np.isfinite(robot[r_, c_]) else float(robot[r_, c_]),
                        'da3_depth_at_pixel_m': float(d[r_, c_]), 'rgb': scene['camera_0_rgb'][r_, c_].tolist()})
            if np.isfinite(truth[r_, c_]):
                rec['da3_minus_truth_mm'] = float((d[r_, c_] - truth[r_, c_]) * 1000)
                rec['point_minus_truth_along_ray_mm'] = float((z[0] - truth[r_, c_]) * 1000)
        if channel == 'unresolved':
            rec['stored_reason'] = str(scene['unresolved_reason'][j]); rec['stored_ray_residual_m'] = float(scene['unresolved_ray_residual_m'][j])
        rows_out.append(rec)
    return rows_out


out = {}
for e in events:
    if e['event'] != 'candidate_unavailable' or e['step'] not in STEP_REV:
        continue
    step = e['step']; rev = STEP_REV[step]
    scene = load_scene(rev); sn = snaps[rev - 1]; frame = sn['frame_id']
    truth, robot, label = truth_maps(frame, scene, sn)
    rec = {'frame': frame, 'rev': rev, 'reason': e['reason'], 'options': []}
    seen_conf, seen_ent = set(), set()
    for ro in e['evidence'].get('rejected_options', []):
        det = ro.get('detail', {})
        o = {'option': ro['option'], 'reason': ro['reason']}
        if 'examples' in det:
            pts = []
            for ex in det['examples']:
                p = ex.get('point_world_m') or ex.get('point') or ex.get('world_m')
                if p is not None and tuple(np.round(p, 6)) not in seen_conf:
                    seen_conf.add(tuple(np.round(p, 6))); pts.append(p)
            o['example_keys'] = sorted({k for ex in det['examples'] for k in ex.keys()})
            o['conflict_points'] = describe(pts, scene, sn, truth, robot, label, 'scene') if pts else []
            o['conflict_cells'] = list(det.get('conflicts', {}).keys())[:12]
        if 'entered' in det:
            pts = []
            for it in det['entered']:
                p = it['point_world_m']
                if tuple(np.round(p, 6)) not in seen_ent:
                    seen_ent.add(tuple(np.round(p, 6))); pts.append(p)
            o['entered_points'] = describe(pts, scene, sn, truth, robot, label, 'unresolved') if pts else []
            o['nearby'] = det.get('nearby')
        rec['options'].append(o)
    out[step] = rec
    print('=== step', step, 'frame', frame, 'reason', e['reason'])
    for o in rec['options']:
        print('  option', o['option'], o['reason'], 'cells', o.get('conflict_cells', [])[:4], 'example_keys', o.get('example_keys'))
        for p in o.get('conflict_points', []):
            print('    CONFLICT', json.dumps(p))
        for p in o.get('entered_points', []):
            print('    ENTERED', json.dumps(p))
jdump(out, RES / 'geometry_truth_vetoes.json')
print('done')
