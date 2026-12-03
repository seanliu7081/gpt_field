"""Task 5b: exact robot visual-mesh depth (FK + robosuite Panda visual meshes) vs DA3, vs the hull entry.
Also builds a full-scene truth depth (table + objects + robot) per camera to get DA3 error vs true depth."""
import json, struct, sys
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from geometry_truth_common import *  # noqa
from gpt_field.robodojo_direct_sim import _transform, rotation_matrix

REVS = [1, 4, 10, 18]       # frames 0, 4, 46, 60
kin, vis_model, col_model = robot_model()
snaps = snapshots()
layout = truth_layout()


def load_stl(path):
    data = Path(path).read_bytes()
    n = struct.unpack_from('<I', data, 80)[0]
    rows = np.frombuffer(data, dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]), count=n, offset=84)
    v = rows['v'].reshape(-1, 3).astype(float)
    f = np.arange(3 * n).reshape(-1, 3)
    return v, f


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
    """Per-body visual mesh geoms: {body_name: [(verts_body, faces)]} plus the body tree for FK."""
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
            v, f = mesh(g.get('mesh'))
            Tg = _transform(g)
            geoms.append((v @ Tg[:3, :3].T + Tg[:3, 3], f))
        joint = body.find('joint')
        return {'name': body.get('name'), 'transform': _transform(body), 'joint': None if joint is None else dict(joint.attrib),
                'geoms': geoms, 'children': [visit(c) for c in body.findall('body')]}
    return [visit(b) for b in root.findall('./worldbody/body')]


ROBOT_TREE = visual_geoms(ROBOT_XML); GRIPPER_TREE = visual_geoms(GRIPPER_XML)


def robot_world_meshes(bound, joints, fingers):
    """Mirror RobotCollisionModel.shapes() traversal (robot_geometry.py:260-292) to place every visual mesh in world."""
    out = []; hand_pose = None
    def visit(node, parent):
        nonlocal hand_pose
        pose = parent @ node['transform']
        j = node['joint']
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


out = {'frames': {}}
curves = {}
for rev in REVS:
    scene = load_scene(rev); sn = snaps[rev - 1]; frame = sn['frame_id']; ev = sn['evidence']
    state8 = np.array(ev['captured_state8']); joints = np.array(ev['captured_joints'])
    shapes, bound = robot_shapes(vis_model, kin, state8, joints)
    meshes = robot_world_meshes(bound, joints, state8[6:8])
    f = {'rev': rev, 'n_visual_meshes': len(meshes), 'n_triangles': int(sum(len(m[2]) for m in meshes))}
    for ci, cam_name in ((0, 'external'), (1, 'wrist')):
        K, T = camera(scene, ci); d = scene[f'camera_{ci}_depth_m'].astype(float)
        zr = np.full((512, 512), np.inf)
        for name, v, fc in meshes:
            zr = rasterize_depth(v, fc, K, T, (512, 512), zbuf=zr)
        robot_exact = np.where(np.isfinite(zr), zr, np.nan)
        np.save(RES / f'robot_exact_depth_frame{frame}_cam{ci}.npy', robot_exact)
        # objects + table
        zo = np.full((512, 512), np.inf)
        for obj in BDDL_OBJECTS:
            zo = rasterize_depth(layout[obj]['verts_world'], layout[obj]['faces'], K, T, (512, 512), zbuf=zo)
        pd, world, hit = plane_depth(K, T, (512, 512), TABLE_TOP_Z)
        (x0, x1), (y0, y1), _ = table_region()
        on_table = hit & (world[..., 0] > x0) & (world[..., 0] < x1) & (world[..., 1] > y0) & (world[..., 1] < y1)
        truth = np.where(on_table, pd, np.inf)
        truth = np.minimum(truth, zo); truth = np.minimum(truth, zr)
        truth = np.where(np.isfinite(truth), truth, np.nan)
        np.save(RES / f'truth_depth_full_frame{frame}_cam{ci}.npy', truth)
        label = np.full((512, 512), '', dtype='<U6')
        label[on_table] = 'table'; label[np.isfinite(zo) & (zo <= np.where(on_table, pd, np.inf))] = 'object'
        label[np.isfinite(zr) & (zr <= np.where(np.isfinite(truth), truth, np.inf) + 1e-9)] = 'robot'
        res = {}
        for cls in ('robot', 'object', 'table', 'all'):
            m = (label != '') if cls == 'all' else (label == cls)
            m &= np.isfinite(d) & np.isfinite(truth)
            if m.sum() < 20:
                res[cls] = {'n_px': int(m.sum())}; continue
            e = d[m] - truth[m]
            res[cls] = {'n_px': int(m.sum()), 'median_mm': float(np.median(e) * 1000), 'q25_mm': float(np.quantile(e, .25) * 1000), 'q75_mm': float(np.quantile(e, .75) * 1000),
                        'p10_mm': float(np.quantile(e, .1) * 1000), 'p90_mm': float(np.quantile(e, .9) * 1000), 'rms_mm': float(np.sqrt(np.mean(e ** 2)) * 1000),
                        'abs_p50_mm': float(np.median(np.abs(e)) * 1000), 'abs_p90_mm': float(np.quantile(np.abs(e), .9) * 1000),
                        'frac_abs_le_20mm': float((np.abs(e) <= .02).mean()), 'frac_abs_le_26mm': float((np.abs(e) <= .026).mean()),
                        'true_depth_range_m': [float(truth[m].min()), float(truth[m].max())], 'ratio_median': float(np.median(d[m] / truth[m]))}
        if ci == 0:
            # hull entry vs exact (hull approximation error) on robot pixels
            rdepth, rrange, rowner, rsil = robot_depth_map(shapes, K, T, (512, 512))
            both = np.isfinite(rdepth) & np.isfinite(zr)
            he = (zr - rdepth)[both]
            res['hull_entry_minus_exact_on_robot_px_mm'] = {'n_px': int(both.sum()), 'median': float(np.median(he) * 1000), 'q25': float(np.quantile(he, .25) * 1000),
                                                             'q75': float(np.quantile(he, .75) * 1000), 'p90': float(np.quantile(he, .9) * 1000)}
            res['fk_silhouette_px_exact_mesh'] = int(np.isfinite(zr).sum()); res['fk_silhouette_px_hull'] = int(rsil.sum())
            # DA3 vs exact by image band of the hand region (rows) and per body
            rm = (label == 'robot') & np.isfinite(d)
            names = sorted({m[0] for m in meshes})
            per_body = {}
            for name in names:
                zb = np.full((512, 512), np.inf)
                for n2, v, fc in meshes:
                    if n2 == name:
                        zb = rasterize_depth(v, fc, K, T, (512, 512), zbuf=zb)
                mb = rm & np.isfinite(zb) & (np.abs(zb - zr) < 1e-6)
                if mb.sum() >= 100:
                    e = d[mb] - zr[mb]
                    per_body[name] = {'n_px': int(mb.sum()), 'median_mm': float(np.median(e) * 1000), 'q25_mm': float(np.quantile(e, .25) * 1000),
                                      'q75_mm': float(np.quantile(e, .75) * 1000), 'true_depth_median_m': float(np.median(zr[mb])), 'ratio_median': float(np.median(d[mb] / zr[mb]))}
            res['da3_minus_exact_by_body'] = per_body
            # Codex points against the exact mesh surface along their pixel rays
            if frame in (4, 46):
                pts = {4: [([-0.17377348407073537, 0.041007302654036626, 0.8232649643956316], [290, 6])],
                       46: [([-0.12997943545190402, 0.048724976118370227, 0.8330477157847502], [299, 4]), ([-0.49652971754032643, 0.07577621728241618, 0.6945519240458136], [299, 50])]}[frame]
                chk = []
                for pw, (u, v) in pts:
                    uv, z = project(np.array(pw)[None], K, T)
                    r_, c_ = int(np.floor(uv[0, 1] + .5)), int(np.floor(uv[0, 0] + .5))
                    chk.append({'world': pw, 'uv': uv[0].tolist(), 'point_camera_z_m': float(z[0]), 'exact_robot_depth_at_pixel_m': float(zr[r_, c_]) if np.isfinite(zr[r_, c_]) else None,
                                'hull_entry_depth_at_pixel_m': float(rdepth[r_, c_]) if np.isfinite(rdepth[r_, c_]) else None,
                                'truth_full_depth_at_pixel_m': float(truth[r_, c_]) if np.isfinite(truth[r_, c_]) else None,
                                'label_at_pixel': str(label[r_, c_]), 'da3_depth_at_pixel_m': float(d[r_, c_]),
                                'exact_robot_depth_3x3_min_max_m': [float(np.nanmin(zr[r_-1:r_+2, c_-1:c_+2])) if np.isfinite(zr[r_-1:r_+2, c_-1:c_+2]).any() else None,
                                                                     float(np.nanmax(np.where(np.isfinite(zr[r_-1:r_+2, c_-1:c_+2]), zr[r_-1:r_+2, c_-1:c_+2], np.nan))) if np.isfinite(zr[r_-1:r_+2, c_-1:c_+2]).any() else None],
                                'rgb': scene['camera_0_rgb'][r_, c_].tolist()})
                res['codex_points_vs_exact_mesh'] = chk
        f[cam_name] = res
        # error-vs-true-depth curve
        m = (label != '') & np.isfinite(d) & np.isfinite(truth)
        bins = np.arange(0.05, 1.5, 0.05)
        idx = np.digitize(truth[m], bins)
        curve = []
        for b in range(1, len(bins)):
            sel = idx == b
            if sel.sum() >= 200:
                e = (d[m] - truth[m])[sel]
                curve.append({'true_depth_bin_m': [float(bins[b - 1]), float(bins[b])], 'n': int(sel.sum()), 'median_err_mm': float(np.median(e) * 1000),
                              'q25_mm': float(np.quantile(e, .25) * 1000), 'q75_mm': float(np.quantile(e, .75) * 1000)})
        f[cam_name + '_error_vs_true_depth'] = curve
        curves[(frame, cam_name)] = (truth[m], d[m] - truth[m], label[m])
        print(frame, cam_name, json.dumps({k: {kk: round(vv, 1) if isinstance(vv, float) else vv for kk, vv in res[k].items() if kk in ('n_px', 'median_mm', 'q25_mm', 'q75_mm', 'rms_mm', 'frac_abs_le_26mm')} for k in ('robot', 'object', 'table', 'all')}))
        if ci == 0:
            print('   hull-exact', json.dumps(res['hull_entry_minus_exact_on_robot_px_mm']), 'by body', json.dumps({k: (round(v['median_mm'], 1), v['n_px']) for k, v in per_body.items()}))
            if 'codex_points_vs_exact_mesh' in res:
                print('   codex pts', json.dumps(res['codex_points_vs_exact_mesh']))
    out['frames'][frame] = f

jdump(out, RES / 'geometry_truth_robot_mesh.json')

# ---- figures: exact robot depth vs DA3 (frame 4), error vs true depth scatter (frame 0 both cams)
scene = load_scene(4); K, T = camera(scene, 0); d = scene['camera_0_depth_m'].astype(float)
zr = np.load(RES / 'robot_exact_depth_frame4_cam0.npy'); truth = np.load(RES / 'truth_depth_full_frame4_cam0.npy')
fig, axes = plt.subplots(1, 4, figsize=(22, 5.5))
im = axes[0].imshow(scene['camera_0_rgb']); axes[0].contour(np.isfinite(zr).astype(float), levels=[.5], colors=['lime'], linewidths=1); axes[0].set_title('frame 4 RGB + exact FK mesh silhouette')
im = axes[1].imshow(truth, vmin=.5, vmax=1.4); axes[1].set_title('truth depth (table+objects+robot mesh) [m]'); fig.colorbar(im, ax=axes[1], shrink=.7)
im = axes[2].imshow(d, vmin=.5, vmax=1.4); axes[2].set_title('DA3 depth [m]'); fig.colorbar(im, ax=axes[2], shrink=.7)
im = axes[3].imshow(d - truth, cmap='RdBu_r', vmin=-.3, vmax=.3); axes[3].set_title('DA3 - truth [m]'); fig.colorbar(im, ax=axes[3], shrink=.7)
for ax in axes:
    ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout(); fig.savefig(FIG / 'geometry_truth_fig6_full_truth_depth_frame4.png', dpi=100); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
rng = np.random.default_rng(1)
for ax, cam_name in zip(axes, ('external', 'wrist')):
    t, e, lab = curves[(0, cam_name)]
    for cls, col in (('table', 'tab:brown'), ('object', 'tab:blue'), ('robot', 'tab:gray')):
        m = lab == cls
        if m.sum():
            i = rng.choice(np.flatnonzero(m), min(4000, int(m.sum())), replace=False)
            ax.plot(t[i], e[i] * 1000, '.', ms=2, alpha=.35, color=col, label=f'{cls} ({m.sum()} px)')
    bins = np.arange(0.05, 1.5, 0.05); idx = np.digitize(t, bins)
    xs, ys = [], []
    for b in range(1, len(bins)):
        s = idx == b
        if s.sum() >= 200:
            xs.append((bins[b - 1] + bins[b]) / 2); ys.append(np.median(e[s]) * 1000)
    ax.plot(xs, ys, 'k-', lw=2, label='median per 5 cm bin')
    ax.axhline(0, color='k', lw=.5); ax.axhline(26, color='r', lw=.5, ls='--'); ax.axhline(-26, color='r', lw=.5, ls='--')
    ax.set_xlabel('true depth [m]'); ax.set_ylabel('DA3 - truth [mm]'); ax.set_ylim(-350, 350); ax.set_title(f'frame 0 {cam_name}: DA3 error vs true depth (red: +-26 mm = tolerance at 0.3 m)'); ax.legend(fontsize=8, markerscale=4)
fig.tight_layout(); fig.savefig(FIG / 'geometry_truth_fig7_error_vs_true_depth.png', dpi=110); plt.close(fig)
print('done')
