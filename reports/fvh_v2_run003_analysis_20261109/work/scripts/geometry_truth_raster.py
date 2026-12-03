"""Task 1: raster convention check + projection consistency of NPZ depth/K/T against ground truth."""
import base64, io, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from geometry_truth_common import *  # noqa

REQ1 = RUN / 'trial/requests/000001-ae332b3bdee44fc8b5afc5e13f33979d.request.json'
out = {}

# --- 1. images sent to the model vs NPZ rasters ------------------------------------------------
req = json.loads(REQ1.read_text())
content = req['payload']['input'][0]['content']
assert content[2]['type'] == 'input_image' and content[4]['type'] == 'input_image'
assert 'External' in content[1]['text'] and 'Wrist' in content[3]['text'], (content[1]['text'], content[3]['text'])


def decode(data_url):
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(data_url.split(',', 1)[1]))).convert('RGB'))


sent_ext, sent_wr = decode(content[2]['image_url']), decode(content[4]['image_url'])
scene = load_scene(1)
npz_ext, npz_wr = scene['camera_0_rgb'], scene['camera_1_rgb']
obs = json.loads((RUN / 'trial/initial_observation.json').read_text())
raw_ext, raw_wr = decode(obs['observation/image']), decode(obs['observation/wrist_image'])


def compare(a, b):
    res = {}
    for name, bb in (('identical', b), ('mirror_lr', b[:, ::-1]), ('flip_ud', b[::-1]), ('rot180', b[::-1, ::-1])):
        res[name] = {'exact_fraction': float((a == bb).all(axis=2).mean()),
                     'mean_abs_diff': float(np.abs(a.astype(int) - bb.astype(int)).mean())}
    return res


out['sent_vs_npz'] = {'external': compare(sent_ext, npz_ext), 'wrist': compare(sent_wr, npz_wr)}
out['raw_observation_vs_npz'] = {'external': compare(raw_ext, npz_ext), 'wrist': compare(raw_wr, npz_wr)}
out['image_text_labels'] = [content[1]['text'], content[3]['text']]
out['request_json_pointer'] = 'payload.input[0].content[2].image_url (external), [4] (wrist)'

# --- 2. projection of ground truth into camera_0 / camera_1 -----------------------------------
K0, T0 = camera(scene, 0); K1, T1 = camera(scene, 1)
layout = truth_layout()
sn2 = snapshot_for_rev(2)
scene2 = load_scene(2)
cands = {c['candidate_id']: c for c in sn2['candidate_masks']}


def sam_mask(cid):
    c = cands[cid]
    return unpack_mask(scene2, c['mask_bits_key'])


masks = {('white', 'external'): sam_mask('f0:96f22f776c1c8b2d'), ('white', 'wrist'): sam_mask('f0:0e512838831506a1'),
         ('yellow', 'external'): sam_mask('f0:1d49bb42eb859513'), ('yellow', 'wrist'): sam_mask('f0:92985979c4d46f0b')}
name_map = {'white': 'porcelain_mug_1', 'yellow': 'white_yellow_mug_1'}
proj = {}
for cam_name, K, T in (('external', K0, T0), ('wrist', K1, T1)):
    for short, obj in name_map.items():
        L = layout[obj]
        zb = rasterize_depth(L['verts_world'], L['faces'], K, T, (512, 512))
        sil = np.isfinite(zb)
        m = masks[(short, cam_name)]
        def iou(a, b):
            return float((a & b).sum() / max(1, (a | b).sum()))
        uv, z = project(L['pos'][None], K, T)
        proj[f'{cam_name}/{short}'] = {
            'origin_uv': uv[0].tolist(), 'origin_cam_z': float(z[0]),
            'mesh_silhouette_px': int(sil.sum()), 'sam_mask_px': int(m.sum()),
            'iou_mesh_vs_sam_identity': iou(sil, m), 'iou_mesh_vs_sam_mirror_lr': iou(sil[:, ::-1], m),
            'iou_mesh_vs_sam_flip_ud': iou(sil[::-1], m),
            'sam_centroid_uv': [float(np.nonzero(m)[1].mean()), float(np.nonzero(m)[0].mean())],
            'mesh_centroid_uv': [float(np.nonzero(sil)[1].mean()), float(np.nonzero(sil)[0].mean())] if sil.any() else None,
        }
out['truth_projection'] = proj

# --- 3. does the DA3 depth at the mug pixels agree with the mesh depth? (quick, detailed in other tasks)
for cam_name, K, T, ci in (('external', K0, T0, 0), ('wrist', K1, T1, 1)):
    d = scene[f'camera_{ci}_depth_m']
    zb = np.full((512, 512), np.inf)
    for obj in BDDL_OBJECTS:
        L = layout[obj]
        zb = rasterize_depth(L['verts_world'], L['faces'], K, T, (512, 512), zbuf=zb)
    pd, _, hit = plane_depth(K, T, (512, 512), TABLE_TOP_Z)
    truth = np.where(np.isfinite(zb), zb, np.where(hit, pd, np.nan))
    np.save(RES / f'truth_depth_objects_table_frame0_cam{ci}.npy', truth)
    err = d - truth
    ok = np.isfinite(err)
    out[f'da3_minus_truth_frame0_{cam_name}_all_table_and_objects_px'] = {
        'n': int(ok.sum()), 'median_m': float(np.median(err[ok])), 'p10': float(np.quantile(err[ok], .1)),
        'p90': float(np.quantile(err[ok], .9)), 'rms_m': float(np.sqrt(np.mean(err[ok] ** 2)))}

# --- 4. figure ---------------------------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(16, 10.5))
axes[0, 0].imshow(sent_ext); axes[0, 0].set_title('external PNG sent to model (request 1)')
axes[0, 1].imshow(npz_ext); axes[0, 1].set_title('NPZ camera_0_rgb (frame 0)')
axes[0, 2].imshow(raw_ext); axes[0, 2].set_title('raw observation image (initial_observation.json)')
axes[1, 0].imshow(sent_wr); axes[1, 0].set_title('wrist PNG sent to model')
axes[1, 1].imshow(npz_wr); axes[1, 1].set_title('NPZ camera_1_rgb')
axes[1, 2].imshow(raw_wr); axes[1, 2].set_title('raw observation wrist image')
for ax in axes.ravel():
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle('Raster convention: model image == NPZ raster == mirror of raw observation (see JSON for exact fractions)')
fig.tight_layout(); fig.savefig(FIG / 'geometry_truth_fig1a_raster_convention.png', dpi=110); plt.close(fig)

colors = {'tomato_sauce_obstacle_1': 'red', 'porcelain_mug_1': 'cyan', 'red_coffee_mug_1': 'magenta',
          'white_yellow_mug_1': 'yellow', 'plate_1': 'lime', 'plate_2': 'orange'}
fig, axes = plt.subplots(1, 2, figsize=(16, 8))
for ax, K, T, img, title in ((axes[0], K0, T0, npz_ext, 'camera_0 (external) + projected truth'),
                             (axes[1], K1, T1, npz_wr, 'camera_1 (wrist) + projected truth')):
    ax.imshow(img)
    for obj in BDDL_OBJECTS:
        L = layout[obj]
        zb = rasterize_depth(L['verts_world'], L['faces'], K, T, (512, 512))
        sil = np.isfinite(zb)
        if sil.any():
            ax.contour(sil.astype(float), levels=[.5], colors=[colors[obj]], linewidths=1.2)
            uv, z = project(L['pos'][None], K, T)
            if z[0] > 0 and 0 <= uv[0, 0] < 512 and 0 <= uv[0, 1] < 512:
                ax.plot(uv[0, 0], uv[0, 1], '+', color=colors[obj], ms=12, mew=2)
    (x0, x1), (y0, y1), ztop = table_region()
    corners = np.array([[x0, y0, ztop], [x0, y1, ztop], [x1, y1, ztop], [x1, y0, ztop], [x0, y0, ztop]])
    uv, z = project(corners, K, T)
    if (z > 0).all():
        ax.plot(uv[:, 0], uv[:, 1], 'w--', lw=1)
    ax.set_xlim(0, 511); ax.set_ylim(511, 0); ax.set_title(title)
axes[0].plot(174, 263, 'x', color='red', ms=12, mew=2, label='model pixel [174,263]')
axes[0].legend(loc='lower right')
fig.suptitle('Projected ground-truth meshes (initial_state.npy poses, mugs at truth_terminal origins) on the NPZ rasters — no mirroring applied')
fig.tight_layout(); fig.savefig(FIG / 'geometry_truth_fig1b_truth_projection_overlay.png', dpi=110); plt.close(fig)

(x0, x1), (y0, y1), ztop = table_region()
out['table_region_world'] = {'x': [x0, x1], 'y': [y0, y1], 'top_z': ztop}
out['layout_truth'] = {k: {'pos': v['pos'].tolist(), 'quat_wxyz': v['quat_wxyz'].tolist(), 'z_source': v['z_source'],
                           'initial_pos': v['initial_pos'].tolist(),
                           'mesh_bbox_world_min': v['verts_world'].min(0).tolist(),
                           'mesh_bbox_world_max': v['verts_world'].max(0).tolist(),
                           'collision_bbox_world_min': v['collision_corners_world'].min(0).tolist(),
                           'collision_bbox_world_max': v['collision_corners_world'].max(0).tolist()} for k, v in layout.items()}
jdump(out, RES / 'geometry_truth_raster.json')
print(json.dumps(json.loads((RES / 'geometry_truth_raster.json').read_text()), indent=1))
