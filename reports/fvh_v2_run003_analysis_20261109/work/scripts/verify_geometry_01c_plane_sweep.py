"""verify_geometry_01c_plane_sweep.py -- image-only test of the RENDERED table height.

Two calibrated views (external, wrist) see the same wood texture.  For a hypothesised horizontal plane z = z0 the
plane-induced mapping external pixel -> world -> wrist pixel is exact; the photo-consistency (NCC of high-passed
grey values) peaks at the true rendered height.  No mesh, no depth network, no simulator is used for the score;
truth object silhouettes are only used to mask non-table pixels.
Hypotheses of interest: 0.43676 (collision-box top, where objects rest) vs 0.42492 (flat top of the visual mesh).
"""
import sys
from pathlib import Path
import numpy as np
from scipy import ndimage
sys.path.insert(0, str(Path(__file__).parent))
import verify_geometry_lib as L

init = L.decode_initial_state(); term = L.truth_terminal_origins()
COLL_TOP = 0.42492 + 0.01184


def obj_tris(name):
    v, f, corners = L.object_model(name)
    R = L.quat_to_mat(init['objects'][name]['quat_wxyz'])
    p = init['objects'][name]['pos'].copy()
    p[2] = term[name]['origin'][2] if name in term else COLL_TOP - (corners @ R.T)[:, 2].min()
    return (v @ R.T + p)[f]


TRIS = [obj_tris(n) for n in L.OBJECTS]
out = {}
for rev in (2, 10, 18):
    scene, row = L.load_scene_by_revision(rev)
    K0, T0 = L.cam_K_T(scene, 0); K1, T1 = L.cam_K_T(scene, 1)
    g0 = scene['camera_0_rgb'].astype(float).mean(2)
    g1 = ndimage.gaussian_filter(scene['camera_1_rgb'].astype(float).mean(2), 1.0)
    obj0 = np.zeros(L.SHAPE, bool); obj1 = np.zeros(L.SHAPE, bool)
    for tri in TRIS:
        z, _ = L.rasterize(tri, 0, K0, T0); obj0 |= np.isfinite(z)
        z, _ = L.rasterize(tri, 0, K1, T1); obj1 |= np.isfinite(z)
    obj0 = ndimage.binary_dilation(obj0, iterations=6)
    bad1 = ndimage.binary_dilation(obj1, iterations=8)
    # wrist: gripper/hand pixels are dark grey; exclude by colour (table is brown: R clearly > B) and dilate
    rgb1 = scene['camera_1_rgb'].astype(int)
    brown1 = (rgb1[..., 0] - rgb1[..., 2] > 12)
    bad1 |= ndimage.binary_dilation(~brown1, iterations=6)
    rgb0 = scene['camera_0_rgb'].astype(int)
    brown0 = (rgb0[..., 0] - rgb0[..., 2] > 12)
    ok0 = ~obj0 & ndimage.binary_erosion(brown0, iterations=4)
    vv, uu = np.mgrid[0:512, 0:512].astype(float)
    o, d = L.pixel_ray_world(uu, vv, K0, T0)
    hp0 = g0 - ndimage.gaussian_filter(g0, 4.0)
    scores = []
    zs = np.round(np.arange(0.400, 0.4701, 0.001), 4)
    zs = np.unique(np.r_[zs, 0.42492, 0.43676])
    for z0 in zs:
        s = (z0 - o[2]) / d[..., 2]
        P = o + d * s[..., None]
        u1, v1, zc = L.world_to_pixel(P.reshape(-1, 3), K1, T1)
        u1 = u1.reshape(L.SHAPE); v1 = v1.reshape(L.SHAPE); zc = zc.reshape(L.SHAPE)
        inside = (zc > 0) & (u1 >= 2) & (u1 <= 509) & (v1 >= 2) & (v1 <= 509)
        warped = ndimage.map_coordinates(g1, [np.where(inside, v1, 0), np.where(inside, u1, 0)], order=1)
        badw = ndimage.map_coordinates(bad1.astype(float), [np.where(inside, v1, 0), np.where(inside, u1, 0)], order=1) > 0.01
        m = ok0 & inside & ~badw
        m = ndimage.binary_erosion(m, iterations=3)
        if m.sum() < 2000:
            scores.append((z0, np.nan, int(m.sum()))); continue
        w = np.where(m, warped, 0.0)
        # masked high-pass of the warped wrist image (normalised convolution so the mask border does not leak)
        num = ndimage.gaussian_filter(w, 4.0); den = ndimage.gaussian_filter(m.astype(float), 4.0)
        hpw = warped - num / np.maximum(den, 1e-6)
        a = hp0[m] - hp0[m].mean(); b = hpw[m] - hpw[m].mean()
        scores.append((float(z0), float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())), int(m.sum())))
    sc = np.array(scores)
    k = int(np.nanargmax(sc[:, 1]))
    # parabolic refinement of the peak on the regular 1 mm grid
    reg = sc[np.isclose((sc[:, 0] * 1000) % 1, 0, atol=1e-6) | np.isclose((sc[:, 0] * 1000) % 1, 1, atol=1e-6)]
    kk = int(np.nanargmax(reg[:, 1]))
    if 0 < kk < len(reg) - 1:
        y0, y1, y2 = reg[kk - 1, 1], reg[kk, 1], reg[kk + 1, 1]
        peak = reg[kk, 0] + 0.001 * 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    else:
        peak = reg[kk, 0]
    get = lambda z: float(sc[np.argmin(np.abs(sc[:, 0] - z)), 1])
    out[row['frame_id']] = {'rev': rev, 'ncc_peak_z': float(peak), 'ncc_at_peak': float(reg[kk, 1]), 'ncc_at_visual_top_0.42492': get(0.42492),
                            'ncc_at_collision_top_0.43676': get(0.43676), 'n_pixels_at_peak': int(reg[kk, 2]),
                            'curve': [[float(a), None if np.isnan(b) else float(b), int(c)] for a, b, c in sc]}
    print(f"frame {row['frame_id']}: NCC peak at z = {peak:.4f} (NCC {reg[kk, 1]:.3f}, n={int(reg[kk, 2])});  NCC(0.42492) = {get(0.42492):.3f}  NCC(0.43676) = {get(0.43676):.3f}")
    print('   curve:', ' '.join(f'{a:.3f}:{b:.2f}' for a, b, c in sc[::4]))
L.dump_json(out, L.RES / 'verify_geometry_01c_plane_sweep.json')
