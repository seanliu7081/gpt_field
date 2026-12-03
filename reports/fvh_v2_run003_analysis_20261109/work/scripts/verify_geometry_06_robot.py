"""verify_geometry_06_robot.py -- claim 3: external DA3 on robot pixels vs my exact robot visual meshes.

Per frame (0, 4, 46, 60; rev 2/4/10/18) and for both cameras: DA3 minus true depth on pixels whose first true surface is
the robot, overall and per robot body.  'Hand' = link5, link6, link7, right_gripper(hand), fingers; 'shoulder/base' =
link0, link1, link2 (link3/link4 reported separately).
"""
import json
import sys
from pathlib import Path
import numpy as np
from scipy import ndimage
sys.path.insert(0, str(Path(__file__).parent))
import verify_geometry_lib as L

meta = json.loads((L.RES / 'verify_geometry_03_truth_maps.json').read_text())
BODIES = meta['robot_bodies']
out = {'robot_bodies': BODIES, 'frames': {}}


def st(e, t=None):
    r = {'n': int(len(e)), 'median_mm': float(np.median(e) * 1000), 'q25_mm': float(np.quantile(e, .25) * 1000), 'q75_mm': float(np.quantile(e, .75) * 1000),
         'p10_mm': float(np.quantile(e, .1) * 1000), 'p90_mm': float(np.quantile(e, .9) * 1000), 'rms_mm': float(np.sqrt((e ** 2).mean()) * 1000),
         'frac_abs_le_20mm': float((np.abs(e) <= .02).mean()), 'n_abs_le_20mm': int((np.abs(e) <= .02).sum()), 'frac_abs_le_26mm': float((np.abs(e) <= .026).mean())}
    if t is not None:
        r['true_depth_median_m'] = float(np.median(t)); r['da3_median_m'] = float(np.median(t + e)); r['ratio_median'] = float(np.median((t + e) / t))
    return r


for rev in (2, 4, 10, 18):
    scene, row = L.load_scene_by_revision(rev)
    frame = row['frame_id']
    fr = {'rev': rev}
    for ci, view in ((0, 'external'), (1, 'wrist')):
        d = scene[f'camera_{ci}_depth_m'].astype(float)
        t = np.load(L.RES / f'verify_geometry_truth_rev{rev}_cam{ci}.npz')
        lab, zt = t['lab'], t['z']
        valid = np.isfinite(d) & (d > 0)
        rob = (lab >= 20) & (lab < 40) & valid
        e = (d - zt)
        res = {'all_robot_pixels': st(e[rob], zt[rob]), 'robot_pixels_total_incl_invalid_depth': int(((lab >= 20) & (lab < 40)).sum())}
        interior = ndimage.binary_erosion((lab >= 20) & (lab < 40), iterations=3) & valid
        res['robot_interior_eroded3px'] = st(e[interior], zt[interior]) if interior.sum() > 20 else {'n': int(interior.sum())}
        by = {}
        for i, b in enumerate(BODIES):
            m = (lab == 20 + i) & valid
            if m.sum() >= 20:
                by[b] = st(e[m], zt[m])
        res['by_body'] = by
        hand = np.isin(lab, [20 + BODIES.index(b) for b in ('link5', 'link6', 'link7', 'right_gripper', 'leftfinger', 'rightfinger') if b in BODIES]) & valid
        shoulder = np.isin(lab, [20 + BODIES.index(b) for b in ('link0', 'link1', 'link2')]) & valid
        if hand.sum() >= 20:
            res['hand_group_link5_6_7_gripper_fingers'] = st(e[hand], zt[hand])
        if shoulder.sum() >= 20:
            res['shoulder_base_group_link0_1_2'] = st(e[shoulder], zt[shoulder])
        fr[view] = res
        a = res['all_robot_pixels']
        print(f"frame {frame:2d} {view:8s} robot px {a['n']:6d}: DA3-true median {a['median_mm']:+7.1f} [q25 {a['q25_mm']:+.0f}, q75 {a['q75_mm']:+.0f}] p10 {a['p10_mm']:+.0f} rms {a['rms_mm']:.0f}; "
              f"within 20 mm: {a['n_abs_le_20mm']} px = {a['frac_abs_le_20mm']*100:.3f} %")
        for b, s in by.items():
            print(f"      {b:14s} n={s['n']:6d} true {s['true_depth_median_m']:.3f} m, DA3 {s['da3_median_m']:.3f} m, median err {s['median_mm']:+7.1f} mm [q25 {s['q25_mm']:+.0f}, q75 {s['q75_mm']:+.0f}] within20 {s['frac_abs_le_20mm']*100:.2f} %")
        for k in ('hand_group_link5_6_7_gripper_fingers', 'shoulder_base_group_link0_1_2'):
            if k in res:
                s = res[k]
                print(f"      >> {k}: n={s['n']} median {s['median_mm']:+.1f} mm [q25 {s['q25_mm']:+.0f}, q75 {s['q75_mm']:+.0f}]")
    out['frames'][frame] = fr
L.dump_json(out, L.RES / 'verify_geometry_06_robot.json')
