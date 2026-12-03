"""verify_geometry_04_table.py -- claim 1: DA3 depth error on the table plane, both cameras, frames 0/4/46/60.

Table pixels are picked three ways (all mine):
  S1 'truth_flat_top' : my truth label == table visual mesh, hit on the flat top (|z_world - 0.42492| < 0.2 mm),
                        >= 6 px from any non-table label, depth valid.
  S2 'colour'         : brown-wood pixels by colour only (R-B > 12), eroded 6 px, and (external only) rows >= 150
                        so that the raised far rim is excluded; no mesh used for the selection.
  S3 'analyst_like'   : analytic plane inside the central collision rectangle with a 3 cm inset, outside dilated
                        object / robot silhouettes -- my re-implementation of the analyst's selection.
Truth depth is evaluated for TWO planes on every set:
  rendered  z = 0.42492  (flat top of the visual table mesh; confirmed by the two-view plane sweep, script 01c)
  collision z = 0.43676  (top of the collision box where objects rest; the plane the analyst used)
"""
import sys
from pathlib import Path
import numpy as np
from scipy import ndimage
sys.path.insert(0, str(Path(__file__).parent))
import verify_geometry_lib as L

Z_RENDER = 0.42492
Z_COLL = 0.42492 + 0.01184
out = {'z_rendered_top': Z_RENDER, 'z_collision_top': Z_COLL, 'frames': {}}


def stats(da3, truth):
    e = da3 - truth
    A = np.column_stack((truth, np.ones_like(truth)))
    a, b = np.linalg.lstsq(A, da3, rcond=None)[0]
    # binned-median slope (robust to outliers): medians in 12 equal-count truth bins, straight line through them
    order = np.argsort(truth)
    bins = np.array_split(order, 12)
    tx = np.array([np.median(truth[i]) for i in bins]); dy = np.array([np.median(da3[i]) for i in bins])
    a_r, b_r = np.polyfit(tx, dy, 1)
    return {'n': int(len(e)), 'true_depth_min_m': float(truth.min()), 'true_depth_max_m': float(truth.max()), 'true_depth_median_m': float(np.median(truth)),
            'median_mm': float(np.median(e) * 1000), 'mean_mm': float(e.mean() * 1000), 'rms_mm': float(np.sqrt((e ** 2).mean()) * 1000),
            'p10_mm': float(np.quantile(e, .1) * 1000), 'p90_mm': float(np.quantile(e, .9) * 1000), 'abs_p90_mm': float(np.quantile(np.abs(e), .9) * 1000),
            'frac_abs_le_20mm': float((np.abs(e) <= .02).mean()), 'ols_slope': float(a), 'ols_intercept_mm': float(b * 1000),
            'binned_median_slope': float(a_r), 'binned_median_intercept_mm': float(b_r * 1000), 'ratio_median': float(np.median(da3 / truth)),
            'zero_crossing_true_depth_m': float(b / (1 - a)) if abs(1 - a) > 1e-9 else None}


def plane_fit_world(P):
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    n = vt[-1] * (1 if vt[-1, 2] > 0 else -1)
    return {'tilt_deg': float(np.degrees(np.arccos(np.clip(n[2], -1, 1)))), 'centroid_z': float(c[2]), 'normal': n.tolist(),
            'rms_about_plane_mm': float(np.sqrt((((P - c) @ n) ** 2).mean()) * 1000)}


for rev in (2, 4, 10, 18):
    scene, row = L.load_scene_by_revision(rev)
    frame = row['frame_id']
    out['frames'][frame] = {'rev': rev}
    for ci, view in ((0, 'external'), (1, 'wrist')):
        K, T = L.cam_K_T(scene, ci)
        d = scene[f'camera_{ci}_depth_m'].astype(float)
        valid = np.isfinite(d) & (d > 0)
        truth = np.load(L.RES / f'verify_geometry_truth_rev{rev}_cam{ci}.npz')
        lab, zt = truth['lab'], truth['z']
        zr, Pr = L.plane_z_depth(K, T, Z_RENDER)
        zc, Pc = L.plane_z_depth(K, T, Z_COLL)
        vv, uu = np.mgrid[0:512, 0:512]
        # ---- S1
        Pt = L.pixel_to_world(uu, vv, zt, K, T)
        flat = (lab == 10) & (np.abs(Pt[..., 2] - Z_RENDER) < 2e-4)
        s1 = flat & ~ndimage.binary_dilation(lab != 10, iterations=6) & valid
        # ---- S2 (colour only)
        rgb = scene[f'camera_{ci}_rgb'].astype(int)
        brown = (rgb[..., 0] - rgb[..., 2] > 12) & (rgb.max(2) < 150)
        s2 = ndimage.binary_erosion(brown, iterations=6) & valid
        if ci == 0:
            s2 &= vv >= 150
        # ---- S3 (analyst-like): central collision box rectangle, 3 cm inset, on the COLLISION plane, not occluded
        x0, x1, y0, y1 = -0.25 - 0.44432, -0.25 + 0.44432, 0.25 - 0.19761 - 0.67171, 0.25 - 0.19761 + 0.67171
        inset = 0.03
        on = np.isfinite(zc) & (Pc[..., 0] > x0 + inset) & (Pc[..., 0] < x1 - inset) & (Pc[..., 1] > y0 + inset) & (Pc[..., 1] < y1 - inset)
        objm = ndimage.binary_dilation((lab >= 0) & (lab < 10), iterations=5)
        robm = ndimage.binary_dilation(np.isfinite(truth['zrobot']), iterations=8)
        s3 = on & ~objm & ~robm & valid
        res = {}
        for name, m in (('S1_truth_flat_top', s1), ('S2_colour', s2), ('S3_analyst_like', s3)):
            if m.sum() < 500:
                res[name] = {'n': int(m.sum())}; continue
            r = {'vs_rendered_plane': stats(d[m], zr[m]), 'vs_collision_plane': stats(d[m], zc[m])}
            P = L.pixel_to_world(uu[m], vv[m], d[m], K, T)
            r['da3_plane_fit_world'] = plane_fit_world(P)
            r['da3_plane_height_minus_rendered_mm'] = float((r['da3_plane_fit_world']['centroid_z'] - Z_RENDER) * 1000)
            r['da3_plane_height_minus_collision_mm'] = float((r['da3_plane_fit_world']['centroid_z'] - Z_COLL) * 1000)
            # vertical (world z) error of the lifted points relative to the rendered table surface
            r['lifted_height_minus_rendered_mm'] = L.quantiles_mm(P[:, 2] - Z_RENDER)
            # how many of the selected pixels are NOT flat-top table in my truth (contamination of the selection)
            r['frac_selected_not_truth_flat_top'] = float((~flat[m]).mean())
            res[name] = r
            a, b = r['vs_rendered_plane'], r['vs_collision_plane']
            print(f"f{frame:2d} {view:8s} {name:18s} n={a['n']:6d} depth {a['true_depth_min_m']:.3f}-{a['true_depth_max_m']:.3f} | RENDERED plane: med {a['median_mm']:+6.1f} rms {a['rms_mm']:5.1f} "
                  f"|e|p90 {a['abs_p90_mm']:5.1f} slope {a['ols_slope']:.3f} (binned {a['binned_median_slope']:.3f}) b {a['ols_intercept_mm']:+6.0f} ratio {a['ratio_median']:.3f} | "
                  f"COLLISION plane: med {b['median_mm']:+6.1f} rms {b['rms_mm']:5.1f} |e|p90 {b['abs_p90_mm']:5.1f} slope {b['ols_slope']:.3f} b {b['ols_intercept_mm']:+6.0f} ratio {b['ratio_median']:.3f} "
                  f"| DA3 plane tilt {r['da3_plane_fit_world']['tilt_deg']:.1f} deg, height-rendered {r['da3_plane_height_minus_rendered_mm']:+.1f} mm; not-flat-top {r['frac_selected_not_truth_flat_top']:.3f}")
        # error by true-depth band, rendered plane, S1 (shows where the compression sits)
        m = s1
        e = (d - zr)[m]; t = zr[m]
        edges = np.quantile(t, np.linspace(0, 1, 9))
        res['S1_error_by_true_depth_octile'] = [{'true_depth_lo_m': float(edges[i]), 'true_depth_hi_m': float(edges[i + 1]),
                                                 'median_mm': float(np.median(e[(t >= edges[i]) & (t <= edges[i + 1])]) * 1000)} for i in range(8)]
        out['frames'][frame][view] = res
L.dump_json(out, L.RES / 'verify_geometry_04_table.json')
