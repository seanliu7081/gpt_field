"""verify_geometry_09_lift.py -- claim 5: 3-D error of a single-view DA3 lift of object pixels, raw and after an affine
calibration against the table plane.  Frames 0 (rev 2), 4, 46, 60; both cameras.

Object pixels: first true surface (my truth map) is one of the six objects, DA3 depth valid.
Error definitions (both reported):
  along_ray   |P_DA3 - P_true| on the same pixel ray = |dz| * |K^-1 [u,v,1]|          (the analyst's definition)
  to_surface  exact distance from the lifted point to the nearest point of that object's TRUE mesh
Calibrations (fit DA3 = a*t + b on table pixels, then use (DA3 - b)/a):
  cal_collision  t = analytic plane z=0.43676 on the central collision rectangle (what the analyst did / what a harness
                 that believes the support height would do)
  cal_rendered   t = rendered table surface (my truth map, table label)
"""
import json
import sys
from pathlib import Path
import numpy as np
from scipy import ndimage
sys.path.insert(0, str(Path(__file__).parent))
import verify_geometry_lib as L

init = L.decode_initial_state(); term = L.truth_terminal_origins()
Z_COLL = 0.42492 + 0.01184
OBJ_TRIS = []
for n in L.OBJECTS:
    v, f, corners = L.object_model(n)
    R = L.quat_to_mat(init['objects'][n]['quat_wxyz'])
    p = init['objects'][n]['pos'].copy()
    p[2] = term[n]['origin'][2] if n in term else Z_COLL - (corners @ R.T)[:, 2].min()
    OBJ_TRIS.append((v @ R.T + p)[f])


def q(e):
    return {'n': int(len(e)), 'p50_mm': float(np.median(e) * 1000), 'p90_mm': float(np.quantile(e, .9) * 1000), 'p75_mm': float(np.quantile(e, .75) * 1000),
            'frac_le_10mm': float((e <= .01).mean()), 'frac_le_20mm': float((e <= .02).mean()), 'frac_le_30mm': float((e <= .03).mean())}


def signed(e):
    return {'median_mm': float(np.median(e) * 1000), 'q25_mm': float(np.quantile(e, .25) * 1000), 'q75_mm': float(np.quantile(e, .75) * 1000), 'abs_p90_mm': float(np.quantile(np.abs(e), .9) * 1000)}


out = {'frames': {}}
rng = np.random.default_rng(0)
for rev in (2, 4, 10, 18):
    scene, row = L.load_scene_by_revision(rev)
    frame = row['frame_id']
    fr = {'rev': rev}
    for ci, view in ((0, 'external'), (1, 'wrist')):
        K, T = L.cam_K_T(scene, ci)
        d = scene[f'camera_{ci}_depth_m'].astype(float)
        t = np.load(L.RES / f'verify_geometry_truth_rev{rev}_cam{ci}.npz')
        lab, zt = t['lab'], t['z']
        valid = np.isfinite(d) & (d > 0)
        objm = (lab >= 0) & (lab < 10) & valid
        vv, uu = np.mgrid[0:512, 0:512]
        rn = L.ray_norm(uu, vv, K)
        # calibrations
        zc, Pc = L.plane_z_depth(K, T, Z_COLL)
        x0, x1, y0, y1 = -0.25 - 0.44432, -0.25 + 0.44432, 0.25 - 0.19761 - 0.67171, 0.25 - 0.19761 + 0.67171
        on = np.isfinite(zc) & (Pc[..., 0] > x0) & (Pc[..., 0] < x1) & (Pc[..., 1] > y0) & (Pc[..., 1] < y1)
        nearer = (((lab >= 0) & (lab < 10)) | ((lab >= 20) & (lab < 40))) & (zt <= zc)      # an object / the robot is in front of the collision plane
        tab_c = on & ~nearer & valid
        tab_r = (lab == 10) & valid
        fits = {}
        for name, m, tt in (('cal_collision', tab_c, zc), ('cal_rendered', tab_r, zt)):
            A = np.column_stack((tt[m], np.ones(int(m.sum()))))
            a, b = np.linalg.lstsq(A, d[m], rcond=None)[0]
            fits[name] = {'a': float(a), 'b_mm': float(b * 1000), 'n_table_px': int(m.sum()), 'ratio_median': float(np.median(d[m] / tt[m]))}
        variants = {'raw': d, 'cal_collision': (d - fits['cal_collision']['b_mm'] / 1000) / fits['cal_collision']['a'],
                    'cal_rendered': (d - fits['cal_rendered']['b_mm'] / 1000) / fits['cal_rendered']['a'],
                    'scale_collision': d / fits['cal_collision']['ratio_median'], 'scale_rendered': d / fits['cal_rendered']['ratio_median']}
        res = {'table_fits': fits, 'n_object_px': int(objm.sum())}
        interior = ndimage.binary_erosion((lab >= 0) & (lab < 10), iterations=2) & objm
        # do not let erosion merge across different objects: require same label in the 5x5 neighbourhood
        same = (ndimage.maximum_filter(lab, 5) == lab) & (ndimage.minimum_filter(lab, 5) == lab)
        interior &= same
        res['n_object_interior_px'] = int(interior.sum())
        for name, dep in variants.items():
            e = (dep - zt)
            r = {'along_ray_all': q(np.abs(e[objm]) * rn[objm]), 'along_ray_interior': q(np.abs(e[interior]) * rn[interior]), 'signed_depth_error_all': signed(e[objm])}
            # exact distance to the true mesh of the same object (sample up to 1500 px per object for speed)
            dist_all = []
            per_obj = {}
            for k, name_o in enumerate(L.OBJECTS):
                rr, cc = np.nonzero(objm & (lab == k))
                if len(rr) == 0:
                    continue
                if len(rr) > 1500:
                    sel = rng.choice(len(rr), 1500, replace=False); rs, cs = rr[sel], cc[sel]
                    w = len(rr) / 1500
                else:
                    rs, cs = rr, cc; w = 1.0
                P = L.pixel_to_world(cs.astype(float), rs.astype(float), dep[rs, cs], K, T)
                dd, _, _ = L.closest_on_triangles(P, OBJ_TRIS[k])
                dist_all.append((dd, np.full(len(dd), w)))
                ee = (dep - zt)[rr, cc]
                per_obj[name_o] = {'n_px': int(len(rr)), 'signed_depth_median_mm': float(np.median(ee) * 1000), 'along_ray_p50_mm': float(np.median(np.abs(ee) * rn[rr, cc]) * 1000),
                                   'to_surface_p50_mm': float(np.median(dd) * 1000), 'to_surface_p90_mm': float(np.quantile(dd, .9) * 1000)}
            dd = np.concatenate([x[0] for x in dist_all]); ww = np.concatenate([x[1] for x in dist_all])
            order = np.argsort(dd); cw = np.cumsum(ww[order]) / ww.sum()
            r['to_surface_all'] = {'p50_mm': float(dd[order][np.searchsorted(cw, .5)] * 1000), 'p90_mm': float(dd[order][np.searchsorted(cw, .9)] * 1000),
                                   'frac_le_20mm': float(ww[dd <= .02].sum() / ww.sum()), 'frac_le_10mm': float(ww[dd <= .01].sum() / ww.sum()), 'n_sampled': int(len(dd))}
            r['per_object'] = per_obj
            res[name] = r
        fr[view] = res
        a = res['raw']; c = res['cal_collision']; g = res['cal_rendered']
        print(f"frame {frame:2d} {view:8s} object px {res['n_object_px']} | RAW along-ray p50 {a['along_ray_all']['p50_mm']:.1f} p90 {a['along_ray_all']['p90_mm']:.1f} (<=20mm {a['along_ray_all']['frac_le_20mm']:.2f}); "
              f"interior p50 {a['along_ray_interior']['p50_mm']:.1f} p90 {a['along_ray_interior']['p90_mm']:.1f}; to-surface p50 {a['to_surface_all']['p50_mm']:.1f} p90 {a['to_surface_all']['p90_mm']:.1f} (<=20mm {a['to_surface_all']['frac_le_20mm']:.2f}); signed median {a['signed_depth_error_all']['median_mm']:+.1f}")
        print(f"           cal vs COLLISION plane (a={res['table_fits']['cal_collision']['a']:.3f}, b={res['table_fits']['cal_collision']['b_mm']:+.0f} mm): along-ray p50 {c['along_ray_all']['p50_mm']:.1f} p90 {c['along_ray_all']['p90_mm']:.1f} (<=20mm {c['along_ray_all']['frac_le_20mm']:.2f}); to-surface p50 {c['to_surface_all']['p50_mm']:.1f} p90 {c['to_surface_all']['p90_mm']:.1f}; signed median {c['signed_depth_error_all']['median_mm']:+.1f}")
        print(f"           cal vs RENDERED table  (a={res['table_fits']['cal_rendered']['a']:.3f}, b={res['table_fits']['cal_rendered']['b_mm']:+.0f} mm): along-ray p50 {g['along_ray_all']['p50_mm']:.1f} p90 {g['along_ray_all']['p90_mm']:.1f} (<=20mm {g['along_ray_all']['frac_le_20mm']:.2f}); to-surface p50 {g['to_surface_all']['p50_mm']:.1f} p90 {g['to_surface_all']['p90_mm']:.1f}; signed median {g['signed_depth_error_all']['median_mm']:+.1f}")
        if frame == 0:
            for o, s in a['per_object'].items():
                print(f"              raw {o:26s} n={s['n_px']:6d} signed median {s['signed_depth_median_mm']:+6.1f} mm, along-ray p50 {s['along_ray_p50_mm']:5.1f}, to-surface p50 {s['to_surface_p50_mm']:5.1f} p90 {s['to_surface_p90_mm']:5.1f}")
    out['frames'][frame] = fr
L.dump_json(out, L.RES / 'verify_geometry_09_lift.json')
