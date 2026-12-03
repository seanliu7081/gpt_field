"""Task 6: collect all numbers into one summary table; add the red-mug pose check (SAM IoU at frame 60) and
the 3-D lift error a 'model points, harness measures' scheme would inherit from DA3 (frame 0)."""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from geometry_truth_common import *  # noqa

R = {name: json.loads((RES / f'geometry_truth_{name}.json').read_text()) for name in ('raster', 'table_plane', 'objects', 'handle', 'robot', 'robot_mesh')}
S = {}

# red mug pose check: truth silhouette vs SAM red_mug candidate at frame 60 (rev 18)
scene = load_scene(18); sn = snapshot_for_rev(18); layout = truth_layout()
K0, T0 = camera(scene, 0)
cand = [c for c in sn['candidate_masks'] if c['target_id'] == 'red_mug'][0]
sam = unpack_mask(scene, cand['mask_bits_key'])
zb = rasterize_depth(layout['red_coffee_mug_1']['verts_world'], layout['red_coffee_mug_1']['faces'], K0, T0, (512, 512))
sil = np.isfinite(zb)
S['red_mug_pose_check_frame60'] = {'sam_candidate': cand['candidate_id'], 'sam_px': int(sam.sum()), 'truth_silhouette_px': int(sil.sum()),
                                   'iou': float((sam & sil).sum() / (sam | sil).sum()), 'iou_mirror_lr': float((sam & sil[:, ::-1]).sum() / max(1, (sam | sil[:, ::-1]).sum()))}
# can pose check: colour-based (the can is the only red/orange+green striped object at the left); use the external 'can' region box from the plan
zb_can = rasterize_depth(layout['tomato_sauce_obstacle_1']['verts_world'], layout['tomato_sauce_obstacle_1']['faces'], K0, T0, (512, 512))
sil_can = np.isfinite(zb_can)
r_, c_ = np.nonzero(sil_can)
S['can_truth_silhouette_bbox_xyxy_frame60'] = [int(c_.min()), int(r_.min()), int(c_.max()), int(r_.max())]
S['can_model_region_box_request1'] = [53, 274, 118, 361]

# 3-D lift error for object pixels (frame 0, both views): DA3 lift vs true surface point on the same ray
scene0 = load_scene(1)
lift = {}
for ci, cam_name in ((0, 'external'), (1, 'wrist')):
    K, T = camera(scene0, ci); d = scene0[f'camera_{ci}_depth_m'].astype(float)
    truth = np.load(RES / f'truth_depth_full_frame0_cam{ci}.npy')
    zo = np.full((512, 512), np.inf)
    for obj in BDDL_OBJECTS:
        zo = rasterize_depth(layout[obj]['verts_world'], layout[obj]['faces'], K, T, (512, 512), zbuf=zo)
    objpx = np.isfinite(zo) & np.isfinite(truth) & (np.abs(zo - truth) < 1e-6) & np.isfinite(d)
    rows, cols = np.nonzero(objpx)
    P_da3 = unproject(np.column_stack((cols, rows)), d[rows, cols], K, T)
    P_true = unproject(np.column_stack((cols, rows)), truth[rows, cols], K, T)
    e3 = np.linalg.norm(P_da3 - P_true, axis=1)
    lift[cam_name] = {'n_object_px': int(objpx.sum()), 'lift_3d_error_mm': {'p50': float(np.median(e3) * 1000), 'p90': float(np.quantile(e3, .9) * 1000),
                      'frac_le_10mm': float((e3 <= .01).mean()), 'frac_le_20mm': float((e3 <= .02).mean()), 'frac_le_30mm': float((e3 <= .03).mean())},
                      'vertical_error_mm': {'p50': float(np.median(P_da3[:, 2] - P_true[:, 2]) * 1000), 'p10': float(np.quantile(P_da3[:, 2] - P_true[:, 2], .1) * 1000),
                                            'p90': float(np.quantile(P_da3[:, 2] - P_true[:, 2], .9) * 1000)}}
S['model_points_harness_lifts_frame0'] = lift

# ---- summary table rows
rows = []
rows.append(['raster', 'model PNG vs NPZ camera_0_rgb / camera_1_rgb', 'exact fraction identical', f"{R['raster']['sent_vs_npz']['external']['identical']['exact_fraction']:.3f} / {R['raster']['sent_vs_npz']['wrist']['identical']['exact_fraction']:.3f}"])
rows.append(['raster', 'raw observation vs NPZ raster', 'exact fraction mirror_lr', f"{R['raster']['raw_observation_vs_npz']['external']['mirror_lr']['exact_fraction']:.3f} / {R['raster']['raw_observation_vs_npz']['wrist']['mirror_lr']['exact_fraction']:.3f}"])
tp = R['raster']['truth_projection']
rows.append(['raster', 'truth mesh silhouette vs SAM mask IoU (identity | mirror)', 'white ext, yellow ext, white wrist, yellow wrist',
             ' ; '.join(f"{tp[k]['iou_mesh_vs_sam_identity']:.2f}|{tp[k]['iou_mesh_vs_sam_mirror_lr']:.2f}" for k in ('external/white', 'external/yellow', 'wrist/white', 'wrist/yellow'))])
for fr, v in R['table_plane']['frames'].items():
    for cam in ('external', 'wrist'):
        g = v[cam]['geometric']
        rows.append(['table', f'frame {fr} {cam}', 'median bias / RMS / |e| p90 [mm]; fit a,b; ratio; DA3 plane tilt',
                     f"{g['bias_median_m']*1000:+.0f} / {g['rms_m']*1000:.0f} / {g['abs_err_p90_m']*1000:.0f}; a={g['fit_pred_eq_a_true_plus_b']['a']:.3f} b={g['fit_pred_eq_a_true_plus_b']['b']*1000:+.0f} mm; {g['ratio_pred_over_true_median']:.3f}; tilt {g['da3_plane_fit_world']['tilt_from_vertical_deg']:.1f} deg, height {g['da3_plane_fit_world']['height_minus_table_m']*1000:+.0f} mm"])
for fr, v in R['objects']['frames'].items():
    for tid, o in v['objects'].items():
        if 'centroid_err_vs_visible_vec_mm' not in o:
            continue
        rows.append(['objects', f'frame {fr} {tid} ({o["n_points"]} pts)', 'centroid err vs visible truth surface xyz [mm]; dist-to-surface p50/p90 [mm]; bottom-table [mm]; top err [mm]',
                     f"({', '.join(f'{x:+.0f}' for x in o['centroid_err_vs_visible_vec_mm'])}); {o['dist_to_true_surface_mm']['median']:.1f}/{o['dist_to_true_surface_mm']['p90']:.1f}; {o['bottom_z_minus_table_mm']:+.0f}; {o['top_z_err_mm']:+.0f}"])
h = R['handle']
rows.append(['handle', 'external ray [174,263]: DA3 vs true mesh hit', 'DA3 - true [mm]; lifted point to nearest handle vertex [mm]; on handle',
             f"{h['external']['da3_minus_true_at_pixel_mm']:+.1f}; {h['lifted_point']['dist_to_nearest_handle_vertex_mm']:.1f}; {h['external']['true_mesh_hit']['on_handle_part']}"])
rows.append(['handle', 'wrist at reprojected pixel', 'true surface along ray; DA3 - true [mm]; predicted - true [mm]',
             f"{h['wrist']['surface_hit_by_reprojected_ray']} ({h['wrist']['true_depth_along_reprojected_ray']['table_camera_z_m']:.3f} m); {h['wrist']['da3_minus_true_at_reprojected_pixel_mm']:+.1f}; {h['wrist']['predicted_minus_true_mm']:+.1f}"])
rows.append(['handle', 'wrist at TRUE handle hit pixel', 'DA3 - true [mm] (tolerance 26.1 mm)', f"{h['wrist']['da3_minus_true_at_true_hit_pixel_mm']:+.1f}"])
for view in ('external', 'wrist'):
    for part in ('handle_pixels', 'body_pixels'):
        g = h[f'{view}_da3_vs_mug_mesh'][part]
        rows.append(['handle', f'{view} DA3 vs porcelain mug mesh: {part}', 'median / p10 / p90 [mm]; ratio', f"{g['median_mm']:+.1f} / {g['p10_mm']:+.1f} / {g['p90_mm']:+.1f}; {g['ratio_median']:.3f}"])
for obj, v in h['per_object_da3_minus_mesh_frame0'].items():
    rows.append(['objects', f'frame 0 DA3 - mesh depth on visible {obj} pixels', 'external median/p10/p90 [mm] (ratio) | wrist',
                 f"{v['external']['median_mm']:+.0f}/{v['external']['p10_mm']:+.0f}/{v['external']['p90_mm']:+.0f} ({v['external']['ratio_median']:.3f}) | " + (f"{v['wrist']['median_mm']:+.0f}/{v['wrist']['p10_mm']:+.0f}/{v['wrist']['p90_mm']:+.0f} ({v['wrist']['ratio_median']:.3f})" if 'median_mm' in v['wrist'] else 'n/a')])
for fr, v in R['robot']['frames'].items():
    g = v['da3_minus_hull_entry_on_robot_px_m']
    rows.append(['robot', f'frame {fr} DA3 - FK hull entry on FK-silhouette pixels', 'median [q25,q75] [mm]; frac < -20 mm; frac within +-26 mm; frac > +26 mm',
                 f"{g['median']*1000:+.0f} [{g['q25']*1000:+.0f},{g['q75']*1000:+.0f}]; {g['frac_nearer_than_minus_20mm']:.2f}; {g['frac_within_pm_26mm']:.3f}; {g['frac_farther_than_plus_26mm']:.2f}"])
for fr, v in R['robot_mesh']['frames'].items():
    for cam in ('external', 'wrist'):
        g = v[cam]
        rows.append(['robot', f'frame {fr} {cam} DA3 - EXACT truth depth', 'robot | object | table | all: median [q25,q75] mm',
                     ' | '.join(f"{g[c]['median_mm']:+.0f} [{g[c]['q25_mm']:+.0f},{g[c]['q75_mm']:+.0f}] (n={g[c]['n_px']})" if 'median_mm' in g[c] else 'n/a' for c in ('robot', 'object', 'table', 'all'))])
    if 'hull_entry_minus_exact_on_robot_px_mm' in v['external']:
        g = v['external']['hull_entry_minus_exact_on_robot_px_mm']
        rows.append(['robot', f'frame {fr} hull entry - exact mesh depth (hull approximation)', 'median [q25,q75] p90 [mm]', f"{g['median']:+.0f} [{g['q25']:+.0f},{g['q75']:+.0f}] {g['p90']:+.0f}"])
S['table_rows'] = rows
jdump(S, RES / 'geometry_truth_summary.json')
print(json.dumps({k: v for k, v in S.items() if k != 'table_rows'}, indent=1))
print('| area | item | metric | value |\n|---|---|---|---|')
for r in rows:
    print('| ' + ' | '.join(r) + ' |')
