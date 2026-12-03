"""verify_geometry_07_vetoes.py -- claim 3 (second half): the conflict points logged in the step-4/46/49 vetoes.

(1) validates the point_source_indices convention (scene.py:332-373 / perception.py:566-571 / geometry.py:152-157):
    index i in [lo,hi) of view k -> (rows, cols) = np.nonzero(valid depth)[i-lo]; re-lifting that pixel with its stored
    depth must reproduce the saved point.
(2) matches every point quoted in events.jsonl candidate_unavailable (steps 4, 46, 49) to a saved point, maps it to
    its source pixel and labels the pixel with MY truth map.
(3) labels every saved external scene point lying in the logged conflict cells (2 cm cells, V1 motion.py:259).
"""
import json
import sys
from pathlib import Path
import numpy as np
from scipy import ndimage
sys.path.insert(0, str(Path(__file__).parent))
import verify_geometry_lib as L

meta = json.loads((L.RES / 'verify_geometry_03_truth_maps.json').read_text())
BODIES = meta['robot_bodies']; BG = meta['background']


def label_name(l):
    if l < 0:
        return 'none'
    if l < 10:
        return 'object:' + L.OBJECTS[l]
    if l == 10:
        return 'table'
    if l < 40:
        return 'robot:' + BODIES[l - 20]
    return 'background:' + BG[l - 40]


def source_pixels(scene, row, idx):
    """source index -> (view ordinal, row, col); -1 for memory points."""
    slices = row['evidence']['scene_point_view_slices']
    view = np.full(len(idx), -1); rr = np.full(len(idx), -1); cc = np.full(len(idx), -1)
    for k, name in enumerate(('external', 'wrist')):
        lo, hi = slices[name]
        d = scene[f'camera_{k}_depth_m']
        r, c = np.nonzero(np.isfinite(d) & (d > 0))
        assert len(r) == hi - lo, (name, len(r), hi - lo)
        m = (idx >= lo) & (idx < hi)
        view[m] = k; rr[m] = r[idx[m] - lo]; cc[m] = c[idx[m] - lo]
    return view, rr, cc


def relift(scene, view, rr, cc):
    P = np.full((len(view), 3), np.nan)
    for k in (0, 1):
        m = view == k
        if m.any():
            K, T = L.cam_K_T(scene, k)
            P[m] = L.pixel_to_world(cc[m].astype(float), rr[m].astype(float), scene[f'camera_{k}_depth_m'][rr[m], cc[m]].astype(float), K, T)
    return P


out = {'convention_check': {}, 'steps': {}}
events = [json.loads(l) for l in (L.RUN / 'trial/foundation_vision_harness_V2/events.jsonl').read_text().splitlines()]
STEP_REV = {4: 4, 46: 10, 49: 14}

# ---- (1) convention check on every revision used
for rev in (2, 4, 10, 14, 18):
    scene, row = L.load_scene_by_revision(rev)
    chk = {}
    for fam, pk, ik in (('scene', 'scene_points', 'point_source_indices'), ('unresolved', 'unresolved_points', 'unresolved_source_indices'),
                        ('disputed', 'disputed_points', 'disputed_source_indices'), ('self', 'self_points', 'self_source_indices')):
        pts = scene[pk].astype(float); idx = scene[ik]
        view, rr, cc = source_pixels(scene, row, idx)
        P = relift(scene, view, rr, cc)
        has = view >= 0
        err = np.linalg.norm(P[has] - pts[has], axis=1)
        chk[fam] = {'n': int(len(idx)), 'n_with_source': int(has.sum()), 'n_memory_minus1': int((idx < 0).sum()), 'max_relift_error_m': float(err.max()) if has.any() else None,
                    'n_external_view': int((view == 0).sum()), 'n_wrist_view': int((view == 1).sum())}
    out['convention_check'][rev] = chk
    print('rev', rev, 'frame', row['frame_id'], {k: (v['n'], v['n_with_source'], v['max_relift_error_m']) for k, v in chk.items()})

# ---- (2)+(3) veto points
for step, rev in STEP_REV.items():
    scene, row = L.load_scene_by_revision(rev)
    ev = [e for e in events if e['event'] == 'candidate_unavailable' and e['step'] == step][0]
    counts_match = ev['evidence']['scene_identity_counts'] == row['evidence']['identity_counts']
    K0, T0 = L.cam_K_T(scene, 0)
    d0 = scene['camera_0_depth_m'].astype(float); d1 = scene['camera_1_depth_m'].astype(float)
    t0 = np.load(L.RES / f'verify_geometry_truth_rev{rev}_cam0.npz'); t1 = np.load(L.RES / f'verify_geometry_truth_rev{rev}_cam1.npz')
    robot_sil0 = (t0['lab'] >= 20) & (t0['lab'] < 40)
    dist_to_robot_px = ndimage.distance_transform_edt(~robot_sil0)
    fams = {}
    for fam, pk, ik in (('external', 'scene_points', 'point_source_indices'), ('unresolved', 'unresolved_points', 'unresolved_source_indices')):
        pts = scene[pk].astype(float); idx = scene[ik]
        view, rr, cc = source_pixels(scene, row, idx)
        fams[fam] = (pts, idx, view, rr, cc)
    quoted = []
    cells = set()
    for opt in ev['evidence']['rejected_options']:
        det = opt['detail']
        for ex in det.get('examples', []):
            quoted.append(('external', opt['reason'], ex['part'], ex.get('reason'), tuple(ex['point_world_m']), ex.get('sigma_m'), ex.get('overlap_m')))
        for en in det.get('entered', []):
            quoted.append(('unresolved', opt['reason'], en['part'], en.get('reason'), tuple(en['point_world_m']), None, None))
        for key in det.get('conflicts', {}):
            part, cell = key.split('|cell:')
            cells.add((part, tuple(int(x) for x in cell.split(','))))
    uniq = {}
    for q in quoted:
        uniq.setdefault((q[0], q[4]), q)
    recs = []
    for (fam, pw), q in uniq.items():
        pts, idx, view, rr, cc = fams[fam]
        dd = np.linalg.norm(pts - np.array(pw), axis=1)
        k = int(np.argmin(dd))
        rec = {'family': fam, 'option_reason': q[1], 'part': q[2], 'point_reason': q[3], 'point_world_m': list(pw), 'matched_saved_point_distance_mm': float(dd[k] * 1000),
               'source_index': int(idx[k]), 'view': ['external', 'wrist'][view[k]] if view[k] >= 0 else 'memory', 'pixel_uv': [int(cc[k]), int(rr[k])], 'sigma_m': q[5], 'overlap_m': q[6]}
        if fam == 'unresolved':
            rec['stored_reason'] = str(scene['unresolved_reason'][k]); rec['stored_ray_residual_m'] = float(scene['unresolved_ray_residual_m'][k])
        else:
            rec['stored_reason'] = str(scene['point_reason'][k]); rec['stored_support'] = int(scene['point_support'][k]); rec['observed_frame_id'] = int(scene['point_observed_frame_id'][k])
        if view[k] >= 0:
            tm = t0 if view[k] == 0 else t1
            dm = d0 if view[k] == 0 else d1
            r_, c_ = rr[k], cc[k]
            l = int(tm['lab'][r_, c_])
            rec.update(truth_label=label_name(l), truth_depth_m=float(tm['z'][r_, c_]), da3_depth_m=float(dm[r_, c_]), da3_minus_truth_mm=float((dm[r_, c_] - tm['z'][r_, c_]) * 1000),
                       rgb=scene[f'camera_{view[k]}_rgb'][r_, c_].tolist(), is_robot_pixel=bool(20 <= l < 40))
            if view[k] == 0:
                rec['pixel_distance_to_robot_silhouette_px'] = float(dist_to_robot_px[r_, c_])
                zr = t0['zrobot'][r_, c_]
                rec['exact_robot_depth_at_pixel_m'] = None if not np.isfinite(zr) else float(zr)
        recs.append(rec)
        print(f"step {step} {fam:10s} {q[2]:16s} pt {np.round(pw, 4)} -> {rec['view']} px {rec['pixel_uv']} match {rec['matched_saved_point_distance_mm']:.4f} mm | truth {rec.get('truth_label')} "
              f"true z {rec.get('truth_depth_m', float('nan')):.4f} DA3 {rec.get('da3_depth_m', float('nan')):.4f} err {rec.get('da3_minus_truth_mm', float('nan')):+.1f} mm | stored reason {rec['stored_reason']} rgb {rec.get('rgb')}")
    # (3) all saved external scene points in the conflict cells
    pts, idx, view, rr, cc = fams['external']
    cell_of = np.floor(pts / 0.02).astype(int)
    cell_recs = []
    for part, cell in sorted(cells):
        m = np.flatnonzero((cell_of == np.array(cell)).all(1))
        labs = []
        errs = []
        for k in m:
            if view[k] == 0:
                l = int(t0['lab'][rr[k], cc[k]]); labs.append(label_name(l)); errs.append(float((d0[rr[k], cc[k]] - t0['z'][rr[k], cc[k]]) * 1000))
            elif view[k] == 1:
                l = int(t1['lab'][rr[k], cc[k]]); labs.append('wrist/' + label_name(l)); errs.append(float((d1[rr[k], cc[k]] - t1['z'][rr[k], cc[k]]) * 1000))
            else:
                labs.append('memory'); errs.append(None)
        cell_recs.append({'part': part, 'cell': list(cell), 'n_saved_external_points': int(len(m)), 'pixels_uv': [[int(cc[k]), int(rr[k])] for k in m], 'truth_labels': labs, 'da3_minus_truth_mm': errs})
        print(f"   cell {part}|{cell}: {len(m)} saved point(s); labels {labs}; pixels {[[int(cc[k]), int(rr[k])] for k in m]}; err mm {[None if e is None else round(e, 1) for e in errs]}")
    out['steps'][step] = {'revision': rev, 'frame': row['frame_id'], 'event_at_s': ev['at_s'], 'event_reason': ev['reason'], 'identity_counts_match_revision': bool(counts_match),
                          'quoted_points': recs, 'conflict_cells': cell_recs}
L.dump_json(out, L.RES / 'verify_geometry_07_vetoes.json')
