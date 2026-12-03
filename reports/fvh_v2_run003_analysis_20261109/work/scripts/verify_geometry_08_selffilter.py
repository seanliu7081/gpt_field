"""verify_geometry_08_selffilter.py -- claim 4: what did the self filter label, and how many saved 'external'
scene points come from robot pixels?  Frames 0 (rev 1 and rev 2), 4, 46, 60.

Source-pixel convention (validated in script 07: re-lift reproduces every saved point to 1e-7 m):
  scene.py:332-342,373,481  point_source_indices = index into the concatenated per-view valid-pixel clouds
  foundation_harness/perception.py:566-571  slices[name] = [offset, offset+len(view.points_world)]
  foundation_vision/geometry.py:152-157     view order = np.nonzero(valid) (row-major)
Truth class of a source pixel comes from MY truth label map (first true surface along that pixel's ray).
"""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import verify_geometry_lib as L

meta = json.loads((L.RES / 'verify_geometry_03_truth_maps.json').read_text())
BODIES = meta['robot_bodies']; BG = meta['background']
rows_all = L.snapshot_rows()
out = {'self_counts_all_revisions': {r['evidence']['revision']: {'frame': r['frame_id'], 'self': r['evidence']['identity_counts']['self'], 'removed': r['evidence']['self_filter']['removed'],
                                                               'robot_query_points': r['evidence']['self_filter']['robot_query_points']} for r in rows_all}, 'revisions': {}}
vals = [v['self'] for v in out['self_counts_all_revisions'].values()]
print('identity_counts.self over all 18 revisions:', vals, 'min', min(vals), 'max', max(vals))


def cls(l):
    return 'object' if 0 <= l < 10 else 'table' if l == 10 else 'robot' if 20 <= l < 40 else 'background' if l >= 40 else 'none'


def src(scene, row, idx):
    slices = row['evidence']['scene_point_view_slices']
    view = np.full(len(idx), -1); rr = np.full(len(idx), -1); cc = np.full(len(idx), -1)
    for k, name in enumerate(('external', 'wrist')):
        lo, hi = slices[name]
        d = scene[f'camera_{k}_depth_m']
        r, c = np.nonzero(np.isfinite(d) & (d > 0))
        assert len(r) == hi - lo
        m = (idx >= lo) & (idx < hi)
        view[m] = k; rr[m] = r[idx[m] - lo]; cc[m] = c[idx[m] - lo]
    return view, rr, cc


for rev in (1, 2, 4, 10, 18):
    scene, row = L.load_scene_by_revision(rev)
    frame = row['frame_id']
    truth = [np.load(L.RES / f'verify_geometry_truth_rev{rev}_cam{ci}.npz') for ci in (0, 1)]
    depth = [scene[f'camera_{ci}_depth_m'].astype(float) for ci in (0, 1)]
    res = {'frame': frame, 'identity_counts_logged': row['evidence']['identity_counts'], 'scene_point_count_logged': row['evidence']['scene_point_count']}
    fam_tab = {}
    for fam, ik in (('external_scene', 'point_source_indices'), ('self', 'self_source_indices'), ('unresolved', 'unresolved_source_indices'), ('disputed', 'disputed_source_indices')):
        idx = scene[ik]
        view, rr, cc = src(scene, row, idx)
        tab = {'n_saved': int(len(idx)), 'n_memory': int((view < 0).sum())}
        for k, vname in enumerate(('external', 'wrist')):
            m = view == k
            labs = truth[k]['lab'][rr[m], cc[m]]
            classes = np.array([cls(l) for l in labs])
            e = (depth[k] - truth[k]['z'])[rr[m], cc[m]]
            vt = {'n': int(m.sum())}
            for c in ('robot', 'table', 'object', 'background'):
                sel = classes == c
                vt[c] = {'n': int(sel.sum())}
                if sel.sum():
                    vt[c]['da3_minus_truth_median_mm'] = float(np.median(e[sel]) * 1000)
                    vt[c]['da3_minus_truth_q25_q75_mm'] = [float(np.quantile(e[sel], .25) * 1000), float(np.quantile(e[sel], .75) * 1000)]
            if fam == 'self':
                vt['pixels_uv_class'] = [[int(c_), int(r_), classes[i], (BODIES[labs[i] - 20] if 20 <= labs[i] < 40 else ''), round(float(e[i] * 1000), 1)] for i, (r_, c_) in enumerate(zip(rr[m], cc[m]))]
            if fam == 'external_scene' and (classes == 'robot').any():
                sel = classes == 'robot'
                bod, cnt = np.unique([BODIES[l - 20] for l in labs[sel]], return_counts=True)
                vt['robot']['by_body'] = {str(a): int(b) for a, b in zip(bod, cnt)}
                P = scene['scene_points'][np.flatnonzero(m)[sel]].astype(float)
                vt['robot']['xyz_min'] = P.min(0); vt['robot']['xyz_max'] = P.max(0)
                vt['robot']['reasons'] = {str(a): int(b) for a, b in zip(*np.unique(scene['point_reason'][np.flatnonzero(m)[sel]], return_counts=True))}
            tab[vname] = vt
        fam_tab[fam] = tab
    res['by_family'] = fam_tab
    # robot source pixels (external view): how were they distributed over the four identities?
    rob_px = int(((truth[0]['lab'] >= 20) & (truth[0]['lab'] < 40) & np.isfinite(depth[0])).sum())
    res['external_robot_pixels_with_valid_depth'] = rob_px
    dist = {f: fam_tab[f]['external']['robot']['n'] for f in fam_tab}
    res['external_view_robot_pixel_points_by_identity'] = dist
    res['self_fraction_of_saved_robot_pixel_points_external_view'] = dist['self'] / max(1, sum(dist.values()))
    # memory points in the saved scene (cannot be attributed to a current pixel)
    of = scene['point_observed_frame_id']
    res['scene_points_observed_frame_histogram'] = {int(a): int(b) for a, b in zip(*np.unique(of, return_counts=True))}
    out['revisions'][rev] = res
    s = fam_tab['self']
    print(f"rev {rev:2d} frame {frame:2d}: self saved {s['n_saved']} (ext {s['external']['n']}: robot {s['external']['robot']['n']}, table {s['external']['table']['n']}, object {s['external']['object']['n']}, bg {s['external']['background']['n']}; "
          f"wrist {s['wrist']['n']}: robot {s['wrist']['robot']['n']}, table {s['wrist']['table']['n']}, object {s['wrist']['object']['n']})")
    e = fam_tab['external_scene']
    print(f"      external scene points: saved {e['n_saved']} (memory {e['n_memory']}); from external view {e['external']['n']}: robot {e['external']['robot']['n']} "
          f"(DA3-true median {e['external']['robot'].get('da3_minus_truth_median_mm', float('nan')):+.0f} mm, bodies {e['external']['robot'].get('by_body')}), table {e['external']['table']['n']}, object {e['external']['object']['n']}, bg {e['external']['background']['n']}; "
          f"from wrist view {e['wrist']['n']}: robot {e['wrist']['robot']['n']} (median {e['wrist']['robot'].get('da3_minus_truth_median_mm', float('nan')):+.0f} mm)")
    print(f"      robot-pixel points (external view) by identity: {dist}; unresolved median err {fam_tab['unresolved']['external']['robot'].get('da3_minus_truth_median_mm', float('nan')):+.0f} mm; "
          f"disputed median {fam_tab['disputed']['external']['robot'].get('da3_minus_truth_median_mm', float('nan')):+.0f} mm; observed-frame histogram {res['scene_points_observed_frame_histogram']}")
    for k in ('external', 'wrist'):
        if s[k]['n']:
            print('      self pixels', k, s[k]['pixels_uv_class'])
L.dump_json(out, L.RES / 'verify_geometry_08_selffilter.json')
