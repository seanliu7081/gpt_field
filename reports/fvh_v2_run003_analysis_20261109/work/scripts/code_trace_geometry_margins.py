#!/usr/bin/env python
"""code_trace: margins behind the three logged geometric rejections + identity of the step-4 blocker.

Sources: events.jsonl candidate_unavailable payloads (steps 4, 46, 49), vision NPZ snapshots,
V1 motion.py _check (lines 195-268), V2 motion.py _unknown_check (143-207), V2 scene.py
classify_ray_evidence (210-256, copied verbatim below) and _ray_evidence (267-329).
The FK part loads the frozen source_at_launch modules (pure numpy/scipy, XML + STL parsing; no
simulator, no model).  Nothing under /workspace/gpt_field is written.
"""
import json, sys, importlib
import numpy as np

RUN = '/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003'
VIS = f'{RUN}/trial/foundation_vision_harness_V2/vision'
EV = [json.loads(l) for l in open(f'{RUN}/trial/foundation_vision_harness_V2/events.jsonl')]
SN = [json.loads(l) for l in open(f'{VIS}/snapshots.jsonl')]
COLLISION_MARGIN = .003           # V1 motion.py:40
UNK_SURFACE_MARGIN, UNK_PROX, UNK_POS_ERR_DEFAULT, SCENE_TOL = .002, .015, .02, .0001   # V2 motion.py:29-32

def cu(step):
    return [e for e in EV if e['event'] == 'candidate_unavailable' and e['step'] == step][0]

def nearest(points, p):
    d = np.linalg.norm(np.asarray(points, float) - np.asarray(p), axis=1)
    i = int(np.argmin(d)); return i, float(d[i])

# ------------------------------------------------------------------ external-surface rejections
print('== external surface intersection rule (V1 motion.py:229-253): conflict iff margin + sigma - phi >= 0,')
print('   margin = collision_margin_m(.003) + motion_band (joint-band lever arm, _part_band 181-193); sigma = point_position_error + representation radius (V2 motion.py:83-87)')
for step, npz in ((4, 'scene_000004_frame_000004.npz'), (46, 'scene_000010_frame_000046.npz')):
    z = np.load(f'{VIS}/{npz}', allow_pickle=False)
    ev = cu(step)['evidence']
    seen = set()
    for opt in ev['rejected_options']:
        if opt['reason'] != 'external_or_robot_constraint':
            continue
        for ex in opt['detail']['examples']:
            key = (ex['part'], tuple(np.round(ex['point_world_m'], 6)))
            if key in seen:
                continue
            seen.add(key)
            i, d = nearest(z['scene_points'], ex['point_world_m'])
            infl = COLLISION_MARGIN + ex['motion_band_m'] + ex['sigma_m']
            phi = infl - ex['overlap_m']
            print(f"  step {step:2d} option={opt['option']:17s} part={ex['part']:16s} point={np.round(ex['point_world_m'],4).tolist()} "
                  f"overlap={ex['overlap_m']*1000:6.2f} mm  motion_band={ex['motion_band_m']*1000:5.2f} mm  sigma={ex['sigma_m']*1000:5.2f} mm "
                  f"-> inflation={infl*1000:5.2f} mm, hull surface distance phi={phi*1000:5.2f} mm (point is OUTSIDE the hull by this much)")
            print(f"          NPZ {npz}: nearest scene point dist {d*1e3:.5f} mm, identity={z['point_identity'][i]}, reason={z['point_reason'][i]}, "
                  f"support={z['point_support'][i]}, contradictions={z['point_contradictions'][i]}, source_index={z['point_source_indices'][i]}, "
                  f"position_error={z['point_position_error_m'][i]:.4f}, representation_radius={z['point_representation_radius_m'][i]:.5f} "
                  f"(sum {z['point_position_error_m'][i]+z['point_representation_radius_m'][i]:.5f} = logged sigma {ex['sigma_m']:.5f}), "
                  f"owner='{z['scene_owners'][i]}', observed_frame={z['point_observed_frame_id'][i]}")
    # how many conflict cells and their depth range
    for opt in ev['rejected_options']:
        if opt['reason'] == 'external_or_robot_constraint':
            c = opt['detail']['conflicts']
            print(f"  step {step:2d} option={opt['option']:17s}: {len(c)} conflict cells, depths {min(c.values())*1000:.2f}..{max(c.values())*1000:.2f} mm, parts={sorted({k.split('|')[0] for k in c})}")
            break
    meta = [s for s in SN if s['arrays'] == npz][0]['evidence']
    print(f"  scene_voxel_m after budget coarsening = {meta['scene_voxel_m']:.5f} m (max_scene_points 30000, V1 scene.py:32, coarsen V1 scene.py:97); "
          f"representation_radius_m max = {meta['representation_radius_m']:.4f} m; scene points saved {len(z['scene_points'])} vs external count {meta['identity_counts']['external']}")

# ------------------------------------------------------------------ unresolved swept region (step 49)
print('\n== unresolved_swept_region rule (V2 motion.py:189-206): band = radius + .002; conflict iff end <= band and (start > band or end < start - .0001)')
z = np.load(f'{VIS}/scene_000016_frame_000049.npz', allow_pickle=False)
ev = cu(49)['evidence']
seen = set()
for opt in ev['rejected_options']:
    for ent in opt['detail'].get('entered', []):
        key = tuple(np.round(ent['point_world_m'], 6))
        if key in seen:
            continue
        seen.add(key)
        i, d = nearest(z['unresolved_points'], ent['point_world_m'])
        band = z['unresolved_representation_radius_m'][i] + UNK_SURFACE_MARGIN
        start, end = ent['surface_residual_before_m'], ent['surface_residual_after_m']
        cond = (end <= band) and ((start > band) or (end < start - SCENE_TOL))
        print(f"  option={opt['option']:17s} part={ent['part']:16s} reason={ent['reason']:22s} point={np.round(ent['point_world_m'],4).tolist()} "
              f"start={start*1000:.3f} mm end={end*1000:.3f} mm deepening={(start-end)*1000:.3f} mm; NPZ radius={z['unresolved_representation_radius_m'][i]*1000:.3f} mm -> band={band*1000:.3f} mm; "
              f"end<=band={end <= band}, start>band={start > band}, deepening>0.1mm={end < start - SCENE_TOL} => conflict={cond}; "
              f"NPZ reason={z['unresolved_reason'][i]} support={z['unresolved_support'][i]} contradictions={z['unresolved_contradictions'][i]} "
              f"ray_residual={z['unresolved_ray_residual_m'][i]:+.4f} m pos_err={z['unresolved_position_error_m'][i]:.3f} (dist {d*1e6:.1f} um)")
print(f"  'nearby' counts in the rejected options: {[opt['detail'].get('nearby') for opt in ev['rejected_options']]}; proximity zone = radius+{UNK_POS_ERR_DEFAULT}+{UNK_PROX} (motion.py:194)")

# ------------------------------------------------------------------ identity of the step-4 link5 blocker
print('\n== step-4 blocker identity (scene_000004_frame_000004.npz)')
z = np.load(f'{VIS}/scene_000004_frame_000004.npz', allow_pickle=False)
P = np.array([-0.17377348407073537, 0.041007302654036626, 0.8232649643956316])
i, d = nearest(z['scene_points'], P)
print(f"  nearest scene point dist {d*1e9:.1f} nm; identity={z['point_identity'][i]} reason={z['point_reason'][i]} support={z['point_support'][i]} "
      f"contradictions={z['point_contradictions'][i]} source_index={z['point_source_indices'][i]} pos_err={z['point_position_error_m'][i]} rep_radius={z['point_representation_radius_m'][i]:.5f}")
K0, W0, D0 = z['camera_0_intrinsics'], z['camera_0_world_to_camera'], z['camera_0_depth_m']
cam = P @ W0[:3, :3].T + W0[:3, 3]
uv = (cam @ K0.T)[:2] / cam[2]
r, c = int(np.floor(uv[1] + .5)), int(np.floor(uv[0] + .5))
print(f"  external projection uv={uv.round(3).tolist()} (row {r}, col {c}), camera z={cam[2]:.4f} m, stored DA3 depth at pixel={D0[r,c]:.4f} m; "
      f"image border margin 2 px (scene.py:31) -> row {r} is {'inside' if 2 <= r < 510 else 'border'}")
win = D0[max(0,r-2):r+3, max(0,c-2):c+3]
lo, hi = float(np.nanmin(win)), float(np.nanmax(win))
tol = .02 + .02 * max(abs(lo), abs(hi))
print(f"  5x5 depth window [{lo:.4f},{hi:.4f}] span {(hi-lo)*1000:.2f} mm vs discontinuity tolerance {tol*1000:.2f} mm (scene.py:140) -> {'discontinuity' if hi-lo > tol else 'continuous'}")
K1, W1 = z['camera_1_intrinsics'], z['camera_1_world_to_camera']
cam1 = P @ W1[:3, :3].T + W1[:3, 3]
print(f"  wrist camera z of the same point = {cam1[2]:.4f} m -> {'behind the wrist camera: single view only' if cam1[2] <= 0 else 'in front'}")
meta4 = [s for s in SN if s['arrays'] == 'scene_000004_frame_000004.npz'][0]['evidence']
print(f"  frame-4 self_filter: robot_query_points={meta4['self_filter']['robot_query_points']} (no SAM robot mask at all in frames 0-4; first nonzero at frame 5 after the model named a robot target), "
      f"ray_intersections={meta4['self_filter']['ray_intersections']}, removed(self)={meta4['self_filter']['removed']}")

# ------------------------------------------------------------------ classify_ray_evidence copied verbatim from V2 scene.py:210-256
def classify_ray_evidence(owners, robot_ids, semantic_robot, ray_residual_m,
                          support, contradictions, position_error_m, surface_band_m,
                          measurement_issues=None):
    owners = np.asarray(owners, str)
    robot_owned = np.isin(owners, list(robot_ids))
    protected = (owners != "") & ~robot_owned
    semantic = np.asarray(semantic_robot, bool) | robot_owned
    residual = np.asarray(ray_residual_m, float)
    projected = np.isfinite(residual)
    consistent = np.asarray(contradictions) == 0
    corroborated = (np.asarray(support) >= 2) & consistent
    error = np.asarray(position_error_m, float)
    foreground = projected & (residual < -np.maximum(error, surface_band_m))
    near_surface = projected & (np.abs(residual) <= surface_band_m)
    semantic_agrees = semantic & projected & (residual >= -surface_band_m) & (residual <= error + surface_band_m)
    kinds = np.full(len(owners), "external", dtype="<U10")
    reasons = np.full(len(owners), "observed_external_surface", dtype="<U40")
    uncertain = ~protected & (semantic | (projected & (np.abs(residual) <= error + surface_band_m)) |
                              (projected & ~corroborated & ~foreground))
    kinds[uncertain] = "unresolved"
    reasons[uncertain] = "unlabelled_robot_projection"
    reasons[uncertain & semantic & ~projected] = "robot_label_outside_model"
    reasons[uncertain & semantic & projected] = "robot_depth_conflict"
    own = ~protected & consistent & (near_surface | (semantic_agrees & ~foreground))
    kinds[own], reasons[own] = "self", "captured_fk_surface_and_ray"
    foreground_supported = ~protected & semantic & foreground & corroborated
    kinds[foreground_supported], reasons[foreground_supported] = "external", "corroborated_foreground"
    clean_owners = owners.copy()
    clean_owners[foreground_supported & robot_owned] = ""
    reasons[protected] = "named_external_surface"
    issues = (np.full(len(owners), "", dtype="<U40") if measurement_issues is None
              else np.asarray(measurement_issues, str))
    low_trust = (issues != "") & (kinds != "self")
    kinds[low_trust], reasons[low_trust] = "disputed", issues[low_trust]
    contradictory = ~consistent
    kinds[contradictory], reasons[contradictory] = "disputed", "crossview_depth_conflict"
    return kinds, reasons, clean_owners

print('\n== classify_ray_evidence sweep for a single-view, unlabelled, consistent point (error .02, band .006): residual -> class')
grid = np.array([-0.5, -0.2886, -0.05, -0.0261, -0.02, -0.01, -0.006, 0., 0.006, 0.02, 0.026, 0.05, 0.1038, 0.5, np.nan])
k, rsn, _ = classify_ray_evidence([''] * len(grid), set(), [False] * len(grid), grid, [1] * len(grid), [0] * len(grid), [.02] * len(grid), .006)
for g, kk, rr in zip(grid, k, rsn):
    print(f"    residual {g:+.4f} -> {kk:10s} {rr}")
k2, r2, _ = classify_ray_evidence([''], set(), [True], [0.1038], [1], [0], [.02], .006)
print(f"  with SAM robot label (semantic=True), residual +0.1038 (the step-49 link6 point) -> {k2[0]} {r2[0]}")
k3, r3, _ = classify_ray_evidence([''], set(), [True], [-0.2886], [1], [0], [.02], .006)
print(f"  with SAM robot label, residual -0.2886 (far in front of FK), single view -> {k3[0]} {r3[0]}")
k4, r4, _ = classify_ray_evidence([''], set(), [True], [-0.2886], [2], [0], [.02], .006)
print(f"  with SAM robot label, residual -0.2886, crossview-corroborated -> {k4[0]} {r4[0]}")
print("  => exact condition for the step-4 point to be 'external': semantic=False (no robot mask) AND residual < -max(error, band) = -0.02 m (foreground, line 228),")
print("     which removes it from `uncertain` via the `~foreground` term (line 234); single-view support does not matter once foreground is true.")

# ------------------------------------------------------------------ FK ray re-check of the step-4 point (optional, pure numpy/scipy)
print('\n== FK ray residual re-check for the step-4 point (RobotCollisionModel include_visual=True, _ray_evidence 288-329)')
try:
    sys.path.insert(0, f'{RUN}/source_at_launch/src')
    from gpt_field.robodojo_direct_sim import PandaKinematics
    from gpt_field.foundation_harness.robot_geometry import RobotCollisionModel
    import cv2
    kin_meta = json.load(open(f'{RUN}/robot_kinematics.json'))
    kin = PandaKinematics.from_xml(kin_meta['robot_xml'], kin_meta['gripper_xml'])
    assert kin.metadata['robot_xml_sha256'] == kin_meta['robot_xml_sha256'], 'robot xml hash differs from run metadata'
    model = RobotCollisionModel(kin, include_visual=True)
    state8 = np.asarray(meta4['captured_state8'], float); joints = np.asarray(meta4['captured_joints'], float)
    bound = kin.bind(state8, joints)
    shapes = model.shapes(bound, joints, state8[6:8])
    origin = -W0[:3, :3].T @ W0[:3, 3]
    entry = np.inf; hits = []
    for shape in shapes:
        if shape.contains(origin[None], 1e-7)[0]:
            continue
        verts = shape.surface_points() @ W0[:3, :3].T + W0[:3, 3]
        vis = verts[verts[:, 2] > 1e-5]
        if len(vis) < 3:
            continue
        proj = vis @ K0.T
        poly = cv2.convexHull(np.float32(proj[:, :2] / proj[:, 2:3]))
        mask = np.zeros((512, 512), np.uint8)
        cv2.fillConvexPoly(mask, np.int32(np.rint(np.clip(poly, -100000, 100000))), 1)
        if not mask[r, c]:
            continue
        hit = shape.ray_entry_distances(origin, P[None])[0]
        if np.isfinite(hit):
            hits.append((shape.name, float(hit)))
            entry = min(entry, hit)
    rng = float(np.linalg.norm(P - origin))
    print(f"  camera->point range {rng:.4f} m; silhouette-covering shapes with finite ray entry: {hits}")
    if np.isfinite(entry):
        print(f"  frontmost entry {entry:.4f} m -> residual (measured - entry) = {rng-entry:+.4f} m  (Codex: -0.28857 m)")
    else:
        print('  no modeled robot envelope covers this pixel/ray -> residual nan (projected=False)')
    # which link envelopes project over the pixel at all (visibility is 'provisional', scene.py:328)
    names = sorted({h[0] for h in hits})
    print(f"  robot-model shapes covering pixel ({r},{c}): {names}")
except Exception as exc:   # keep the rest of the report usable if the frozen modules cannot be loaded
    print(f'  FK re-check UNVERIFIED: {type(exc).__name__}: {exc}')
