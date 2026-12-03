#!/usr/bin/env python
"""codex_claims_audit: recompute Codex's NPZ-based geometry claims
(step-4 link5 blocker provenance, 5x5 depth span / discontinuity tolerance, wrist projection,
SAM mask hits; step-46 / step-49 points; frame-0 handle grounding reprojection; sha256s).

Formulas are taken from the launch-pinned sources:
  foundation_vision/geometry.py: _project (L77-83), _pixel_indices (L86-94), _tolerance (L97-98), _sample (L121-133)
  foundation_vision_harness_V2/scene.py: _depth_measurement_issues (L121-153)
  foundation_vision_harness_V2/grounding.py: _lift (L69-122)
"""
import hashlib
import json
from pathlib import Path

import numpy as np

RUN = Path("/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003")
VIS = RUN / "trial/foundation_vision_harness_V2/vision"
OUT = Path("/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003")
TOL_ABS, TOL_REL = 0.02, 0.02          # GeometryConfig defaults, geometry.py L32-33
BORDER, RADIUS = 2, 2                  # SceneConfig V2, scene.py L30-31

snaps = [json.loads(l) for l in (VIS / "snapshots.jsonl").open()]
snap_by_file = {s["arrays"]: s for s in snaps}
R = {}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def project(points, K, T):
    cam = points @ T[:3, :3].T + T[:3, 3]
    z = cam[:, 2]
    uv = (cam @ K.T)[:, :2] / z[:, None]
    return uv, z, cam


def pixel_index(uv, shape):
    h, w = shape
    inside = np.isfinite(uv).all(1) & (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= h - 1)
    safe = np.where(inside[:, None], uv, 0)
    px = np.floor(safe + 0.5).astype(int)
    return px[:, 1], px[:, 0], inside


def tol(a, b):
    return TOL_ABS + TOL_REL * np.maximum(np.abs(a), np.abs(b))


def camera_center(T):
    return -T[:3, :3].T @ T[:3, 3]


def unpack_mask(bits, shape=(512, 512)):
    return np.unpackbits(bits)[: shape[0] * shape[1]].reshape(shape).astype(bool)


def valid_index_to_pixel(depth, idx):
    valid = np.isfinite(depth) & (depth > 0)
    rows, cols = np.nonzero(valid)
    return int(rows[idx]), int(cols[idx]), int(valid.sum())


def point_report(npz_name, P, channel, expected_source_index, label):
    z = np.load(VIS / npz_name, allow_pickle=False)
    P = np.asarray(P, float)
    out = {"npz": npz_name, "sha256": sha(VIS / npz_name), "point": P.tolist(), "channel": channel}
    if channel == "scene":
        pts = z["scene_points"].astype(float)
        d = np.linalg.norm(pts - P, axis=1); i = int(np.argmin(d))
        out.update(nearest_distance_m=float(d[i]), index=i, identity=str(z["point_identity"][i]),
                   reason=str(z["point_reason"][i]), support=int(z["point_support"][i]),
                   contradictions=int(z["point_contradictions"][i]), position_error_m=float(z["point_position_error_m"][i]),
                   representation_radius_m=float(z["point_representation_radius_m"][i]), sigma_m=float(z["point_sigma_m"][i]),
                   source_index=int(z["point_source_indices"][i]), owner=str(z["scene_owners"][i]),
                   original_owner=str(z["point_original_owners"][i]), observed_frame=int(z["point_observed_frame_id"][i]))
    else:
        pts = z[channel + "_points"].astype(float)
        d = np.linalg.norm(pts - P, axis=1); i = int(np.argmin(d))
        out.update(nearest_distance_m=float(d[i]), index=i, reason=str(z[channel + "_reason"][i]),
                   support=int(z[channel + "_support"][i]), contradictions=int(z[channel + "_contradictions"][i]),
                   position_error_m=float(z[channel + "_position_error_m"][i]),
                   representation_radius_m=float(z[channel + "_representation_radius_m"][i]),
                   ray_residual_m=float(z[channel + "_ray_residual_m"][i]), source_index=int(z[channel + "_source_indices"][i]),
                   owner=str(z[channel + "_owners"][i]))
    out["source_index_matches_codex"] = out["source_index"] == expected_source_index
    ev = snap_by_file[npz_name]["evidence"]
    slices = ev["scene_point_view_slices"]
    si = out["source_index"]
    view = "external" if slices["external"][0] <= si < slices["external"][1] else "wrist"
    out["source_view"] = view
    cam_i = 0 if view == "external" else 1
    depth = z[f"camera_{cam_i}_depth_m"]
    r, c, nvalid = valid_index_to_pixel(depth, si - slices[view][0])
    out["source_pixel_from_index_rowcol"] = [r, c]
    out["valid_pixels_in_view"] = nvalid
    views = {}
    for name, ci in (("external", 0), ("wrist", 1)):
        K, T, D, rgb = z[f"camera_{ci}_intrinsics"], z[f"camera_{ci}_world_to_camera"], z[f"camera_{ci}_depth_m"], z[f"camera_{ci}_rgb"]
        uv, zz, cam = project(P[None], K, T)
        rr, cc, inside = pixel_index(uv, D.shape)
        v = {"uv": uv[0].tolist(), "camera_z_m": float(zz[0]), "inside": bool(inside[0]),
             "in_front": bool(zz[0] > 0), "range_m": float(np.linalg.norm(P - camera_center(T)))}
        if inside[0] and zz[0] > 0:
            r0, c0 = int(rr[0]), int(cc[0])
            v["pixel_rowcol"] = [r0, c0]
            v["stored_depth_m"] = float(D[r0, c0])
            v["rgb"] = rgb[r0, c0].tolist()
            valid = np.isfinite(D) & (D > 0)
            win = D[max(0, r0 - RADIUS):r0 + RADIUS + 1, max(0, c0 - RADIUS):c0 + RADIUS + 1]
            wv = valid[max(0, r0 - RADIUS):r0 + RADIUS + 1, max(0, c0 - RADIUS):c0 + RADIUS + 1]
            lo, hi = float(win[wv].min()), float(win[wv].max())
            v["depth_5x5_range_m"] = [lo, hi]
            v["depth_5x5_span_m"] = hi - lo
            v["discontinuity_tolerance_m"] = TOL_ABS + TOL_REL * max(abs(lo), abs(hi))
            v["discontinuity_flag"] = (hi - lo) > v["discontinuity_tolerance_m"]
            v["border_flag"] = r0 < BORDER or c0 < BORDER or r0 >= D.shape[0] - BORDER or c0 >= D.shape[1] - BORDER
            hits = []
            for m in snap_by_file[npz_name]["candidate_masks"]:
                if m.get("view") != name:
                    continue
                mask = unpack_mask(z[m["mask_bits_key"]], tuple(m["shape"]))
                if mask[r0, c0]:
                    hits.append({k: m.get(k) for k in ("target_id", "candidate_id", "score", "view")})
            v["candidate_mask_hits"] = hits
        views[name] = v
    out["views"] = views
    out["label"] = label
    return out


R["npz_sha256"] = {n: sha(VIS / n) for n in ("scene_000001_frame_000000.npz", "scene_000002_frame_000000.npz",
                                              "scene_000004_frame_000004.npz", "scene_000010_frame_000046.npz",
                                              "scene_000014_frame_000049.npz", "scene_000018_frame_000060.npz")}
man = json.load((RUN / "source_manifest.json").open())
R["source_sha256"] = {}
for rel in ("src/gpt_field/robodojo_direct_sim.py", "src/gpt_field/foundation_harness/robot_geometry.py",
            "src/gpt_field/foundation_vision_harness_V2/scene.py", "src/gpt_field/foundation_vision_harness_V2/grounding.py",
            "src/gpt_field/foundation_vision/geometry.py", "src/gpt_field/foundation_vision_harness_V2/executor.py",
            "src/gpt_field/foundation_vision_harness_V2/motion.py"):
    s = sha(RUN / "source_at_launch" / rel)
    live = Path("/workspace/gpt_field") / rel
    R["source_sha256"][rel] = {"launch_copy": s, "manifest": man.get(rel), "matches_manifest": man.get(rel) == s,
                               "live_tree": sha(live) if live.exists() else None,
                               "live_matches_launch": (sha(live) == s) if live.exists() else None}
R["robot_xml_sha_matches_kinematics_json"] = (
    sha("/venv/fm_dno/lib/python3.10/site-packages/robosuite/models/assets/robots/panda/robot.xml") ==
    json.load((RUN / "robot_kinematics.json").open())["robot_xml_sha256"])

# ---- candidate mask descriptions (what SAM candidates exist per frame)
R["candidate_masks"] = {n: [{k: m.get(k) for k in ("target_id", "candidate_id", "score", "view", "role")} for m in snap_by_file[n]["candidate_masks"]]
                        for n in ("scene_000002_frame_000000.npz", "scene_000004_frame_000004.npz", "scene_000010_frame_000046.npz", "scene_000014_frame_000049.npz")}
R["candidate_mask_keys_example"] = sorted(snap_by_file["scene_000004_frame_000004.npz"]["candidate_masks"][0].keys()) if snap_by_file["scene_000004_frame_000004.npz"]["candidate_masks"] else []

# ---- identity counts recomputed from arrays
R["identity_counts_from_arrays"] = {}
for n in ("scene_000001_frame_000000.npz", "scene_000004_frame_000004.npz", "scene_000018_frame_000060.npz"):
    z = np.load(VIS / n, allow_pickle=False)
    R["identity_counts_from_arrays"][n] = {"external_scene_points": int(len(z["scene_points"])),
                                           "external_identity_all": bool((z["point_identity"] == "external").all()),
                                           "self": int(len(z["self_points"])), "unresolved": int(len(z["unresolved_points"])),
                                           "disputed": int(len(z["disputed_points"])),
                                           "disputed_raw_measurements": int(len(z["disputed_source_group_indices"])),
                                           "snapshot_identity_counts": snap_by_file[n]["evidence"]["identity_counts"],
                                           "dated_memory_points": int((z["point_reason"] == "dated_external_surface").sum()),
                                           "scene_point_reasons": {str(k): int(v) for k, v in zip(*np.unique(z["point_reason"], return_counts=True))}}

# ---- the four Codex sample points
R["step4_link5"] = point_report("scene_000004_frame_000004.npz", [-0.17377348407073537, 0.041007302654036626, 0.8232649643956316], "scene", 2839, "step4 link5 blocker (event 19)")
R["step46_link2"] = point_report("scene_000010_frame_000046.npz", [-0.49652971754032643, 0.07577621728241618, 0.6945519240458136], "scene", 25288, "step46 link2 blocker (event 75)")
R["step46_link5"] = point_report("scene_000010_frame_000046.npz", [-0.12997943545190402, 0.048724976118370227, 0.8330477157847502], "scene", 1828, "step46 link5 blocker (event 75)")
R["step49_link6"] = point_report("scene_000014_frame_000049.npz", [-0.10193863072141017, -0.08350751630319542, 0.8378807853363552], "unresolved", 1707, "step49 link6 unresolved (event 88)")
# sanity: is the step-4 point also present in the unresolved/self/disputed channels of the same frame?
z4 = np.load(VIS / "scene_000004_frame_000004.npz", allow_pickle=False)
P4 = np.array([-0.17377348407073537, 0.041007302654036626, 0.8232649643956316])
R["step4_point_in_other_channels_min_dist_m"] = {ch: float(np.linalg.norm(z4[ch + "_points"] - P4, axis=1).min()) for ch in ("unresolved", "self", "disputed")}
# how many of the step-4 external scene points are single-view (support 1) vs crossview supported
R["frame4_scene_point_support_hist"] = {str(k): int(v) for k, v in zip(*np.unique(z4["point_support"], return_counts=True))}

# ---- frame-0 handle grounding (scene_000002)
z0 = np.load(VIS / "scene_000002_frame_000000.npz", allow_pickle=False)
K0, T0, D0, rgb0 = z0["camera_0_intrinsics"], z0["camera_0_world_to_camera"], z0["camera_0_depth_m"], z0["camera_0_rgb"]
K1, T1, D1, rgb1 = z0["camera_1_intrinsics"], z0["camera_1_world_to_camera"], z0["camera_1_depth_m"], z0["camera_1_rgb"]
pix = np.array([174., 263.])
col, row = np.floor(pix + .5).astype(int)
depth = float(D0[row, col])
ray = np.linalg.solve(K0, np.r_[pix, 1.])
point = (ray * depth - T0[:3, 3]) @ T0[:3, :3]          # grounding.py L100-101
uvw, zw, _ = project(point[None], K1, T1)
rw, cw, insw = pixel_index(uvw, D1.shape)
dw = float(D1[rw[0], cw[0]])
diff = float(zw[0] - dw)
t = float(tol(np.array([zw[0]]), np.array([dw]))[0])
G = {"source_pixel_uv": pix.tolist(), "source_rowcol": [int(row), int(col)], "source_depth_m": depth, "source_rgb": rgb0[row, col].tolist(),
     "point_world_m": point.tolist(), "wrist_uv": uvw[0].tolist(), "wrist_rowcol": [int(rw[0]), int(cw[0])],
     "wrist_camera_z_m": float(zw[0]), "wrist_stored_depth_m": dw, "difference_m": diff, "tolerance_m": t,
     "classification": "front_conflict" if diff < -t else ("occluded" if diff > t else "surface_agreement"),
     "wrist_rgb_at_projection": rgb1[rw[0], cw[0]].tolist(),
     "external_K": K0.tolist(), "wrist_K": K1.tolist(), "external_camera_center": camera_center(T0).tolist(),
     "wrist_camera_center": camera_center(T1).tolist(), "det_R_external": float(np.linalg.det(T0[:3, :3])), "det_R_wrist": float(np.linalg.det(T1[:3, :3]))}
# external-view patch spread as grounding.py L83-98 would compute (without the mask restriction), 5x5
win = D0[row - 2:row + 3, col - 2:col + 3]
G["external_5x5_q90_q10_spread_m"] = float(np.quantile(win, .9) - np.quantile(win, .1))
G["external_5x5_span_m"] = float(win.max() - win.min())
# raw SAM candidate containment at frame 0 (job 2)
G["external_mask_hits"], G["wrist_mask_hits"] = [], []
G["named_candidates"] = {}
for m in snap_by_file["scene_000002_frame_000000.npz"]["candidate_masks"]:
    mask = unpack_mask(z0[m["mask_bits_key"]], tuple(m["shape"]))
    rec = {k: m.get(k) for k in ("target_id", "candidate_id", "score", "view")}
    if m.get("view") == "external" and mask[row, col]:
        G["external_mask_hits"].append(rec)
    if m.get("view") == "wrist" and mask[rw[0], cw[0]]:
        G["wrist_mask_hits"].append(rec)
    if m.get("candidate_id") in ("f0:96f22f776c1c8b2d", "f0:d4d814143bd2b099"):
        G["named_candidates"][m["candidate_id"]] = {**rec, "contains_source_pixel": bool(mask[row, col]) if m.get("view") == "external" else None,
                                                     "contains_wrist_projection": bool(mask[rw[0], cw[0]]) if m.get("view") == "wrist" else None,
                                                     "mask_pixels": int(mask.sum())}
# model boxes from plan 1 (events.jsonl event 1): white_handle external [158,253,190,304], wrist [343,318,403,367]
G["inside_white_handle_box_external"] = bool(158 <= pix[0] < 190 and 253 <= pix[1] < 304)
G["inside_white_handle_box_wrist"] = bool(343 <= uvw[0][0] < 403 and 318 <= uvw[0][1] < 367)
G["inside_white_mug_box_external"] = bool(85 <= pix[0] < 191 and 223 <= pix[1] < 326)
# object evidence crossview pairs logged by the pipeline
objs = {o["id"]: o for o in snap_by_file["scene_000002_frame_000000.npz"]["objects"]}
wh = objs.get("white_handle", {})
G["white_handle_status"] = wh.get("status")
G["white_handle_crossview_pairs"] = wh.get("evidence", {}).get("crossview_pairs")
G["white_handle_selected_candidate_ids"] = wh.get("evidence", {}).get("selected_candidate_ids")
G["white_handle_selection"] = wh.get("evidence", {}).get("selection")
G["white_handle_position_error_m"] = wh.get("evidence", {}).get("position_error_m")
G["white_handle_object_points"] = None
for i, o in enumerate(snap_by_file["scene_000002_frame_000000.npz"]["objects"]):
    if o["id"] == "white_handle":
        G["white_handle_object_points"] = int(len(z0[f"object_{i}_points"]))
        op = z0[f"object_{i}_points"]
        G["white_handle_points_centroid"] = op.mean(0).tolist()
        G["white_handle_points_bounds"] = [op.min(0).tolist(), op.max(0).tolist()]
        G["lifted_point_to_white_handle_cloud_min_dist_mm"] = float(np.linalg.norm(op - point, axis=1).min() * 1000)
# relation of lifted point to evaluator truth (porcelain mug origin)
truth = json.load((RUN / "trial/truth_terminal.json").open())
for a in truth["atoms"]:
    if a["atom"][1] == "porcelain_mug_1":
        o = np.array(a["numbers"]["origin"])
        G["lifted_point_minus_porcelain_origin_m"] = (point - o).tolist()
        G["lifted_point_height_above_table_m"] = float(point[2] - 0.4368)
R["handle_grounding_frame0"] = G

# ---- camera parameters claimed in the task context
R["camera_params_frame0"] = {"external_f": [float(K0[0, 0]), float(K0[1, 1])], "external_c": [float(K0[0, 2]), float(K0[1, 2])],
                             "wrist_f": [float(K1[0, 0]), float(K1[1, 1])], "wrist_c": [float(K1[0, 2]), float(K1[1, 2])],
                             "external_center": camera_center(T0).tolist(), "fovy_external_deg": float(2 * np.degrees(np.arctan(256 / K0[1, 1]))),
                             "fovy_wrist_deg": float(2 * np.degrees(np.arctan(256 / K1[1, 1])))}
# depth raster == rgb raster size, and depth intrinsics == rgb intrinsics?
R["depth_intrinsics_equal_rgb_intrinsics"] = bool(np.allclose(z0["camera_0_depth_intrinsics"], K0)) and bool(np.allclose(z0["camera_1_depth_intrinsics"], K1))
R["depth_shape"] = list(D0.shape)
R["valid_depth_pixels_external"] = int((np.isfinite(D0) & (D0 > 0)).sum())

(OUT / "codex_claims_audit_geometry.json").write_text(json.dumps(R, indent=1, default=float))
print(json.dumps(R, indent=1, default=float))
