#!/usr/bin/env python
"""codex_claims_audit: (1) check the image raster convention claims (NPZ rgb vs raw transport PNG vs
PNG sent to the model); (2) reconstruct the analytic FK/ray residuals that Codex reports for the
step-4 / step-46 / step-49 sample points, using the launch-pinned robot_geometry.py and
robodojo_direct_sim.py with the frozen robosuite Panda XML (no simulator, no model, no GPU).

Replicates scene.py SceneService._ray_evidence (source_at_launch .../foundation_vision_harness_V2/scene.py L296-326):
entry = first ray entry into each body's convex visual envelope whose projected silhouette contains the
source pixel; residual = |P - camera| - min(entry) (Euclidean range along the ray).
"""
import base64
import importlib
import io
import json
import sys
import types
from pathlib import Path

import numpy as np

RUN = Path("/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003")
VIS = RUN / "trial/foundation_vision_harness_V2/vision"
SRC = RUN / "source_at_launch/src"
OUT = Path("/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003")
R = {}

# ------------------------------------------------------------------ images
try:
    from PIL import Image
    HAVE_PIL = True
except Exception as exc:  # noqa
    HAVE_PIL = False
    R["pil_error"] = str(exc)


def decode(url):
    raw = base64.b64decode(url.split(",", 1)[1])
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))


def relation(a, b):
    """Which raster transform maps a onto b exactly?"""
    cands = {"identical": a, "mirror_lr": a[:, ::-1], "flip_ud": a[::-1], "rot180": a[::-1, ::-1]}
    out = {}
    for k, v in cands.items():
        if v.shape == b.shape:
            out[k] = {"equal": bool(np.array_equal(v, b)), "mean_abs_diff": float(np.abs(v.astype(int) - b.astype(int)).mean())}
    return out


if HAVE_PIL:
    init = json.load((RUN / "trial/initial_observation.json").open())
    raw_ext = decode(init["observation/image"])
    raw_wr = decode(init["observation/wrist_image"])
    z1 = np.load(VIS / "scene_000001_frame_000000.npz", allow_pickle=False)
    R["frame0_npz_ext_vs_raw_transport"] = relation(raw_ext, z1["camera_0_rgb"])
    R["frame0_npz_wrist_vs_raw_transport"] = relation(raw_wr, z1["camera_1_rgb"])
    req1 = json.load(sorted((RUN / "trial/requests").glob("000001-*.request.json"))[0].open())
    content = req1["payload"]["input"][0]["content"]
    imgs = [c for c in content if c.get("type") == "input_image"]
    sent_ext = decode(imgs[0]["image_url"]); sent_wr = decode(imgs[1]["image_url"])
    R["request1_ext_vs_npz"] = relation(sent_ext, z1["camera_0_rgb"])
    R["request1_wrist_vs_npz"] = relation(sent_wr, z1["camera_1_rgb"])
    R["request1_ext_vs_raw_transport"] = relation(sent_ext, raw_ext)
    R["request1_image_shapes"] = [list(sent_ext.shape), list(sent_wr.shape)]
    term = json.load((RUN / "trial/terminal_observation.json").open())
    t_ext = decode(term["observation/image"])
    z18 = np.load(VIS / "scene_000018_frame_000060.npz", allow_pickle=False)
    R["terminal_obs_ext_vs_frame60_npz"] = relation(t_ext, z18["camera_0_rgb"])
    png = np.asarray(Image.open(RUN / "terminal_external.png").convert("RGB"))
    R["terminal_external_png_vs_frame60_npz"] = relation(png, z18["camera_0_rgb"])
    R["terminal_external_png_vs_terminal_obs_raw"] = relation(png, t_ext)
    # geometry metadata as reported in the request (source_transform) for the record
    txt = content[0]["text"] if isinstance(content[0], dict) else content[0]
    try:
        j = json.loads(txt)
        R["request1_geometry_image_meta"] = j["geometry"]["image"]
        R["request1_geometry_cameras"] = {k: {kk: v.get(kk) for kk in ("focal_length_px", "principal_point_px", "position_world_m", "pose_source", "fovy_deg")}
                                          for k, v in j["geometry"]["cameras"].items()}
    except Exception as exc:  # noqa
        R["request1_geometry_image_meta"] = str(exc)
    # which pixel in the RAW transport image corresponds to NPZ [290,6]? (mirror -> col 511-290 = 221)
    R["npz_pixel_290_6_in_raw_transport"] = [511 - 290, 6]

# ------------------------------------------------------------------ FK reconstruction
pkg = types.ModuleType("gpt_field"); pkg.__path__ = [str(SRC / "gpt_field")]; sys.modules["gpt_field"] = pkg
sub = types.ModuleType("gpt_field.foundation_harness"); sub.__path__ = [str(SRC / "gpt_field/foundation_harness")]
sys.modules["gpt_field.foundation_harness"] = sub
rds = importlib.import_module("gpt_field.robodojo_direct_sim")
rg = importlib.import_module("gpt_field.foundation_harness.robot_geometry")
ROBOT_XML = "/venv/fm_dno/lib/python3.10/site-packages/robosuite/models/assets/robots/panda/robot.xml"
GRIP_XML = "/venv/fm_dno/lib/python3.10/site-packages/robosuite/models/assets/grippers/panda_gripper.xml"
kin = rds.PandaKinematics.from_xml(ROBOT_XML, GRIP_XML)
kj = json.load((RUN / "robot_kinematics.json").open())
R["kinematics_sha_match"] = {"robot": kin.metadata["robot_xml_sha256"] == kj["robot_xml_sha256"],
                             "gripper": kin.metadata["gripper_xml_sha256"] == kj["gripper_xml_sha256"],
                             "grip_offset": kin.metadata["grip_offset_in_right_hand_m"]}
model = rg.RobotCollisionModel(kin, include_visual=True)
R["visual_model_counts"] = model.geometry_counts
snaps = {s["arrays"]: s for s in (json.loads(l) for l in (VIS / "snapshots.jsonl").open())}


def camera_center(T):
    return -T[:3, :3].T @ T[:3, 3]


def polygon_contains(poly, pt, eps=0.5):
    """Convex polygon (N,2) counter-clockwise or clockwise; point-in-polygon with eps pixels slack."""
    n = len(poly)
    if n < 3:
        return False
    # orientation sign
    area = 0.
    for i in range(n):
        x1, y1 = poly[i]; x2, y2 = poly[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    sgn = 1. if area > 0 else -1.
    for i in range(n):
        a = poly[i]; b = poly[(i + 1) % n]
        e = b - a; ln = np.linalg.norm(e)
        if ln < 1e-9:
            continue
        cross = (e[0] * (pt[1] - a[1]) - e[1] * (pt[0] - a[0])) * sgn / ln
        if cross < -eps:
            return False
    return True


def ray_case(npz_name, P, pixel_rowcol_by_view):
    from scipy.spatial import ConvexHull
    z = np.load(VIS / npz_name, allow_pickle=False)
    ev = snaps[npz_name]["evidence"]
    state = np.array(ev["captured_state8"]); joints = np.array(ev["captured_joints"])
    bound = kin.bind(state, joints)
    shapes = model.shapes(bound, joints, state[6:8])
    P = np.asarray(P, float)
    out = {"npz": npz_name, "point": P.tolist(), "n_shapes": len(shapes)}
    for name, ci in (("external", 0), ("wrist", 1)):
        K, T = z[f"camera_{ci}_intrinsics"], z[f"camera_{ci}_world_to_camera"]
        origin = camera_center(T)
        rng = float(np.linalg.norm(P - origin))
        cam = P @ T[:3, :3].T + T[:3, 3]
        uv = (cam @ K.T)[:2] / cam[2]
        pix = np.array([uv[0], uv[1]])
        hits, gated = [], []
        for sh in shapes:
            if sh.contains(origin[None], 1e-7)[0]:
                continue
            entry = float(sh.ray_entry_distances(origin, P[None])[0])
            if not np.isfinite(entry):
                continue
            verts = sh.surface_points() @ T[:3, :3].T + T[:3, 3]
            vis = verts[verts[:, 2] > 1e-5]
            contains = None
            if len(vis) >= 3:
                proj = (vis @ K.T); proj = proj[:, :2] / proj[:, 2:3]
                try:
                    hull = ConvexHull(proj)
                    poly = proj[hull.vertices]
                    contains = polygon_contains(poly, pix) if cam[2] > 0 else False
                except Exception:
                    contains = None
            rec = {"shape": sh.name, "entry_range_m": entry, "signed_measured_minus_entry_m": rng - entry,
                   "silhouette_contains_source_pixel": contains}
            hits.append(rec)
            if contains:
                gated.append(rec)
        hits.sort(key=lambda r: r["entry_range_m"])
        front = min(gated, key=lambda r: r["entry_range_m"]) if gated else None
        out[name] = {"uv": pix.tolist(), "camera_z_m": float(cam[2]), "range_m": rng, "hits_all": hits,
                     "frontmost_gated_by_silhouette": front,
                     "residual_gated_m": None if front is None else rng - front["entry_range_m"],
                     "residual_any_hit_m": None if not hits else rng - hits[0]["entry_range_m"]}
    return out


R["step4_link5_fk"] = ray_case("scene_000004_frame_000004.npz", [-0.17377348407073537, 0.041007302654036626, 0.8232649643956316], None)
R["step46_link5_fk"] = ray_case("scene_000010_frame_000046.npz", [-0.12997943545190402, 0.048724976118370227, 0.8330477157847502], None)
R["step46_link2_fk"] = ray_case("scene_000010_frame_000046.npz", [-0.49652971754032643, 0.07577621728241618, 0.6945519240458136], None)
R["step49_link6_fk"] = ray_case("scene_000014_frame_000049.npz", [-0.10193863072141017, -0.08350751630319542, 0.8378807853363552], None)
# the logged residual of the step-49 unresolved point for direct comparison
z14 = np.load(VIS / "scene_000014_frame_000049.npz", allow_pickle=False)
P49 = np.array([-0.10193863072141017, -0.08350751630319542, 0.8378807853363552])
i = int(np.argmin(np.linalg.norm(z14["unresolved_points"] - P49, axis=1)))
R["step49_logged_unresolved_ray_residual_m"] = float(z14["unresolved_ray_residual_m"][i])

# does the step-4 point sit inside any robot envelope at the step-4 pose? (physical-plausibility probe)
z4 = np.load(VIS / "scene_000004_frame_000004.npz", allow_pickle=False)
ev4 = snaps["scene_000004_frame_000004.npz"]["evidence"]
bound4 = kin.bind(np.array(ev4["captured_state8"]), np.array(ev4["captured_joints"]))
sh4 = model.shapes(bound4, np.array(ev4["captured_joints"]), np.array(ev4["captured_state8"])[6:8])
P4 = np.array([-0.17377348407073537, 0.041007302654036626, 0.8232649643956316])
R["step4_point_inside_visual_envelopes"] = [s.name for s in sh4 if s.contains(P4[None])[0]]
R["step4_point_min_signed_distance_to_envelopes_m"] = {}
for s in sh4:
    local = (P4 - s.pose[:3, 3]) @ s.pose[:3, :3]
    R["step4_point_min_signed_distance_to_envelopes_m"][s.name] = float(np.max(local @ s.equations[:, :3].T + s.equations[:, 3]))
near = sorted(R["step4_point_min_signed_distance_to_envelopes_m"].items(), key=lambda kv: kv[1])[:4]
R["step4_point_nearest_envelopes"] = near
# grip-site FK check: does bound.forward(joints) reproduce state[:3]?
T4, _ = bound4.forward(np.array(ev4["captured_joints"]))
R["fk_grip_site_reproduces_state_mm"] = float(np.linalg.norm(T4[:3, 3] - np.array(ev4["captured_state8"])[:3]) * 1000)

(OUT / "codex_claims_audit_images_fk.json").write_text(json.dumps(R, indent=1, default=float))
print(json.dumps(R, indent=1, default=float))
