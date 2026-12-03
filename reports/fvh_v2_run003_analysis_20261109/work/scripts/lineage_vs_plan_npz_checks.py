"""Two light checks of Codex geometry claims from saved NPZ arrays (read-only):
 (a) handle grounding pixel [174,263] in the external view of the source frame 0 (revision 2):
     lift with the stored external depth, reproject into the wrist view, compare predicted camera-Z with wrist DA3 depth.
 (b) raster convention: compare npz camera_0_rgb with the external PNG sent in request 000001 (equal / mirrored).
"""
import json, base64, io, glob
import numpy as np
RUN = "/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003"
VIS = RUN + "/trial/foundation_vision_harness_V2/vision/"
z = np.load(VIS + "scene_000002_frame_000000.npz", allow_pickle=False)
print("keys:", sorted(z.files)[:80])
K0, W0 = z["camera_0_intrinsics"], z["camera_0_world_to_camera"]
K1, W1 = z["camera_1_intrinsics"], z["camera_1_world_to_camera"]
D0, D1 = z["camera_0_depth_m"], z["camera_1_depth_m"]
print("rgb0", z["camera_0_rgb"].shape, "depth0", D0.shape, "depth1", D1.shape)
print("K0", K0.round(2).tolist(), "K1", K1.round(2).tolist())
u, v = 174, 263
d = float(D0[v, u])
ray = np.linalg.solve(K0, np.array([u, v, 1.0]))
pc = ray * d
pw = (pc - W0[:3, 3]) @ W0[:3, :3]
print("external depth at [174,263] = %.5f m ; world point %s" % (d, pw.round(4).tolist()))
p1 = W1[:3, :3] @ pw + W1[:3, 3]
uv1 = K1 @ p1; uv1 = uv1[:2] / uv1[2]
print("reprojected into wrist: uv=%s predicted camera-Z=%.5f" % (uv1.round(2).tolist(), p1[2]))
r1, c1 = int(np.floor(uv1[1] + .5)), int(np.floor(uv1[0] + .5))
if 0 <= r1 < D1.shape[0] and 0 <= c1 < D1.shape[1]:
    print("wrist DA3 depth at that pixel = %.5f ; difference (wrist - predicted) = %.2f mm" % (D1[r1, c1], (D1[r1, c1] - p1[2]) * 1000))
    patch = D1[max(0, r1-2):r1+3, max(0, c1-2):c1+3]
    print("wrist 5x5 patch depth min/median/max: %.4f %.4f %.4f" % (patch.min(), np.median(patch), patch.max()))
else:
    print("reprojection outside wrist image")
# which candidate masks cover the pixel in the external view
masks = [m for m in json.loads(open(VIS + "snapshots.jsonl").readline().strip() and "[]")] if False else None
rows = [json.loads(l) for l in open(VIS + "snapshots.jsonl")]
rec = [r for r in rows if r["arrays"] == "scene_000002_frame_000000.npz"][0]
for m in rec["candidate_masks"]:
    bits = np.unpackbits(z[m["mask_bits_key"]])[: m["shape"][0] * m["shape"][1]].reshape(m["shape"]).astype(bool)
    hit_ext = bits[v, u] if m["view"] == "external" else None
    hit_wr = bits[r1, c1] if (m["view"] == "wrist" and 0 <= r1 < 512 and 0 <= c1 < 512) else None
    print("mask %-14s view=%-8s bbox=%s score=%.3f  covers ext[174,263]=%s covers wrist reproj=%s" % (m["target_id"], m["view"], m["bbox_xyxy"], m["score"], hit_ext, hit_wr))
# truth check: porcelain mug origin from truth_terminal
T = json.load(open(RUN + "/trial/truth_terminal.json"))
objs = T.get("objects", T)
print("truth keys:", list(T.keys())[:10])
def find(name):
    if isinstance(objs, dict) and name in objs: return objs[name]
    if isinstance(objs, list):
        for o in objs:
            if o.get("name") == name: return o
    return None
pm = find("porcelain_mug_1")
print("porcelain_mug_1 truth:", json.dumps(pm)[:400] if pm else "not found")
# (b) raster convention
req = sorted(glob.glob(RUN + "/trial/requests/000001-*.request.json"))[0]
R = json.load(open(req))
user = R["payload"]["input"][-1]["content"]
imgs = [p for p in user if p.get("type") == "input_image"]
print("images in request 1:", len(imgs))
try:
    from PIL import Image
    data = imgs[0]["image_url"].split(",", 1)[1]
    png = np.asarray(Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB"))
    rgb0 = z["camera_0_rgb"]
    print("png shape", png.shape, "npz rgb0 shape", rgb0.shape)
    print("identical:", bool(np.array_equal(png, rgb0)), " mirrored-LR identical:", bool(np.array_equal(png[:, ::-1], rgb0)), " flipped-UD identical:", bool(np.array_equal(png[::-1], rgb0)))
    print("mean abs diff identical-orientation: %.2f ; LR-mirrored: %.2f" % (np.abs(png.astype(int) - rgb0.astype(int)).mean(), np.abs(png[:, ::-1].astype(int) - rgb0.astype(int)).mean()))
except Exception as e:
    print("PIL compare failed:", e)
# initial_observation.json raw image vs npz
try:
    init = json.load(open(RUN + "/trial/initial_observation.json"))
    print("initial_observation keys:", list(init.keys())[:20])
    for k in init:
        if "image" in k or "rgb" in k:
            print("  ", k, type(init[k]).__name__, (len(init[k]) if hasattr(init[k], "__len__") else ""))
except Exception as e:
    print("init obs read fail", e)
