"""Decode the two PNGs sent in request 1 and compare with the NPZ rasters of frame 0 (identical / mirrored / flipped)."""
import json, glob, base64, io, numpy as np
from PIL import Image
RUN="/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003"
req=json.load(open(sorted(glob.glob(RUN+"/trial/requests/000001-*.request.json"))[0]))
content=req["payload"]["input"][-1]["content"]
imgs=[]
for part in content:
    if part.get("type")=="input_image":
        head,b64=part["image_url"].split(",",1)
        raw=base64.b64decode(b64)
        im=Image.open(io.BytesIO(raw)); arr=np.asarray(im)
        imgs.append(arr); print("request image:",head,im.format,im.size,im.mode,arr.shape,arr.dtype,"detail=",part.get("detail"))
npz_path=RUN+"/trial/foundation_vision_harness_V2/vision/scene_000001_frame_000000.npz"
z=np.load(npz_path)
print("npz keys:",sorted(z.files)[:60])
for i,cam in enumerate(["camera_0_rgb","camera_1_rgb"]):
    if cam not in z.files: print("missing",cam); continue
    ref=z[cam]; a=imgs[i]
    print(cam,"npz shape",ref.shape,ref.dtype,"request shape",a.shape)
    if a.shape[-1]==4: a=a[...,:3]
    def diff(x): return float(np.mean(np.abs(x.astype(int)-ref.astype(int))))
    print("  mean|diff| identical=",diff(a)," lr-mirror=",diff(a[:,::-1])," ud-flip=",diff(a[::-1])," rot180=",diff(a[::-1,::-1]))
    # save side-by-side figure for request 1
    Image.fromarray(np.concatenate([a,ref],axis=1).astype(np.uint8)).save(f"/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/figures/model_protocol_req1_{cam}_vs_npz.png")
# where is the robot in the external image? compare row-wise mean of gray/robot-colored pixels: just print image row brightness profile quartiles
ext=imgs[0][...,:3].astype(float)
rows=ext.mean(axis=(1,2)); print("external image mean brightness by row-quarter:",[round(float(rows[i*128:(i+1)*128].mean()),1) for i in range(4)])
Image.fromarray(imgs[0][...,:3]).save("/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/figures/model_protocol_req1_external.png")
Image.fromarray(imgs[1][...,:3]).save("/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/figures/model_protocol_req1_wrist.png")
# also check the raw observation PNG convention: initial_observation.json may hold raw images
import os
print("terminal_external.png exists:",os.path.exists(RUN+"/terminal_external.png"))
# compare request-6 external image to terminal_external.png (raw decoded observation, per Codex) orientation
req6=json.load(open(sorted(glob.glob(RUN+"/trial/requests/000006-*.request.json"))[0]))
for part in req6["payload"]["input"][-1]["content"]:
    if part.get("type")=="input_image":
        a6=np.asarray(Image.open(io.BytesIO(base64.b64decode(part["image_url"].split(",",1)[1]))))[...,:3]; break
term=np.asarray(Image.open(RUN+"/terminal_external.png").convert("RGB"))
print("terminal_external.png shape",term.shape)
if term.shape==a6.shape:
    def d(x): return float(np.mean(np.abs(x.astype(int)-term.astype(int))))
    print("req6 external vs terminal_external.png: identical=",d(a6)," lr-mirror=",d(a6[:,::-1])," ud-flip=",d(a6[::-1])," rot180=",d(a6[::-1,::-1]))
