"""Project truth mug origins into the NPZ external raster (frame 0) with both camera conventions; compare to the model's request-1 boxes."""
import numpy as np, json
RUN="/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003"
z=np.load(RUN+"/trial/foundation_vision_harness_V2/vision/scene_000001_frame_000000.npz")
K=z["camera_0_intrinsics"]; W2C=z["camera_0_world_to_camera"]
print("K=",K.tolist()); print("world_to_camera shape",W2C.shape); print(W2C.tolist())
truth={"porcelain_mug_1 (white mug) origin":[-0.0875,-0.1559,0.4344],"porcelain_mug_1 com":[-0.0885,-0.1661,0.489],
       "white_yellow_mug_1 origin":[-0.0276,0.0779,0.4369],"white_yellow_mug_1 com":[-0.0271,0.0915,0.4879]}
boxes={"white_mug":[85,223,191,326],"yellow_white_mug":[263,250,377,353],"left_plate":[0,307,60,377],"right_plate":[446,309,512,376],"can":[53,274,118,361]}
def proj(p, conv):
    p=np.asarray(p,float)
    if W2C.shape==(4,4):
        pc=(W2C@np.append(p,1.))[:3]
    else:
        R=W2C[:, :3]; t=W2C[:,3]; pc=R@p+t
    if conv=="opencv":  # +z forward, v down
        u=K[0,0]*pc[0]/pc[2]+K[0,2]; v=K[1,1]*pc[1]/pc[2]+K[1,2]
    else:  # opengl/mujoco: -z forward, y up
        u=K[0,0]*pc[0]/(-pc[2])+K[0,2]; v=-K[1,1]*pc[1]/(-pc[2])+K[1,2]
    return pc, (float(u),float(v))
for name,p in truth.items():
    for conv in ("opencv","opengl"):
        pc,(u,v)=proj(p,conv)
        print(f"{name:35s} {conv:7s} cam=({pc[0]:.3f},{pc[1]:.3f},{pc[2]:.3f}) -> pixel u={u:7.1f} v={v:7.1f}")
# depth check at model's grounding pixel [174,263] and camera depth there
d=z["camera_0_depth_m"]; print("depth at model grounding pixel (u=174,v=263):",float(d[263,174]), " depth at (u=85..191,v=223..326) median:",float(np.median(d[223:326,85:191])))
# plates: BDDL plate_left_region y in [-0.325,-0.275] ; project a point there at table height
for name,p in {"plate_left_region centre":[0.0,-0.30,0.44],"plate_right_region centre":[0.0,0.30,0.44],"can_bootstrap_region centre":[0.18,-0.58,0.44],"red_coffee_mug_init_region centre":[-0.20,0.0,0.44]}.items():
    pc,(u,v)=proj(p,"opencv"); print(f"{name:35s} opencv -> u={u:7.1f} v={v:7.1f}")
print("model boxes:",boxes)
