"""Decode the frozen T04/T08 initial MuJoCo state vectors (time, qpos, qvel) to read free-joint object positions.
Assumption (stated): 9 robot qpos (7 arm + 2 finger) followed by 7-number free joints; object identity is inferred from position only."""
import numpy as np, json
for name, path in (("T04", "/workspace/gpt_field/runs/foundation_vision_harness_V3_t04_can_obstacle_008/inputs/initial_state_override_initial_state.npy"),
                   ("T08", "/workspace/gpt_field/runs/foundation_vision_harness_V3_t08_bottle_obstacle_004/inputs/initial_state_override_initial_state.npy")):
    s = np.load(path)
    print(name, "shape", s.shape, "time", s[0])
    n = s.size - 1
    # solve 9 + 7k + 9 + 6k = n
    k = (n - 18) / 13.0
    print("   free-joint bodies k =", k)
    k = int(round(k))
    q = s[1:1 + 9 + 7 * k]
    print("   robot qpos", np.round(q[:9], 4).tolist())
    for i in range(k):
        o = q[9 + 7 * i: 9 + 7 * (i + 1)]
        print("   body %d pos %s quat(wxyz?) %s |q|=%.4f" % (i, np.round(o[:3], 4).tolist(), np.round(o[3:], 4).tolist(), np.linalg.norm(o[3:])))
