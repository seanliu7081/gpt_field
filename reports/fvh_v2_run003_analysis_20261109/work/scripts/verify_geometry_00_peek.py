"""verify_geometry step 0: dump the raw rasters I will reason about (no analysis)."""
import numpy as np, json
from pathlib import Path
from PIL import Image
RUN = Path('/workspace/gpt_field/runs/foundation_vision_harness_V2_t04_can_obstacle_003')
VIS = RUN / 'trial/foundation_vision_harness_V2/vision'
FIG = Path('/tmp/claude-0/-workspace/ba83318d-1178-4524-a098-31607ddcba01/scratchpad/v2_run003/figures')
for rev, frame in ((2, 0), (10, 46)):
    z = np.load(VIS / f'scene_{rev:06d}_frame_{frame:06d}.npz', allow_pickle=False)
    for i in (0, 1):
        rgb = z[f'camera_{i}_rgb']
        d = z[f'camera_{i}_depth_m']
        valid = np.isfinite(d) & (d > 0)
        rows, cols = np.nonzero(valid)
        print(rev, frame, 'cam', i, 'rgb', rgb.shape, 'depth', d.shape, 'valid', int(valid.sum()),
              'rows', rows.min(), rows.max(), 'cols', cols.min(), cols.max(),
              'depth range', float(d[valid].min()), float(d[valid].max()),
              'n nonfinite', int((~np.isfinite(d)).sum()), 'n<=0', int((d <= 0).sum()))
        Image.fromarray(rgb).resize((1024, 1024), Image.NEAREST).save(FIG / f'verify_geometry_peek_f{frame}_cam{i}.png')
