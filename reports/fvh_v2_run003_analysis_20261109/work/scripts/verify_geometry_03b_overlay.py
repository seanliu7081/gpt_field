"""verify_geometry_03b_overlay.py -- visual sanity check of my truth label maps: label boundaries drawn on the saved RGB."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent))
import verify_geometry_lib as L


def edges(lab):
    e = np.zeros(lab.shape, bool)
    e[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    e[1:, :] |= lab[1:, :] != lab[:-1, :]
    return e


for rev, frame in ((2, 0), (10, 46)):
    scene, row = L.load_scene_by_revision(rev)
    tiles = []
    for ci in (0, 1):
        t = np.load(L.RES / f'verify_geometry_truth_rev{rev}_cam{ci}.npz')
        lab = t['lab']
        cls = np.where(lab < 0, 0, np.where(lab < 10, 1, np.where(lab == 10, 2, np.where(lab < 40, 3, 4))))
        rgb = scene[f'camera_{ci}_rgb'].copy()
        big = np.array(Image.fromarray(rgb).resize((1024, 1024), Image.NEAREST))
        e_obj = edges(np.where(cls == 1, lab, -5)); e_rob = edges((cls == 3).astype(int)); e_tab = edges((cls == 2).astype(int)) & ~e_obj & ~e_rob
        for e, col in ((e_tab, (0, 255, 255)), (e_obj, (0, 255, 0)), (e_rob, (255, 0, 255))):
            eb = np.kron(e, np.ones((2, 2), bool))
            # thin: keep only one of the 2x2 block pixels so the underlying image stays visible
            thin = np.zeros_like(eb); thin[::2, ::2] = eb[::2, ::2]
            big[thin] = col
        tiles.append(big)
    Image.fromarray(np.concatenate(tiles, axis=1)).save(L.FIG / f'verify_geometry_truth_overlay_frame{frame}.png')
    print('saved', L.FIG / f'verify_geometry_truth_overlay_frame{frame}.png')
