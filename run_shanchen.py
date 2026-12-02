"""Run a short 2-D Shan-Chen shot on the compiled GPU backend.

The upstream menu in main.py imports modules that are not in the tree.
This driver builds the model that is present and answers its prompts.
"""
import builtins
import os
import sys

import numpy as np

builtins.input = lambda *args, **kwargs: ""

root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, root)
sys.path.insert(0, os.path.join(root, "ShanChen2D"))
for _dirname in ("LBMResults", "LBMVelocity", "LBMInitial"):
    os.makedirs(os.path.expanduser("~/" + _dirname), exist_ok=True)

from ShanChenD2Q9 import ShanChenD2Q9

model = ShanChenD2Q9(os.path.join(root, "hip_check"))
model.runTypeSCmodel()
density = np.asarray(model.fluidsDensity)
peak = float(np.abs(density).max())
finite = bool(np.isfinite(density).all())
out = os.path.expanduser("~/LBMResults/shanchen_density.npy")
np.save(out, density)
print("density_shape", tuple(density.shape))
print("density_peak", peak)
print("density_file", out)
print("finite", finite)
print("PASS" if finite and peak > 0.0 else "FAIL")
