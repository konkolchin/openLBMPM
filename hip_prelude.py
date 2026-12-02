"""Opt-in HIP backend for the Numba CUDA kernels.

LBMPM_USE_HIP=1 calls numba.hip.pose_as_cuda() before any kernel module
imports numba.cuda. Unset, those imports stay on the NVIDIA CUDA path.
"""
import os

if os.environ.get("LBMPM_USE_HIP") == "1":
    from numba import hip
    hip.pose_as_cuda()
