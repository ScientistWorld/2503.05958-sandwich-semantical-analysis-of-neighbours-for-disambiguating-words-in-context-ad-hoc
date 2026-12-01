"""Run a python module on a chosen visible GPU without touching CUDA_VISIBLE_DEVICES.

usage: python on_device.py <gpu_index> <module> [module args...]
`torch.device("cuda")` (what method/sandwich.py uses) resolves to the current
device, so selecting it here is enough.  Falls back to the last visible GPU."""
import os
import runpy
import sys

import torch

sys.path.insert(0, os.getcwd())  # run from the workspace root so `method` / `data` import

idx = int(sys.argv[1])
module = sys.argv[2]
if torch.cuda.is_available():
    idx = min(idx, torch.cuda.device_count() - 1)
    torch.cuda.set_device(idx)
    print(f"[on_device] {module} on cuda:{idx} ({torch.cuda.get_device_name(idx)})", flush=True)
sys.argv = [module] + sys.argv[3:]
runpy.run_module(module, run_name="__main__", alter_sys=True)
