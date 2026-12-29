"""Run one device in its own process; save logits plus runtime and memory measurements.

Usage: python scripts/run_inference.py --device cpu|mps [--runs 3] [--case BRATS_457] [--standard-conv]
BRATS_457 writes to outputs/; any other case writes to outputs/cases/<case>/.
--standard-conv uses PyTorch's own convolution on the CPU, as a reference for the low-memory
version. It saves to *_cpu_reference files and needs about 22 GB, so a 16 GB Mac will swap.
"""
import argparse, ctypes, json, os, platform, resource, sys, threading, time
from pathlib import Path

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "1.0")  # error out, don't swap
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.8")   # must be below the high one
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"                   # no silent CPU fallback
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mri_seg.model import load_model, predict_logits
from mri_seg.paths import FIRST_CASE, WEIGHTS, case_dir, output_dir
from mri_seg.preprocessing import load_msd_image, normalize

p = argparse.ArgumentParser()
p.add_argument("--device", choices=["cpu", "mps"], required=True)
p.add_argument("--runs", type=int, default=3)
p.add_argument("--case", default=FIRST_CASE)
p.add_argument("--standard-conv", action="store_true", help="CPU only: skip the low-memory convolution")
p.add_argument("--out", type=Path, help="override the output folder")
a = p.parse_args()
if a.standard_conv and a.device != "cpu": p.error("--standard-conv needs --device cpu")
name = "cpu_reference" if a.standard_conv else a.device

_lib = ctypes.CDLL("/usr/lib/libproc.dylib")
def footprint() -> tuple[int, int]:
    """(current, lifetime peak) macOS physical footprint: covers CPU and Metal memory."""
    buf = (ctypes.c_uint64 * 64)()
    if _lib.proc_pid_rusage(os.getpid(), 4, buf): raise OSError("proc_pid_rusage failed")
    # rusage_info_v4: 16-byte uuid, then uint64 fields; [9]=phys_footprint, [30]=lifetime max
    return buf[9], buf[30]

x = normalize(load_msd_image(case_dir(a.case) / "image.nii.gz").image)
net = load_model(WEIGHTS, a.device, slabs=False if a.standard_conv else None)
before, peak_driver, stop = footprint()[0], 0, threading.Event()
def watch():
    global peak_driver
    while not stop.wait(0.02):
        peak_driver = max(peak_driver, torch.mps.driver_allocated_memory())
if a.device == "mps": threading.Thread(target=watch, daemon=True).start()

times, first, repeat_diff = [], None, 0.0
for i in range(a.runs + 1):            # run 0 is a warm-up, reported separately
    t = time.perf_counter()
    y = predict_logits(net, x)         # returns CPU data, so GPU work has finished
    times.append(time.perf_counter() - t); print(f"run {i}: {times[-1]:.2f}s", flush=True)
    if first is None: first = y
    else: repeat_diff = max(repeat_diff, float((y - first).abs().max()))
stop.set()
now, peak = footprint(); G = 2**30
out = a.out or output_dir(a.case)
out.mkdir(parents=True, exist_ok=True)
np.save(out / f"logits_{name}.npy", y.numpy())
r = dict(case=a.case, device=a.device, torch=torch.__version__, macos=platform.mac_ver()[0], dtype="float32",
         cpu_threads=torch.get_num_threads(), warmup_s=times[0], runs_s=times[1:],
         median_s=float(np.median(times[1:])), footprint_before_inference_gb=before / G,
         peak_footprint_gb=peak / G, max_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / G,
         mps_driver_peak_gb=peak_driver / G if a.device == "mps" else None,
         max_logit_diff_between_repeats=repeat_diff, finite=bool(torch.isfinite(y).all()))
(out / f"benchmark_{name}.json").write_text(json.dumps(r, indent=2)); print(json.dumps(r, indent=2))
