"""Prepare GPU providers, and check where a model's operations really ran."""
from collections import Counter
from pathlib import Path
import json
import os
import subprocess
import tempfile
import numpy as np
import onnxruntime as ort


def parse_options(pairs):
    """Turn ["trt_fp16_enable=True"] into {"trt_fp16_enable": "True"}."""
    if any("=" not in p for p in pairs or []):
        raise ValueError("Provider options must look like name=value")
    return dict(p.split("=", 1) for p in pairs or [])


def prepare(provider):
    """Load the CUDA and TensorRT libraries that were installed with pip."""
    if provider == "CPUExecutionProvider":
        return
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    if provider == "TensorrtExecutionProvider":
        try:
            import tensorrt  # noqa: F401  loads libnvinfer; a system-wide TensorRT also works
        except ImportError:
            pass


def open_session(model, provider, threads, options=None, profile=None):
    if provider not in ort.get_available_providers():
        raise ValueError(f"Requested provider unavailable: {provider}; installed: {ort.get_available_providers()}")
    prepare(provider)
    settings = ort.SessionOptions()
    settings.intra_op_num_threads, settings.inter_op_num_threads = threads, 1
    if profile:
        settings.enable_profiling, settings.profile_file_prefix = True, str(profile)
    # On loading, ONNX Runtime turns float biases into INT32 ones. TensorRT rejects those, so each
    # would run on the CPU and split the network into pieces.
    skip = {"disabled_optimizers": ["WeightBiasQuantization"]} if provider == "TensorrtExecutionProvider" else {}
    session = ort.InferenceSession(str(model), sess_options=settings,
                                   providers=[(provider, dict(options or {}))], **skip)
    session.disable_fallback()
    if provider not in session.get_providers():
        raise RuntimeError(f"{provider} did not start and ONNX Runtime fell back to {session.get_providers()}")
    if len(session.get_inputs()) != 1 or len(session.get_outputs()) != 1:
        raise ValueError("This version supports single-input, single-output models")
    return session


def node_placement(model, provider, threads, options, x):
    """Number of executed operations per provider, read from an ONNX Runtime profile.

    TensorRT fuses everything it accepts into one operation, so 1 is the expected count there.
    """
    with tempfile.TemporaryDirectory() as folder:
        session = open_session(model, provider, threads, options, profile=Path(folder) / "p")
        session.run(None, {session.get_inputs()[0].name: x})
        events = json.loads(Path(session.end_profiling()).read_text())
    ran = {(e["name"], e["args"]["provider"]) for e in events
           if e.get("cat") == "Node" and e.get("args", {}).get("provider")}
    return dict(Counter(p for _, p in ran))


def smi(fields, query="--query-gpu"):
    try:
        result = subprocess.run(["nvidia-smi", f"{query}={fields}", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, check=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return []
    return [[v.strip() for v in line.split(",")] for line in result.stdout.splitlines() if line.strip()]


def gpu_state():
    """Name, driver, clocks, temperature and power now; None without nvidia-smi."""
    names = ["name", "driver_version", "memory.total", "clocks.sm", "clocks.mem", "temperature.gpu",
             "power.draw", "power.limit", "pstate"]
    rows = smi(",".join(names))
    return dict(zip(names, rows[0])) if rows else None


def resident():
    with open("/proc/self/statm") as file:
        return int(file.read().split()[1])*os.sysconf("SC_PAGE_SIZE")


def probe(model, provider, threads, options, shape):
    """Runs in a fresh process: memory added by one session and 20 runs."""
    prepare(provider)
    x = np.random.default_rng(0).random(shape, dtype=np.float32)
    before = resident()
    session = open_session(model, provider, threads, options)
    for _ in range(20):
        session.run(None, {session.get_inputs()[0].name: x})
    gpu = [r[1] for r in smi("pid,used_memory", "--query-compute-apps") if r[0] == str(os.getpid())]
    print("PROBE"+json.dumps({"host": resident()-before,
                              "gpu": int(gpu[0])*2**20 if gpu and gpu[0].isdigit() else None}))
