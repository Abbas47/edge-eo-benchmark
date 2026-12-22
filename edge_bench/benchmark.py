from pathlib import Path
import hashlib
import json
import platform
import time
import tracemalloc
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort

ort.disable_telemetry_events()


def make_model(path):
    """Seeded, UNTRAINED tiny CNN: Conv->ReLU->GlobalAvgPool->linear."""
    rng = np.random.default_rng(47)
    weights = {"w": rng.normal(0, .1, (6, 4, 3, 3)).astype("float32"),
               "b": rng.normal(0, .01, 6).astype("float32"),
               "head": rng.normal(0, .1, (6, 3)).astype("float32"),
               "bias": np.zeros(3, dtype="float32")}
    nodes = [helper.make_node("Conv", ["x", "w", "b"], ["conv"]),
             helper.make_node("Relu", ["conv"], ["relu"]),
             helper.make_node("GlobalAveragePool", ["relu"], ["pool"]),
             helper.make_node("Flatten", ["pool"], ["flat"], axis=1),
             helper.make_node("Gemm", ["flat", "head", "bias"], ["logits"])]
    graph = helper.make_graph(nodes, "synthetic-untrained-eo-cnn",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 4, 32, 32])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["N", 3])],
        initializer=[numpy_helper.from_array(v, k) for k, v in weights.items()])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return weights


def numpy_forward(x, weights):
    patches = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(2, 3))
    conv = np.einsum("ncyxij,ocij->noyx", patches, weights["w"], optimize=True)
    conv += weights["b"][None, :, None, None]
    pooled = np.maximum(conv, 0).mean(axis=(2, 3))
    return pooled @ weights["head"] + weights["bias"]


def measure(fn, x, warmup, repeats):
    for _ in range(warmup):
        fn(x)
    times = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        result = fn(x)
        times.append((time.perf_counter_ns()-start)/1e6)
    # Measure Python allocations separately so tracing does not distort timings.
    tracemalloc.start()
    fn(x)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, {"batch_latency_median_ms": float(np.median(times)),
                    "batch_latency_p95_ms": float(np.percentile(times, 95)),
                    "images_per_second": float(x.shape[0]/(np.median(times)/1000)),
                    "samples_ms": times, "peak_python_allocated_bytes": peak}


def benchmark(model, inputs, output, provider="CPUExecutionProvider", repeats=30, warmup=5,
              reference=None, synthetic=False):
    if repeats < 2 or warmup < 1:
        raise ValueError("Need at least two timed repetitions and one warmup")
    if provider not in ort.get_available_providers():
        raise ValueError(f"Requested provider unavailable: {provider}; installed: {ort.get_available_providers()}")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "report.json").exists():
        raise FileExistsError("Choose a fresh output directory")
    t0 = time.perf_counter()
    with np.load(inputs, allow_pickle=False) as data:
        raw = data["x"]
        if raw.dtype != np.float32 or raw.ndim != 4 or not raw.size or not np.isfinite(raw).all():
            raise ValueError("x must be a nonempty finite float32 NCHW tensor")
        x = np.ascontiguousarray(raw)
        labels = data["labels"].copy() if "labels" in data else None
    load_ms = (time.perf_counter()-t0)*1000
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    t0 = time.perf_counter()
    session = ort.InferenceSession(str(model), sess_options=options, providers=[provider])
    init_ms = (time.perf_counter()-t0)*1000
    if len(session.get_inputs()) != 1 or len(session.get_outputs()) != 1:
        raise ValueError("This version supports single-input, single-output models")
    name = session.get_inputs()[0].name
    fn = lambda values: session.run(None, {name: values})[0]
    prediction, measurement = measure(fn, x, warmup, repeats)
    accuracy = None
    if labels is not None:
        if prediction.ndim != 2 or labels.shape != (x.shape[0],) or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError("Accuracy requires [N,C] class scores and integer [N] labels")
        if np.any(labels < 0) or np.any(labels >= prediction.shape[1]):
            raise ValueError("Labels outside the model's class range")
        accuracy = float(np.mean(prediction.argmax(axis=1) == labels))
    report = {"synthetic": synthetic, "model_status": "seeded UNTRAINED demo CNN" if synthetic else "user-supplied; training provenance not verified",
              "model_sha256": hashlib.sha256(Path(model).read_bytes()).hexdigest(),
              "inputs_sha256": hashlib.sha256(Path(inputs).read_bytes()).hexdigest(),
              "input_shape": list(x.shape), "input_dtype": str(x.dtype),
              "requested_provider": provider, "session_providers": session.get_providers(),
              "provider_note": "Provider configuration does not prove every node ran on that accelerator",
              "platform": platform.platform(), "cpu": platform.processor(),
              "onnxruntime": ort.__version__, "numpy": np.__version__,
              "warmup_runs": warmup, "timed_runs": repeats, "ort_threads": 1,
              "input_load_and_contiguity_ms": load_ms, "session_init_ms": init_ms,
              "memory_measurement": "One separate extra inference; allocation tracing disabled for timed repetitions",
              "classification_accuracy": accuracy, "runtimes": {"onnxruntime": measurement},
              "limitations": ["Inputs already preprocessed; this is not sensor-to-result end-to-end timing",
                              "CPU input/output transfers are included in session.run timing",
                              "Python allocations exclude native/runtime/GPU memory",
                              "Synthetic demo provides numerical parity, not EO task accuracy",
                              "No Jetson, TensorRT, energy or power measurements unless explicitly run on that hardware"]}
    if reference is not None:
        ref, ref_measurement = measure(reference, x, warmup, repeats)
        report["runtimes"]["numpy_reference"] = ref_measurement
        report["max_absolute_error"] = float(np.max(np.abs(prediction-ref)))
        report["numerical_parity"] = bool(np.allclose(prediction, ref, rtol=1e-4, atol=1e-5))
        if not report["numerical_parity"]:
            raise RuntimeError("ONNX output failed reference parity")
    np.save(out / "predictions.npy", prediction)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    plot(report, out)
    return report


def plot(report, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    names = list(report["runtimes"])
    med = [report["runtimes"][n]["batch_latency_median_ms"] for n in names]
    ax.bar(names, med, color=["#2563eb", "#0d9488"][:len(names)])
    ax.set_ylabel("Median batch latency (ms), lower is better")
    ax.set_title("Untrained synthetic CNN · CPU benchmark" if report["synthetic"] else "ONNX runtime benchmark")
    fig.tight_layout()
    fig.savefig(out / "preview.png", dpi=140)
    plt.close(fig)


def demo(output="demo-output", repeats=30):
    out = Path(output)
    if (out / "report.json").exists():
        raise FileExistsError("Choose a fresh output directory")
    out.mkdir(parents=True, exist_ok=True)
    weights = make_model(out / "demo-untrained.onnx")
    np.savez_compressed(out / "inputs.npz", x=np.random.default_rng(47).random((4, 4, 32, 32), dtype=np.float32))
    return benchmark(out / "demo-untrained.onnx", out / "inputs.npz", out,
                     repeats=repeats, reference=lambda x: numpy_forward(x, weights), synthetic=True)
