"""Compare ONNX classifiers on the same labelled images: accuracy, latency, size and memory."""
from pathlib import Path
import hashlib
import json
import platform
import subprocess
import sys
import time
import numpy as np
import onnxruntime as ort
from .data import load_images
from .providers import gpu_state, node_placement, open_session


def device():
    """Best available description of the machine, including the board name on a Jetson."""
    info = {"platform": platform.platform(), "machine": platform.machine()}
    board, cpu = Path("/proc/device-tree/model"), Path("/proc/cpuinfo")
    if board.exists():
        info["board"] = board.read_text(errors="replace").strip("\x00\n ")
    if cpu.exists():
        lines = cpu.read_text(errors="replace").splitlines()
        info["cpu"] = next((s.split(":", 1)[1].strip() for s in lines if s.startswith("model name")), "unknown")
        flags = next((s for s in lines if s.lower().startswith(("flags", "features"))), "").split()
        info["int8_instructions"] = sorted({"avx512_vnni", "avx_vnni", "asimddp", "i8mm"} & set(flags))
    return info


def predict(session, x, batch=100):
    name = session.get_inputs()[0].name
    return np.concatenate([session.run(None, {name: x[i:i+batch]})[0] for i in range(0, len(x), batch)])


def session_memory(model, provider, threads, options, shape):
    """Bytes of host and GPU memory for one session, from a fresh process; empty where /proc is missing."""
    if not Path("/proc/self/statm").exists():
        return {"host": None, "gpu": None}
    code = "import json, sys; from edge_bench.providers import probe; probe(*json.loads(sys.argv[1]))"
    result = subprocess.run([sys.executable, "-c", code, json.dumps([str(model), provider, threads, options, shape])],
                            capture_output=True, text=True, check=True)
    return json.loads(result.stdout.split("PROBE")[-1])


def compare(models, inputs, output, provider="CPUExecutionProvider", repeats=500, warmup=50, threads=1,
            batch_size=1, provider_options=None):
    """Measure every model on every image. The first model is the baseline.

    A later model that the provider rejects is reported with its error, not dropped.
    """
    if repeats < 10 or warmup < 1 or threads < 1 or batch_size < 1:
        raise ValueError("Need at least 10 repeats, 1 warmup, 1 thread and a batch of 1")
    options = dict(provider_options or {})
    paths = [Path(m) for m in models]
    if len({p.stem for p in paths}) != len(paths):
        raise ValueError("Model file names must be different")
    out = Path(output)
    if (out / "comparison.json").exists():
        raise FileExistsError("Choose a fresh output directory")
    x, labels = load_images(inputs)
    if labels is None or labels.shape != (len(x),) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("compare needs integer labels with shape [N]")
    if batch_size > len(x):
        raise ValueError("Batch is larger than the number of images")
    gpu_before = gpu_state()
    scores, sessions, build, failed = {}, {}, {}, {}
    first = x[:batch_size]
    for i, p in enumerate(paths):
        try:
            scores[p.stem] = predict(open_session(p, provider, threads, options), x)
            # A separate session for timing, so that it only ever sees one input shape.
            start = time.perf_counter()
            session = open_session(p, provider, threads, options)
            session.run(None, {session.get_inputs()[0].name: first})
            build[p.stem] = time.perf_counter()-start
            sessions[p.stem] = session
        except Exception as error:  # provider errors have no common type
            if i == 0:
                raise
            scores.pop(p.stem, None)
            failed[p.stem] = f"{type(error).__name__}: {error}"[:500]
    paths = [p for p in paths if p.stem in sessions]
    classes = next(iter(scores.values())).shape[1]
    if any(s.shape != (len(x), classes) for s in scores.values()) or labels.min() < 0 or labels.max() >= classes:
        raise ValueError("Models must give [N,C] scores that cover every label")

    # Models take turns within each repeat, so slow drift in the machine's speed affects them equally.
    times = {k: [] for k in sessions}
    starts = len(x)-batch_size+1
    for r in range(warmup+repeats):
        i = r*batch_size % starts
        images = np.ascontiguousarray(x[i:i+batch_size])
        for k, s in sessions.items():
            name = s.get_inputs()[0].name
            start = time.perf_counter_ns()
            s.run(None, {name: images})
            if r >= warmup:
                times[k].append((time.perf_counter_ns()-start)/1e6)

    base = paths[0].stem
    base_hit = scores[base].argmax(1) == labels
    results = {}
    for p in paths:
        k, guess = p.stem, scores[p.stem].argmax(1)
        hit = guess == labels
        change = hit.astype(float)-base_hit
        half = 1.96*change.std()/np.sqrt(len(x))
        confusion = np.zeros((classes, classes), dtype=int)
        np.add.at(confusion, (labels, guess), 1)
        memory = session_memory(p, provider, threads, options, first.shape)
        results[k] = {
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "size_bytes": p.stat().st_size,
            "accuracy": float(hit.mean()),
            "accuracy_change_vs_baseline": float(change.mean()),
            "accuracy_change_95_percent_interval": [float(change.mean()-half), float(change.mean()+half)],
            "same_prediction_as_baseline": float(np.mean(guess == scores[base].argmax(1))),
            "recall_by_class": [None if not n else float(confusion[i, i]/n) for i, n in enumerate(confusion.sum(1))],
            "confusion_rows_true_columns_predicted": confusion.tolist(),
            "latency_ms_median": float(np.median(times[k])), "latency_ms_p95": float(np.percentile(times[k], 95)),
            "speedup_vs_baseline": float(np.median(times[base])/np.median(times[k])),
            "images_per_second": float(1000*batch_size/np.median(times[k])),
            "session_memory_bytes": memory["host"], "gpu_memory_bytes": memory["gpu"],
            "start_and_first_run_seconds": build[k],
            "operations_by_provider": node_placement(p, provider, threads, options, first),
            "session_providers": sessions[k].get_providers()}
    report = {"baseline": base, "images": len(x), "inputs_sha256": hashlib.sha256(Path(inputs).read_bytes()).hexdigest(),
              "latency_batch_size": batch_size, "input_shape": list(first.shape), "threads": threads, "repeats": repeats,
              "warmup": warmup, "provider": provider, "provider_options": options,
              "device": device(), "gpu_before": gpu_before, "gpu_after": gpu_state(), "onnxruntime": ort.__version__,
              "numpy": np.__version__, "models": results, "failed_models": failed,
              "limitations": ["Timing covers session.run only: no sensor readout, tiling, scaling or disk access",
                              "GPU timing includes copying the input to the GPU and the result back",
                              "GPU memory is the whole process, including the CUDA context",
                              "Results apply to this machine; INT8 speed depends strongly on the processor"]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    plot(report, out / "comparison.png")
    return report


def plot(report, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(report["models"])
    rows = [report["models"][n] for n in names]
    panels = [("Wrong predictions (%)", [100*(1-r["accuracy"]) for r in rows], "{:.1f}"),
              (f"Median time per call, {report['latency_batch_size']} image(s) (ms)", [r["latency_ms_median"] for r in rows], "{:.2f}"),
              ("File size (KB)", [r["size_bytes"]/1000 for r in rows], "{:.0f}")]
    if all(r["session_memory_bytes"] is not None for r in rows):
        panels.append(("Session memory (MB)", [r["session_memory_bytes"]/1e6 for r in rows], "{:.1f}"))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3*len(panels), .55*len(names)+1.6), sharey=True,
                             layout="constrained")
    colors = ["#c8641b" if "int8" in n else "#0b5fa5" for n in names]
    for ax, (title, values, form) in zip(axes, panels):
        bars = ax.barh(names, values, color=colors, height=.62)
        ax.bar_label(bars, [form.format(v) for v in values], padding=3, fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0, max(values)*1.25 or 1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=8)
    axes[0].invert_yaxis()
    fig.supxlabel("Lower is better in every panel", fontsize=9)
    fig.savefig(path, dpi=140)
    plt.close(fig)
