# EO inference runtime benchmark

[![Tests](https://github.com/Abbas47/edge-eo-benchmark/actions/workflows/tests.yml/badge.svg)](https://github.com/Abbas47/edge-eo-benchmark/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Measure ONNX runtime latency and numerical agreement with a separate NumPy implementation.** Includes a deterministic, untrained four-band CNN so the full benchmark can run without downloaded weights or a GPU.

![Actual CPU timing on an untrained synthetic CNN](examples/synthetic/preview.png)

The demo is an engineering correctness and timing example. It does not demonstrate trained Earth Observation classification accuracy or Jetson/TensorRT performance.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m edge_bench demo --output demo-output --repeats 30
python -m pytest -q
```

## What is measured

```mermaid
flowchart LR
  A[Preprocessed NCHW input] --> B[Warmup]
  B --> C[Repeated inference]
  C --> D[Median / p95 / throughput]
  C --> E[NumPy parity for demo]
  D --> F[JSON report + chart]
```

The demo graph is Conv → ReLU → global average pooling → linear class scores. ONNX weights and the independent NumPy calculation use the same seeded parameters. Agreement is checked with `rtol=1e-4`, `atol=1e-5`.

The report separates input loading, session initialization and warmed inference. Latency is per **batch**, not per image. Throughput derives from batch size and median latency. Warmup is excluded. One ONNX Runtime CPU thread is used; NumPy/BLAS settings depend on the environment. For comparison, set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` before running Python.

Python allocation memory is measured in a separate extra inference, with tracing disabled during timed repetitions.

## Benchmark a real classification model

Provide one float32 NCHW input and one output tensor in your ONNX graph. Create an NPZ with `x`; optional `labels` must be integer class IDs with shape `[N]`.

```python
import numpy as np
# Use exactly the channel order and normalization used during training.
np.savez_compressed('data/inputs.npz', x=preprocessed_images.astype('float32'), labels=class_ids)
```

```bash
python -m edge_bench run --model data/model.onnx \
  --inputs data/inputs.npz --provider CPUExecutionProvider \
  --warmup 5 --repeats 50 --output run-output
```

Classification accuracy is reported only when valid labels accompany `[N,C]` scores. No accuracy is fabricated for the synthetic model. The runtime runner can emit other single output tensors, but segmentation/detection task metrics are not implemented.

## Accelerator extension

The default `onnxruntime` package is a CPU build. On an appropriate machine, install a compatible ONNX Runtime build and accelerator dependencies following [ONNX Runtime execution-provider documentation](https://onnxruntime.ai/docs/execution-providers/). Pass the exact installed provider name with `--provider`. Unavailable providers fail explicitly. A configured accelerator provider does not prove every node was offloaded; profile actual node placement before making accelerator claims.

For a Jetson case study, also record device model, power mode, clocks, temperature, JetPack/runtime versions, input dimensions and batch size. Add measured GPU memory and power separately. The current implementation records Python allocation peaks, not native/GPU memory. Float16/int8 conversion, energy measurement and a C++ runner are future extensions.

## Reproducibility and limits

`report.json` records model/input checksums, OS, NumPy/ORT versions, available session providers, raw timing samples and numerical error. `predictions.npy` contains actual scores. The committed report is a local CPU measurement on **untrained synthetic inputs**; it cannot predict performance on a trained detector or spacecraft hardware.

Disk loading and image preprocessing are outside warmed inference timing. `session.run` includes CPU input/output handling. This is not sensor-to-result latency. CPU model/hardware identification may be incomplete in a container. Tests check independent convolution parity, absent-provider rejection and honest absence of accuracy.

See [development and provenance](DEVELOPMENT.md). Code and generated demo: MIT. Third-party model weights require separate provenance and licensing.

## Verification

3 automated tests passed locally on CPython 3.12 using the installable package.
The workflow above runs tests and the synthetic demo on Python 3.11 and 3.12.
Check the badge or Actions tab for the current remote result. All committed example
outputs use synthetic inputs; their scope and limitations are documented above.
