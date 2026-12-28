# EO inference runtime benchmark

[![Tests](https://github.com/Abbas47/edge-eo-benchmark/actions/workflows/tests.yml/badge.svg)](https://github.com/Abbas47/edge-eo-benchmark/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Compare ONNX image classifiers the way an onboard computer would care about: accuracy, time per image, file size and memory.** Includes two small land-cover networks trained on real Sentinel-2 images, measured on two CPUs, CUDA and TensorRT.

## FP16 or INT8? Two networks, 5,000 real test images, one RTX 2060

![Speed on a laptop CPU and RTX 2060](examples/eurosat/speed.png)

- **FP16 on TensorRT is the easy gain.** It doubled throughput in batches with no accuracy loss and no calibration. INT8 added another 10 to 15%.
- **INT8 can fail silently.** The standard INT8 files ran on TensorRT without stopping and scored 12 to 19% instead of 96%. A speed test alone would not have shown it.
- **INT8 accuracy depends on the device.** The same file scored 96.5% on TensorRT and on a server CPU, but 93.5% on a laptop CPU that lacks the newer INT8 instructions.
- **Check where the work runs.** ONNX Runtime changed the INT8 model while loading it, which moved some steps to the CPU and hid the speed gain until it was found.

**No Jetson or flight hardware was tested.** See the [full case study](examples/eurosat/README.md), including how each problem was found and fixed.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m edge_bench compare --output compare-output \
  --models models/eurosat-plain-fp32.onnx models/eurosat-plain-int8.onnx \
  --inputs examples/eurosat/sample-200.npz
python -m pytest -q
```

This runs two trained models on 200 real test images included in the repository. `python -m edge_bench demo` runs a separate correctness check on a simulated, untrained network. [See its output](examples/synthetic/README.md).

## Commands

| Command | What it does |
| --- | --- |
| `compare` | Accuracy, time, size and memory of several labelled classifiers. The first model is the baseline |
| `quantize` | Makes a static INT8 copy of a float32 classifier. Add `--tensorrt --percentile 99.99` for TensorRT |
| `run` | Times one model, with or without labels |
| `demo` | Checks ONNX Runtime against an independent NumPy calculation |

## How `compare` measures

- **Time:** one image per call, because an onboard stream arrives one tile at a time. Models take turns within each repeat, so drift in the machine's speed affects them equally. Warmup is excluded. Median and 95th percentile are reported.
- **Accuracy:** all images, with a 95% interval for the change against the baseline. The interval is paired, because every model sees the same images.
- **Memory:** host and GPU memory for one session, measured for each model in a fresh process. Linux only. Most of it is the runtime itself, so small models look alike.
- **Placement:** the number of operations that ran on each provider, read from an ONNX Runtime profile. If the requested provider does not start, the run stops.
- **Device:** processor name, INT8 instruction support and, on a Jetson, the board name are recorded in the report.

## Benchmark a real classification model

Provide one NCHW input and one output tensor in your ONNX graph. Create an NPZ with `x`, either float32 (used as it is) or uint8 (scaled to 0 to 1); optional `labels` must be integer class IDs with shape `[N]`.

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

The default `onnxruntime` package is a CPU build. On an appropriate machine, install a compatible ONNX Runtime build and accelerator dependencies following [ONNX Runtime execution-provider documentation](https://onnxruntime.ai/docs/execution-providers/). Pass the exact installed provider name with `--provider`. Unavailable providers fail explicitly. With `run`, a configured accelerator does not prove every node was offloaded; `compare` reports the actual placement.

On a Linux desktop or laptop with an NVIDIA GPU, `bash scripts/run_gpu_benchmark.sh` installs matching CUDA and TensorRT libraries in a local folder and compares CPU, CUDA, TensorRT and TensorRT with FP16. The report records how many operations ran on each provider, because ONNX Runtime can fall back to the CPU without stopping.

On a Jetson with an ONNX Runtime build that includes TensorRT, the command would be:

```bash
python -m edge_bench compare --output jetson-output \
  --provider TensorrtExecutionProvider --repeats 2000 \
  --models models/eurosat-plain-fp32.onnx models/eurosat-plain-int8-trt.onnx \
  --inputs examples/eurosat/sample-200.npz
```

This has not been run on a Jetson yet. Record the power mode, clocks, temperature and JetPack version with the result, and measure GPU memory and power separately. Energy measurement and a C++ runner are future extensions.

## Reproducibility and limits

`report.json` records model/input checksums, OS, NumPy/ORT versions, available session providers, raw timing samples and numerical error. `predictions.npy` contains actual scores. The committed reports come from two CPUs and one laptop GPU; they cannot predict performance on a Jetson or spacecraft hardware.

Disk loading and image preprocessing are outside warmed inference timing. `session.run` includes CPU input/output handling. This is not sensor-to-result latency. CPU model/hardware identification may be incomplete in a container. Tests check convolution against NumPy, INT8 conversion, accuracy on real images, and rejection of missing providers and labels.

See [development and provenance](DEVELOPMENT.md). Code, generated demo and the trained models: MIT. `examples/eurosat/sample-200.npz` holds 200 images from [EuroSAT](https://github.com/phelber/EuroSAT) (Helber and others, 2019, MIT licence), which contain modified Copernicus Sentinel data. Third-party model weights require separate provenance and licensing.

## Verification

The workflow above runs tests and the synthetic demo on Python 3.11 and 3.12;
check the badge or Actions tab for the current result.
