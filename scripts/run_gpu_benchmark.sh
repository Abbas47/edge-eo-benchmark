#!/usr/bin/env bash
# Benchmark the EuroSAT models on an NVIDIA GPU: CPU, CUDA, TensorRT and TensorRT with FP16.
#
#   bash scripts/run_gpu_benchmark.sh
#
# Needs Linux x86_64, a Turing or newer GPU, driver r580 or later, git, and about 10 GB of disk.
# Everything is installed inside ./gpu-work, without sudo; delete that folder to undo it.
# The result is ./gpu-results.tar.gz.
# ONLY=tensorrt limits the runs by name; MODELS="plain-fp32 plain-int8-trt" limits the models.
set -uo pipefail
cd "$(dirname "$0")/.."
REPO=$PWD
WORK=$REPO/gpu-work
OUT=$REPO/gpu-results
TEST=${TEST_NPZ:-$WORK/eurosat/test.npz}
REPEATS=${REPEATS:-2000}
stop() { echo; echo "STOPPED: $*"; exit 1; }

command -v nvidia-smi >/dev/null || stop "nvidia-smi not found, so there is no working NVIDIA driver."
command -v git >/dev/null || stop "git is missing. Install it with: sudo apt install git"
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
[ "${DRIVER%%.*}" -ge 580 ] || stop "driver $DRIVER is too old; CUDA 13 needs 580 or later."
[ -e "$OUT" ] && stop "gpu-results already exists. Rename or delete it first."
mkdir -p "$WORK" "$OUT"
export UV_CACHE_DIR=$WORK/uv-cache UV_PYTHON_INSTALL_DIR=$WORK/python

echo "== 1/4 Installing (first run downloads several GB)"
if [ ! -x "$WORK/uv/uv" ]; then
  mkdir -p "$WORK/uv"
  URL=https://github.com/astral-sh/uv/releases/download/0.11.32/uv-x86_64-unknown-linux-gnu.tar.gz
  { command -v curl >/dev/null && curl -fsSL "$URL" || wget -qO- "$URL"; } | tar xz -C "$WORK/uv" --strip-components=1 \
    || stop "could not download uv, the Python installer."
fi
UV=$WORK/uv/uv
[ -x "$WORK/env/bin/python" ] || "$UV" venv -q -p 3.12 "$WORK/env" || stop "could not create the Python environment."
PY=$WORK/env/bin/python
# ONNX Runtime GPU 1.32 is built for CUDA 13.0 and TensorRT 10, so TensorRT 11 does not load.
# The NVIDIA libraries are pinned to the CUDA 13.0 release, which matches driver r580.
"$UV" pip install -p "$PY" "onnxruntime-gpu[cuda,cudnn]==1.32.0" "nvidia-cuda-runtime==13.0.96" \
  "nvidia-cublas==13.1.0.3" "nvidia-nvjitlink==13.0.88" "nvidia-cuda-nvrtc==13.0.88" "nvidia-cufft==12.0.0.61" \
  "nvidia-cudnn-cu13==9.17.1.4" "tensorrt-cu13==10.16.1.11" "onnx>=1.17,<2" "numpy>=2,<3" \
  "matplotlib>=3.9,<4" "pillow>=11" || stop "package installation failed; the message above says why."
# --no-deps: the project asks for the CPU build of ONNX Runtime, which would clash with the GPU build.
"$UV" pip install -q -p "$PY" --no-deps --reinstall "$REPO" || stop "could not install this project."
SITE=$("$PY" -c "import site; print(site.getsitepackages()[0])")
export LD_LIBRARY_PATH=$SITE/tensorrt_libs:$SITE/nvidia/cu13/lib:$SITE/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}

echo "== 2/4 Preparing the 5,000 test images"
if [ ! -f "$TEST" ]; then
  [ -d "$WORK/EuroSat" ] || git clone -q --depth 1 https://github.com/MuhammedM294/EuroSat "$WORK/EuroSat" \
    || stop "could not download EuroSAT."
  "$PY" scripts/prepare_eurosat.py --images "$WORK/EuroSat/dataset_rgb" --output "$WORK/eurosat" \
    || stop "could not prepare the images."
fi

echo "== 3/4 Measuring"
ALL=${MODELS:-"plain-fp32 plain-int8 plain-int8-trt plain-int8-trt-minmax separable-fp32 separable-int8 separable-int8-trt separable-int8-trt-minmax"}
measure() {  # name provider batch options...
  local name=$1 provider=$2 batch=$3; shift 3
  [[ $name == ${ONLY:-}* ]] || return 0
  local repeats=$REPEATS; [ "$batch" -gt 1 ] && repeats=$((REPEATS/10))
  printf '%-24s' "$name"
  local models=(); for m in $ALL; do models+=("models/eurosat-$m.onnx"); done
  if "$PY" -m edge_bench compare --models "${models[@]}" --inputs "$TEST" --output "$OUT/$name" \
      --provider "$provider" --batch-size "$batch" --repeats "$repeats" --warmup 50 \
      ${1:+--provider-options "$@"} >"$OUT/$name.log" 2>&1
  then echo "done"; else echo "FAILED, see gpu-results/$name.log"; tail -2 "$OUT/$name.log"; fi
}
for batch in 1 64; do
  measure "cpu-batch$batch" CPUExecutionProvider $batch
  measure "cuda-batch$batch" CUDAExecutionProvider $batch
  measure "tensorrt-batch$batch" TensorrtExecutionProvider $batch
  measure "tensorrt-fp16-batch$batch" TensorrtExecutionProvider $batch trt_fp16_enable=True
done

echo "== 4/4 Summary"
"$PY" - "$OUT" <<'PYTHON'
import json, sys
from pathlib import Path
print(f"{'run':24}{'model':28}{'accuracy':>9}{'ms/call':>9}{'images/s':>10}  ran on")
for path in sorted(Path(sys.argv[1]).glob("*/comparison.json")):
    report = json.loads(path.read_text())
    for name, m in report["models"].items():
        where = ", ".join(f"{k.replace('ExecutionProvider', '')} {v}" for k, v in m["operations_by_provider"].items())
        print(f"{path.parent.name:24}{name.replace('eurosat-', ''):28}{100*m['accuracy']:8.2f}%"
              f"{m['latency_ms_median']:9.3f}{m['images_per_second']:10.0f}  {where}")
    for name in report["failed_models"]:
        print(f"{path.parent.name:24}{name.replace('eurosat-', ''):28}  not supported")
PYTHON
# Logs contain local paths; remove the home folder name before sharing.
sed -i "s|$HOME|~|g" "$OUT"/*.log
tar czf gpu-results.tar.gz -C "$REPO" gpu-results
echo; echo "Finished. Send back this file: $REPO/gpu-results.tar.gz"
