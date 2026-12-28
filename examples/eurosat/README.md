# Case study: small land-cover networks on EuroSAT

Question: for a small Earth observation classifier, what do FP16 and INT8 gain, and what can go wrong?

![Speed on a laptop CPU and RTX 2060](speed.png)

## Data and models

- **Images:** EuroSAT RGB, 27,000 Sentinel-2 patches of 64 x 64 pixels in 10 land-cover classes ([Helber and others, 2019](https://arxiv.org/abs/1709.00029), MIT licence). Obtained from [this copy](https://github.com/MuhammedM294/EuroSat) (commit `ff02f58`), checked for the published total of 27,000 and for exact duplicates (none).
- **Split:** the copy's own 22,000 training and 5,000 test images, 500 per class. Of the training images, 2,000 were held out for validation.
- **Plain network:** seven 3 x 3 convolutions, 292,954 parameters.
- **Separable network:** one 3 x 3 convolution and six depthwise-separable blocks, 82,090 parameters.
- **Training:** from scratch, 20 epochs, one seed, about 25 minutes on a CPU. No pretrained weights.

Each network has three INT8 versions, all set from 500 training images:

| File name ends in | Activations | Biases | Range |
| --- | --- | --- | --- |
| `int8` | unsigned | INT32 | smallest to largest value |
| `int8-trt` | signed, symmetric | float | clipped at the 99.99th percentile |
| `int8-trt-minmax` | signed, symmetric | float | smallest to largest value |

TensorRT accepts only the signed symmetric form ([documentation](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/architecture/capabilities.html)).

## Speed

GeForce RTX 2060 laptop GPU (driver 580.178.04, ONNX Runtime 1.32.0, TensorRT 10.16.1), and one thread of the Core i7-10750H in the same laptop. Times include copying the image to the GPU and the result back.

| Runtime | Plain, 1 image | Separable, 1 image | Plain, 64 images | Separable, 64 images |
| --- | --- | --- | --- | --- |
| CPU, full precision | 0.92 ms | 0.41 ms | 1,114/s | 2,295/s |
| CPU, INT8 | 0.73 ms | 0.54 ms | 1,462/s | 2,000/s |
| CUDA, full precision | 0.24 ms | 0.29 ms | 24,700/s | 17,700/s |
| TensorRT, full precision | 0.20 ms | 0.14 ms | 31,400/s | 35,900/s |
| TensorRT, FP16 | 0.14 ms | 0.13 ms | 68,700/s | 63,600/s |
| TensorRT, INT8 | 0.14 ms | 0.14 ms | 75,800/s | 72,800/s |

- **FP16 is the easy gain:** about twice the full-precision throughput, no calibration and no measurable accuracy loss.
- **INT8 adds 10 to 15% over FP16** in batches, and nothing for single images. On this GPU it is hard to justify the extra work.
- **One image at a time, everything on TensorRT ends near 0.14 ms.** For networks this small, starting the call and copying data probably take most of that.
- **On the CPU, INT8 helps the plain network and slows the separable one.** The same happened on a cloud Xeon with INT8 instructions: 1.6 to 1.7 times faster, and 0.7 times as fast.

## Accuracy: the same file on four targets

5,000 test images, one thread or one GPU.

| Model file | Cloud Xeon (AVX-512 VNNI) | Laptop i7 (AVX2) | CUDA | TensorRT |
| --- | --- | --- | --- | --- |
| Plain, full precision | 96.74% | 96.74% | 96.74% | 96.74% |
| Plain, `int8` | 96.66% | 96.70% | 96.66% | **19.36%** |
| Plain, `int8-trt` | 96.74% | **95.28%** | 96.74% | 96.74% |
| Separable, full precision | 96.44% | 96.44% | 96.44% | 96.44% |
| Separable, `int8` | 96.36% | 96.16% | 96.36% | **11.82%** |
| Separable, `int8-trt` | 96.48% | **93.52%** | 96.48% | 96.46% |
| Separable, `int8-trt-minmax` | **94.14%** | **92.12%** | **94.14%** | **94.14%** |

Bold marks a clear loss. FP16 on TensorRT scored 96.74% and 96.46%.

## Four things that went wrong

1. **A wrong number format gave nonsense and still finished.** Running the unsigned `int8` files on TensorRT logged errors but completed, returned scores and reported a time. Accuracy was 12 to 19%. A speed test alone would not have shown it.
2. **Rare extreme values cost accuracy.** With the range set by the largest value seen, the separable network lost 2.3 points. Most of it was one class: recall for SeaLake fell from 99.4% to 80.2%. Clipping the top 0.01% removed the loss. The signed form is more exposed to this, because values after a ReLU are never negative and half of its 256 levels go unused.
3. **The runtime changed the model while loading it.** ONNX Runtime converts float biases to INT32, which TensorRT rejects. The network was split into 9 or 15 GPU pieces with CPU steps between them, and single-image INT8 was slower than full precision (0.22 against 0.20 ms, and 0.27 against 0.14 ms). With that step turned off, each network runs as one TensorRT block. The earlier results are kept in the files ending in `before-bias-fix`.
4. **The same INT8 file is less accurate on an older CPU.** The laptop CPU has no VNNI instructions. ONNX Runtime documents that INT8 sums can overflow there ([quantisation guide](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)), which is the likely cause. The suggested remedy, a reduced weight range, was not tested.

The lesson is the same each time: check accuracy by class, on the target device, with the exact file that will be deployed, and check where the operations ran.

## How choices were made

The signed min-to-max form was tried first, and its test score is what revealed the problem. Unsigned activations and the 99.99th percentile were then chosen on the 2,000 validation images. No choice was made by comparing test scores.

## Limits

- **No Jetson or flight hardware was used.** A laptop GPU drew up to 67 W here, and its speed says little about a board with a 10 to 25 W limit. The accuracy findings for TensorRT are more likely to carry over than the speeds.
- Each GPU figure is from one run on a laptop whose clock speed and temperature varied (54 to 84 °C). Within one runtime the models took turns, but the runtimes ran one after another. Small differences between runtimes are not meaningful.
- The random split puts patches from the same regions, possibly neighbouring ones, in both training and test. Accuracy on a new region would probably be lower.
- RGB only, single seed, and patches that each contain one main class. This is not scene segmentation.
- The published result for a much larger pretrained ResNet-50 is 98.57%, on a different split.
- Energy per image was not measured.

## Reproduce

On a Linux machine with an NVIDIA GPU (Turing or newer, driver 580 or later):

```bash
bash scripts/run_gpu_benchmark.sh
```

To train and convert the models again:

```bash
pip install -e . && pip install torch onnxscript pillow
git clone --depth 1 https://github.com/MuhammedM294/EuroSat
python scripts/prepare_eurosat.py --images EuroSat/dataset_rgb --output data/eurosat
python scripts/train_eurosat.py --data data/eurosat --model separable --output run-output
python -m edge_bench quantize --model run-output/eurosat-separable-fp32.onnx \
  --calibration data/eurosat/train.npz --output run-output/eurosat-separable-int8-trt.onnx \
  --tensorrt --percentile 99.99
```

Retraining gives slightly different numbers. The exact models used here are in [`models`](../../models), and every measurement is in [`results`](results).
