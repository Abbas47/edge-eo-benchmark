import argparse
from .benchmark import demo, benchmark
from .compare import compare
from .providers import parse_options
from .quantize import quantize


def main():
    p = argparse.ArgumentParser(description="EO ONNX runtime benchmark")
    s = p.add_subparsers(dest="command", required=True)
    d = s.add_parser("demo")
    d.add_argument("--output", default="demo-output")
    d.add_argument("--repeats", type=int, default=30)
    r = s.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--inputs", required=True, help="NPZ containing float32 NCHW x; optional integer labels")
    r.add_argument("--output", required=True)
    r.add_argument("--provider", default="CPUExecutionProvider")
    r.add_argument("--repeats", type=int, default=30)
    r.add_argument("--warmup", type=int, default=5)
    q = s.add_parser("quantize", help="Make a static INT8 copy of a float32 classifier")
    q.add_argument("--model", required=True)
    q.add_argument("--calibration", required=True, help="NPZ with x; use training images, never the test set")
    q.add_argument("--output", required=True, help="New .onnx path")
    q.add_argument("--samples", type=int, default=500)
    q.add_argument("--tensorrt", action="store_true", help="Signed symmetric activations and float biases")
    q.add_argument("--percentile", type=float, help="Clip rare extremes, for example 99.99")
    c = s.add_parser("compare", help="Accuracy, latency, size and memory of several classifiers")
    c.add_argument("--models", required=True, nargs="+", help="First one is the baseline")
    c.add_argument("--inputs", required=True, help="NPZ with x and integer labels")
    c.add_argument("--output", required=True)
    c.add_argument("--provider", default="CPUExecutionProvider")
    c.add_argument("--repeats", type=int, default=500)
    c.add_argument("--warmup", type=int, default=50)
    c.add_argument("--threads", type=int, default=1)
    c.add_argument("--batch-size", type=int, default=1)
    c.add_argument("--provider-options", nargs="*", metavar="NAME=VALUE", help="For example trt_fp16_enable=True")
    a = vars(p.parse_args())
    command = a.pop("command")
    if command == "compare":
        a["provider_options"] = parse_options(a["provider_options"])
    {"demo": demo, "run": benchmark, "quantize": quantize, "compare": compare}[command](**a)


if __name__ == "__main__":
    main()
