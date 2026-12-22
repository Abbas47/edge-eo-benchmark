import argparse
from .benchmark import demo, benchmark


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
    a = vars(p.parse_args())
    command = a.pop("command")
    (demo if command == "demo" else benchmark)(**a)


if __name__ == "__main__":
    main()
