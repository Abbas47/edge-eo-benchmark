import json
from pathlib import Path
import numpy as np
import onnx
import pytest
from edge_bench.benchmark import make_model
from edge_bench.compare import compare, predict
from edge_bench.data import load_images
from edge_bench.providers import open_session, parse_options
from edge_bench.quantize import quantize

ROOT = Path(__file__).parents[1]
SAMPLE = ROOT / "examples/eurosat/sample-200.npz"


def test_uint8_images_are_scaled_and_bad_inputs_rejected(tmp_path):
    np.savez(tmp_path / "a.npz", x=np.full((1, 3, 4, 4), 255, dtype=np.uint8))
    x, labels = load_images(tmp_path / "a.npz")
    assert x.dtype == np.float32 and x.max() == 1 and labels is None
    np.savez(tmp_path / "b.npz", x=np.zeros((1, 3, 4, 4)))
    with pytest.raises(ValueError):
        load_images(tmp_path / "b.npz")


@pytest.mark.parametrize("tensorrt,percentile", [(False, None), (True, None), (True, 99.99)])
def test_quantized_model_is_int8_and_close_to_float(tmp_path, tensorrt, percentile):
    make_model(tmp_path / "f.onnx")
    x = np.random.default_rng(1).random((60, 4, 32, 32), dtype=np.float32)
    np.savez(tmp_path / "x.npz", x=x)
    quantize(tmp_path / "f.onnx", tmp_path / "x.npz", tmp_path / "q.onnx", samples=50, tensorrt=tensorrt,
             percentile=percentile)
    graph = onnx.load(str(tmp_path / "q.onnx")).graph
    kinds = {i.name: i.data_type for i in graph.initializer}
    zero_points = {kinds[n.input[2]] for n in graph.node if n.op_type in ("QuantizeLinear", "DequantizeLinear")}
    int8, uint8, int32 = onnx.TensorProto.INT8, onnx.TensorProto.UINT8, onnx.TensorProto.INT32
    assert zero_points == ({int8} if tensorrt else {int8, uint8, int32})  # TensorRT takes INT8 only
    a, b = (predict(open_session(tmp_path / f, "CPUExecutionProvider", 1), x) for f in ("f.onnx", "q.onnx"))
    assert np.abs(a-b).max() < .1*np.ptp(a)
    with pytest.raises(FileExistsError):
        quantize(tmp_path / "f.onnx", tmp_path / "x.npz", tmp_path / "q.onnx", samples=50)


def test_compare_on_real_images(tmp_path):
    names = ["eurosat-separable-fp32", "eurosat-separable-int8", "eurosat-separable-int8-trt",
             "eurosat-separable-int8-trt-minmax"]
    report = compare([ROOT / f"models/{n}.onnx" for n in names], SAMPLE, tmp_path, repeats=10, warmup=1)
    full, int8, trt, minmax = (report["models"][n] for n in names)
    assert report["images"] == 200 and full["accuracy"] > .9
    assert abs(int8["accuracy_change_vs_baseline"]) < .03
    assert int8["size_bytes"] < .5*full["size_bytes"]
    # SeaLake (class 9) is what minimum-to-maximum ranges damage in the TensorRT form.
    assert minmax["recall_by_class"][9] < trt["recall_by_class"][9]
    assert np.sum(full["confusion_rows_true_columns_predicted"]) == 200
    json.loads((tmp_path / "comparison.json").read_text())
    with pytest.raises(FileExistsError):
        compare([ROOT / f"models/{names[0]}.onnx"], SAMPLE, tmp_path, repeats=10, warmup=1)


def test_compare_needs_labels(tmp_path):
    np.savez(tmp_path / "x.npz", x=np.zeros((2, 3, 64, 64), dtype=np.uint8))
    with pytest.raises(ValueError, match="labels"):
        compare([ROOT / "models/eurosat-plain-fp32.onnx"], tmp_path / "x.npz", tmp_path / "o", repeats=10, warmup=1)


def test_rejected_model_is_reported_not_dropped(tmp_path):
    (tmp_path / "broken.onnx").write_bytes(b"not a model")
    good = ROOT / "models/eurosat-separable-fp32.onnx"
    report = compare([good, tmp_path / "broken.onnx"], SAMPLE, tmp_path / "o", repeats=10, warmup=1, batch_size=8)
    assert list(report["models"]) == [good.stem] and "broken" in report["failed_models"]
    placed = report["models"][good.stem]["operations_by_provider"]
    assert set(placed) == {"CPUExecutionProvider"} and sum(placed.values()) > 5
    assert report["input_shape"][0] == 8
    with pytest.raises(Exception):
        compare([tmp_path / "broken.onnx"], SAMPLE, tmp_path / "o2", repeats=10, warmup=1)


def test_provider_options():
    assert parse_options(["trt_fp16_enable=True"]) == {"trt_fp16_enable": "True"} and parse_options(None) == {}
    with pytest.raises(ValueError):
        parse_options(["trt_fp16_enable"])
