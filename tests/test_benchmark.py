import numpy as np
import onnxruntime as ort
import pytest
from edge_bench.benchmark import make_model, numpy_forward, demo, benchmark


def test_onnx_matches_independent_numpy_conv(tmp_path):
    weights = make_model(tmp_path / "test.onnx")
    x = np.random.default_rng(3).normal(size=(2, 4, 32, 32)).astype("float32")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(tmp_path / "test.onnx"), sess_options=options, providers=["CPUExecutionProvider"])
    actual = session.run(None, {"x": x})[0]
    np.testing.assert_allclose(actual, numpy_forward(x, weights), rtol=1e-4, atol=1e-5)


def test_benchmark_records_only_measured_accuracy(tmp_path):
    report = demo(tmp_path, repeats=2)
    assert report["classification_accuracy"] is None
    assert report["numerical_parity"]
    assert len(report["runtimes"]["onnxruntime"]["samples_ms"]) == 2


def test_missing_provider_fails_instead_of_silent_fallback(tmp_path):
    with pytest.raises(ValueError, match="unavailable"):
        benchmark("unused", "unused", tmp_path, provider="NonexistentExecutionProvider")
