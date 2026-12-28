"""Post-training static INT8 quantisation of a float32 ONNX classifier."""
from pathlib import Path
import contextlib
import io
import numpy as np
from .data import load_images


def quantize(model, calibration, output, samples=500, seed=47, tensorrt=False, percentile=None):
    """Write an INT8 (QDQ) copy of `model`, using `samples` images to set activation ranges.

    Weights are signed, symmetric and per-channel. Activations are unsigned with a zero
    point by default, which suits CPUs. `tensorrt` writes the only form TensorRT accepts:
    signed symmetric activations, and biases left in float.

    Ranges come from the smallest and largest value seen. `percentile` (such as 99.99)
    clips rare extremes instead, so that they do not use up the 256 levels.
    Never calibrate on the images used to report accuracy.
    """
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                          quantize_static)
    import onnx
    if Path(output).exists():
        raise FileExistsError("Choose a new output path")
    if percentile is not None and not 50 < percentile <= 100:
        raise ValueError("Percentile must be above 50 and at most 100")
    x, _ = load_images(calibration)
    if not 1 <= samples <= len(x):
        raise ValueError(f"Need between 1 and {len(x)} calibration samples")
    chosen = x[np.sort(np.random.default_rng(seed).choice(len(x), samples, replace=False))]
    name = onnx.load(str(model)).graph.input[0].name

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.batches = iter([{name: chosen[i:i+50]} for i in range(0, samples, 50)])

        def get_next(self):
            return next(self.batches, None)

    extra = {"ActivationSymmetric": tensorrt, "WeightSymmetric": True, "QuantizeBias": not tensorrt}
    if percentile is not None:
        extra["CalibPercentile"] = percentile
    with contextlib.redirect_stdout(io.StringIO()):  # the percentile method prints its progress
        quantize_static(str(model), str(output), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=QuantType.QInt8 if tensorrt else QuantType.QUInt8,
                        weight_type=QuantType.QInt8,
                        calibrate_method=CalibrationMethod.MinMax if percentile is None else CalibrationMethod.Percentile,
                        extra_options=extra)
    return {"output": str(output), "calibration_images": samples, "tensorrt": tensorrt, "percentile": percentile}
