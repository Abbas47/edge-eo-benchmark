# Synthetic demo output

Simulated inputs and an untrained network, not a real model. Created by `python -m edge_bench demo`. For real results, see the [EuroSAT case study](../eurosat/README.md).

![CPU timing on an untrained network](preview.png)

The demo checks that ONNX Runtime gives the same numbers as an independent NumPy calculation. The network is convolution, ReLU, global average pooling and linear scores, with seeded weights. Agreement is checked with `rtol=1e-4`, `atol=1e-5`. Its timing says nothing about a trained model.
