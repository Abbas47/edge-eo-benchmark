# Development notes

This is separate from the software I worked on at previous employers.

The demo network is simulated and untrained. The land-cover models were trained for this repository on
public EuroSAT images and measured on two CPUs and a laptop RTX 2060.

Still to do: a Jetson or other edge board, energy use, whole scenes, and regions that are not in the
training data.

To work on it, install with `python -m pip install -e '.[dev]'` and run `python -m pytest -q`.
`python -m edge_bench --help` lists the commands. Each run needs a new output folder.

There is a Dockerfile, but I have not built or run the container yet.
The code is MIT. Data and model weights from others keep their own licences.
