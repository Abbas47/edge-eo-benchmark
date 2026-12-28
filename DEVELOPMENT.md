# Development and provenance

This is a new portfolio reference implementation prepared with AI assistance.
It is not a release of former-employer software. The demo fixtures are
generated deterministically and are explicitly synthetic.

Install with `python -m pip install -e '.[dev]'`, then run `python -m pytest -q`.
Run `python -m edge_bench --help` for commands. Output directories must be fresh.

The land-cover models were trained for this repository on public EuroSAT images.
They were measured on two CPUs and a laptop RTX 2060. Not done yet: measurements on
a Jetson or other edge hardware, energy use, and tests on whole scenes or on regions
absent from the training data.

GitHub Actions runs the tests and synthetic demo; see the README badge and Actions
tab for current results. Docker packaging is provided, but the container has not
been locally built or executed.
Code is MIT; external datasets and model weights retain their own licenses.
