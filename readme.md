# eddyson

Requires Python 3.10 or newer.

From the package directory, install into your active environment:

```bash
python -m pip install -e .
```

For plotting, VTK files, and HAWC2 output:

```bash
python -m pip install -e '.[all]'
```

For development and tests:

```bash
python -m pip install -e '.[all,dev]'
python -m pytest
```

CPU energy measurements use readable Linux powercap/RAPL counters. GPU
measurements need an NVIDIA driver with `nvidia-smi` power telemetry. These are only needed
when using the corresponding meters.

