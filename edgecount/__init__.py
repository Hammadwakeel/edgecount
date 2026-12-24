"""EdgeCount: real-time people counting, line crossing and heatmaps on NVIDIA Jetson."""

import os as _os

# Small per-frame matrices (tracking, stitching) are slower with multi-threaded BLAS/OpenMP, and idle pool
# threads spin: on a 6-core Orin Nano they took 5 cores in the live service. One thread each; override via env.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_var, "1")

__version__ = "3.0.0"
