"""Reconstruction methods behind one interface.

Every method implements:

* ``load(device)``: build the model and load weights (not timed).
* ``prepare(sd, accel, cf)``: masking, normalisation, coil maps (not timed).
  Returns an opaque object passed to ``run``.
* ``run(prep, steps, precision, seed)``: the timed GPU work. Returns
  ``(recon_320x320_magnitude_numpy, nfe)`` on the same scale as the target.

``uses_gpu`` is False for methods with nothing to measure on the GPU.
"""
from __future__ import annotations

REGISTRY = {
    "zero_filled_sc": ("mirovia_bench.methods.zero_filled", "ZeroFilled", {"track": "singlecoil"}),
    "zero_filled_mc": ("mirovia_bench.methods.zero_filled", "ZeroFilled", {"track": "multicoil"}),
    "unet_sc": ("mirovia_bench.methods.fastmri_nets", "UnetSingleCoil", {}),
    "varnet_mc": ("mirovia_bench.methods.fastmri_nets", "VarNetMultiCoil", {}),
    "scoremri_sc": ("mirovia_bench.methods.score_mri", "ScoreMRISingleCoil", {}),
    "scoremri_mc": ("mirovia_bench.methods.score_mri", "ScoreMRIMultiCoilHybrid", {}),
    "dds_sc": ("mirovia_bench.methods.dds", "DDSSingleCoil", {}),
    "dds_mc": ("mirovia_bench.methods.dds", "DDSMultiCoil", {}),
}


def build(name: str, options: dict | None = None):
    import importlib

    if name not in REGISTRY:
        raise KeyError(f"unknown method {name!r}; choose from {sorted(REGISTRY)}")
    module, cls, defaults = REGISTRY[name]
    kwargs = {**defaults, **(options or {})}
    return getattr(importlib.import_module(module), cls)(**kwargs)
