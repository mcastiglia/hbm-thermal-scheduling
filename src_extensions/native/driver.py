"""Python interface to the project-owned, step-able Ramulator driver."""

import ctypes
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _library():
    root = Path(__file__).resolve().parents[2]
    path = Path(os.environ.get("HBM_NATIVE_LIBRARY", root / "build/native/libhbm_epoch_driver.so"))
    try:
        library = ctypes.CDLL(str(path.resolve()))
    except OSError as error:
        raise RuntimeError(
            f"Cannot load {path}. Build the native driver using the README."
        ) from error

    pointer = ctypes.c_void_p
    text = ctypes.c_char_p
    library.hbm_create.argtypes = [text, text, ctypes.c_bool, ctypes.c_int64, ctypes.c_uint64]
    library.hbm_create.restype = pointer
    library.hbm_advance.argtypes = [pointer, ctypes.c_int64]
    library.hbm_advance.restype = text
    library.hbm_latency_summary.argtypes = [pointer]
    library.hbm_latency_summary.restype = text
    library.hbm_temperatures.argtypes = [pointer, ctypes.POINTER(ctypes.c_double)]
    library.hbm_temperatures.restype = ctypes.c_bool
    library.hbm_destroy.argtypes = [pointer]
    library.hbm_destroy.restype = None
    library.hbm_error.argtypes = []
    library.hbm_error.restype = text
    return library


class EpochDriver:
    def __init__(self, config, trace, *, repeat=False, interval=1, limit=0):
        self.library = _library()
        self.handle = self.library.hbm_create(
            json.dumps(config, allow_nan=False).encode(), os.fsencode(trace), repeat, interval, limit
        )
        if not self.handle:
            raise RuntimeError(self.library.hbm_error().decode())

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.library.hbm_destroy(self.handle)
        self.handle = None

    def advance(self, ticks):
        raw = self.library.hbm_advance(self.handle, ticks)
        if not raw:
            raise RuntimeError(self.library.hbm_error().decode())
        snapshot = json.loads(raw)
        controllers = snapshot["stats"]["controller"]
        for controller in controllers if isinstance(controllers, list) else [controllers]:
            plugins = controller.get("controller_plugin", [])
            for plugin in plugins if isinstance(plugins, list) else [plugins]:
                for name, value in plugin.items():
                    if name.startswith("E_") or name in ("avg_power_mW", "vDD", "vDDQ") or name.startswith("iDD"):
                        plugin[name] = float(value)
                    elif name in ("tx_bytes", "cycles", "unmodelled_commands"):
                        plugin[name] = int(value)
                    elif name == "domain_E_total":
                        plugin[name] = [float(energy) for energy in value]
            for name in ("num_read_reqs_served", "num_write_reqs_served"):
                controller[name] = int(controller[name])
        return snapshot

    def latency_summary(self):
        raw = self.library.hbm_latency_summary(self.handle)
        if not raw:
            raise RuntimeError(self.library.hbm_error().decode())
        return json.loads(raw)

    def temperatures(self, mesh):
        mesh = np.ascontiguousarray(mesh, dtype=np.float64)
        if mesh.shape != (8, 4):
            raise ValueError("Temperature input must be an 8 × 4 mesh")
        if not self.library.hbm_temperatures(
            self.handle, mesh.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        ):
            raise RuntimeError(self.library.hbm_error().decode())
