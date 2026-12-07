"""Small ctypes bridge to the C++ HNSW implementation."""
from __future__ import annotations

import ctypes
import os
import platform
from pathlib import Path

import numpy as np

from .settings import settings

ROOT = Path(__file__).resolve().parents[1]


class NativeIndex:
    def __init__(self, dimensions: int, m: int, ef_construction: int, ef_search: int, metric: str = "cosine"):
        self.dimensions = dimensions
        explicit = settings.hnsw_library or os.getenv("HNSW_LIBRARY", "")
        if platform.system() == "Windows":
            defaults = [ROOT / "native" / "hnsw.dll", ROOT / "hnsw.dll", ROOT / "hnsw" / ".dll"]
        elif platform.system() == "Darwin":
            defaults = [ROOT / "native" / "libhnsw.dylib"]
        else:
            defaults = [ROOT / "native" / "libhnsw.so"]
        candidates = ([Path(explicit)] if explicit else []) + defaults
        lib_path = next((candidate for candidate in candidates if candidate.exists()), defaults[0])
        if not lib_path.exists():
            raise FileNotFoundError(
                f"C++ HNSW library not found. Expected {defaults[0]}. From the project folder, run: "
                'g++ -std=c++17 -O2 -shared -o .\\native\\hnsw.dll .\\native\\hnsw.cpp'
            )
        self._dll_directory_handles = []
        if platform.system() == "Windows" and hasattr(os, "add_dll_directory"):
            for directory in (lib_path.parent, Path(r"C:\msys64\ucrt64\bin"), Path(r"C:\msys64\usr\bin")):
                if directory.exists():
                    try:
                        self._dll_directory_handles.append(os.add_dll_directory(str(directory)))
                    except OSError:
                        pass
        self.lib = ctypes.CDLL(str(lib_path))
        self.lib.hnsw_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        self.lib.hnsw_create.restype = ctypes.c_void_p
        self.lib.hnsw_destroy.argtypes = [ctypes.c_void_p]
        self.lib.hnsw_add.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
        self.lib.hnsw_add.restype = ctypes.c_int
        self.lib.hnsw_search.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float),
        ]
        self.lib.hnsw_search.restype = ctypes.c_int
        self.lib.hnsw_size.argtypes = [ctypes.c_void_p]
        self.lib.hnsw_size.restype = ctypes.c_int
        metric_code = {"cosine": 0, "euclidean": 1, "manhattan": 2}[metric]
        self.handle = self.lib.hnsw_create(dimensions, m, ef_construction, ef_search, metric_code)
        if not self.handle:
            raise RuntimeError("Could not create native HNSW index")

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.lib.hnsw_destroy(self.handle)
            self.handle = None

    def __del__(self):
        self.close()

    def add(self, item_id: int, vector: list[float]) -> None:
        arr = np.asarray(vector, dtype=np.float32)
        if arr.size != self.dimensions:
            raise ValueError(f"Expected {self.dimensions} dimensions, got {arr.size}")
        result = self.lib.hnsw_add(self.handle, item_id, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        if result != 0:
            raise RuntimeError(f"Native HNSW insertion failed with code {result}")

    def search(self, vector: list[float], k: int) -> list[tuple[int, float]]:
        arr = np.asarray(vector, dtype=np.float32)
        if arr.size != self.dimensions:
            raise ValueError(f"Expected {self.dimensions} dimensions, got {arr.size}")
        if k <= 0:
            return []
        ids = (ctypes.c_int * k)()
        distances = (ctypes.c_float * k)()
        count = self.lib.hnsw_search(
            self.handle, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), k, ids, distances
        )
        return [(ids[i], float(distances[i])) for i in range(count)]

    @property
    def size(self) -> int:
        return int(self.lib.hnsw_size(self.handle))
