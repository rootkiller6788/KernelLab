"""
KernelLab Python bindings via ctypes.

Requires libakernel.so / akernel.dll built with CMake.
"""

import ctypes
import platform
from pathlib import Path
from typing import Optional

_LIB = None


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB

    system = platform.system()
    if system == "Linux":
        names = ["libakernel.so", "libakernel.so.1"]
    elif system == "Windows":
        names = ["akernel.dll", "libakernel.dll"]
    else:
        names = ["libakernel.dylib"]

    lib = None
    for name in names:
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            p = Path(__file__).parent.parent / "build" / name
            try:
                lib = ctypes.CDLL(str(p))
                break
            except OSError:
                continue

    if lib is None:
        raise OSError(
            f"Cannot load KernelLab library. Tried: {names}. "
            "Build with: cd KernelLab/build && cmake .. -G Ninja && ninja"
        )

    _LIB = lib
    return lib


def _check(ret: int, name: str) -> None:
    if ret != 0:
        raise RuntimeError(f"{name} returned error code {ret}")


class KernelLab:
    """Minimal CUDA kernel operator library."""

    def __init__(self):
        self.lib = _load_lib()

    def rmsnorm_f16(
        self,
        out: ctypes.c_void_p,
        x: ctypes.c_void_p,
        weight: ctypes.c_void_p,
        B: int,
        T: int,
        D: int,
        eps: float = 1e-5,
        stream: Optional[ctypes.c_void_p] = None,
    ) -> None:
        s = stream or ctypes.c_void_p(0)
        ret = self.lib.ak_rmsnorm_f16(out, x, weight, B, T, D, ctypes.c_float(eps), s)
        _check(ret, "rmsnorm_f16")

    def rope_f16(
        self,
        out: ctypes.c_void_p,
        x: ctypes.c_void_p,
        cos: ctypes.c_void_p,
        sin: ctypes.c_void_p,
        B: int,
        T: int,
        D: int,
        stream: Optional[ctypes.c_void_p] = None,
    ) -> None:
        s = stream or ctypes.c_void_p(0)
        ret = self.lib.ak_rope_f16(out, x, cos, sin, B, T, D, s)
        _check(ret, "rope_f16")

    def softmax_f16(
        self,
        out: ctypes.c_void_p,
        x: ctypes.c_void_p,
        mask: ctypes.c_void_p,
        B: int,
        H: int,
        T: int,
        D: int,
        stream: Optional[ctypes.c_void_p] = None,
    ) -> None:
        s = stream or ctypes.c_void_p(0)
        ret = self.lib.ak_softmax_f16(out, x, mask, B, H, T, D, s)
        _check(ret, "softmax_f16")

    def silu_f16(
        self,
        out: ctypes.c_void_p,
        x: ctypes.c_void_p,
        N: int,
        stream: Optional[ctypes.c_void_p] = None,
    ) -> None:
        s = stream or ctypes.c_void_p(0)
        ret = self.lib.ak_silu_f16(out, x, N, s)
        _check(ret, "silu_f16")

    def cuda_init(self) -> None:
        ret = self.lib.ak_cuda_init()
        _check(ret, "cuda_init")

    def cuda_cleanup(self) -> None:
        self.lib.ak_cuda_cleanup()


def install_kernellab():
    """Convenience: try to load and initialize."""
    kl = KernelLab()
    kl.cuda_init()
    return kl
