"""Run the checksum kernel through the CUDA driver API on PyTorch's current stream. No CUDA toolkit needed."""

import ctypes as C
import os

import torch

from ._ptx import PTX


def _driver():
    names = ["nvcuda.dll"] if os.name == "nt" else ["libcuda.so.1", "libcuda.so"]
    for name in names:
        try:
            return C.CDLL(name)
        except OSError:
            continue
    raise RuntimeError("The NVIDIA driver library was not found")


class Kernel:
    THREADS = 256

    def __init__(self, device):
        self.device = device
        lib = self.lib = _driver()
        lib.cuLaunchKernel.argtypes = [C.c_void_p] + [C.c_uint] * 7 + [C.c_void_p] + [C.POINTER(C.c_void_p)] * 2
        lib.cuCtxSetCurrent.argtypes = [C.c_void_p]
        with torch.cuda.device(device):
            torch.cuda.current_stream()  # make sure PyTorch has initialised this GPU
        handle, context = C.c_int(), C.c_void_p()
        self._call("cuDeviceGet", C.byref(handle), device.index)
        self._call("cuDevicePrimaryCtxRetain", C.byref(context), handle)
        self.context = context
        self._call("cuCtxSetCurrent", context)
        module, function = C.c_void_p(), C.c_void_p()
        self._call("cuModuleLoadData", C.byref(module), C.c_char_p(PTX.encode()))
        self._call("cuModuleGetFunction", C.byref(function), module, b"vramecc_sums")
        self.function = function

    def _call(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            text = C.c_char_p()
            self.lib.cuGetErrorName(status, C.byref(text))
            raise RuntimeError("%s: %s" % (name, text.value.decode() if text.value else status))

    def __call__(self, addresses, lengths, out, lo, hi):
        """addresses (int64) and lengths (int32) are device tensors; out is (n, 3) int64 on the device."""
        n = addresses.numel()
        values = [C.c_uint64(addresses.data_ptr()), C.c_uint64(lengths.data_ptr()), C.c_uint64(out.data_ptr()),
                  C.c_uint(n), C.c_uint64(lo), C.c_uint64(hi)]
        params = (C.c_void_p * len(values))(*[C.cast(C.byref(v), C.c_void_p) for v in values])
        stream = C.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        self._call("cuCtxSetCurrent", self.context)
        grid = (32 * n + self.THREADS - 1) // self.THREADS
        self._call("cuLaunchKernel", self.function, grid, 1, 1, self.THREADS, 1, 1, 0, stream, params, None)
