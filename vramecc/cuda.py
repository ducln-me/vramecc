"""Run the checksum kernels through the CUDA driver API on PyTorch's current stream. No CUDA toolkit needed."""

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


def _seal(address, size, first):
    value = address * 0x9E3779B97F4A7C15 ^ size * 0xC2B2AE3D27D4EB4F ^ first * 0x165667B19E3779F9
    return C.c_int64(value & 0xFFFFFFFFFFFFFFFF).value


def region_table(regions):
    """Table for the kernels from (address, bytes, number of the first block), in pinned memory."""
    return torch.tensor([[a, size, first, _seal(a, size, first)] for a, size, first in regions],
                        dtype=torch.int64).pin_memory()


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
        module = C.c_void_p()
        self._call("cuModuleLoadData", C.byref(module), C.c_char_p(PTX.encode()))
        self.functions = {}
        for name in ("vramecc_sums", "vramecc_compare"):
            self.functions[name] = C.c_void_p()
            self._call("cuModuleGetFunction", C.byref(self.functions[name]), module, name.encode())

    def _call(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            text = C.c_char_p()
            self.lib.cuGetErrorName(status, C.byref(text))
            raise RuntimeError("%s: %s" % (name, text.value.decode() if text.value else status))

    def _launch(self, name, blocks, *values):
        params = (C.c_void_p * len(values))(*[C.cast(C.byref(v), C.c_void_p) for v in values])
        stream = C.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        self._call("cuCtxSetCurrent", self.context)
        grid = (32 * blocks + self.THREADS - 1) // self.THREADS
        self._call("cuLaunchKernel", self.functions[name], grid, 1, 1, self.THREADS, 1, 1, 0, stream, params, None)

    def sums(self, table, blocks, rows=0, size=0, skip=0):
        """Sums of all blocks, (blocks, 3) on the device. See kernel.cu for rows, size and skip."""
        # The table is uploaded each time, so it does not sit in device memory between checks.
        regions = table.to(self.device, non_blocking=True)
        out = torch.empty((blocks, 3), dtype=torch.int64, device=self.device)
        self._launch("vramecc_sums", blocks, C.c_uint64(regions.data_ptr()), C.c_uint(len(regions)), C.c_uint(blocks),
                     C.c_uint64(out.data_ptr()), C.c_uint(rows), C.c_uint(size), C.c_uint64(skip))
        return out

    def first_difference(self, table, reference):
        """Compare all blocks with their sums in pinned memory. None if all are equal, else the number of the first
        block that differs, or -1 if the result itself is damaged."""
        blocks = len(reference)
        regions = table.to(self.device, non_blocking=True)
        result = torch.zeros(2, dtype=torch.int32, device=self.device)
        self._launch("vramecc_compare", blocks, C.c_uint64(regions.data_ptr()), C.c_uint(len(regions)),
                     C.c_uint(blocks), C.c_uint64(reference.data_ptr()), C.c_uint64(result.data_ptr()))
        equal, distance = result.tolist()
        if equal == blocks and distance == 0:
            return None
        return blocks - distance if 0 < distance <= blocks else -1
